# Gemma 4 on vLLM Neuron: implementation notes and a debugging story

How the model is built, and why decode time grew with the size of the KV cache before it was fixed. The second half is a checklist for
porting other models that mix layer shapes. Later sections cover the NKI decode attention path and a decode profile at 1 and 8
sequences, and the Gemma 4 E2B / E4B and 26B-A4B additions. All numbers are from a `trn2.3xlarge` (TP=4, LNC=2, BF16). The
debugging story used vLLM Neuron 0.29.0.1.2.0; the NKI decode path, the profile and the E2B / E4B / 26B-A4B sections use vLLM
Neuron 0.32.0.1.3.0 (SDK 2.34). Each section says which.

## Files

| File | What it holds |
|---|---|
| `__init__.py` | `register()`: registers the factory with vLLM's `ModelRegistry` and adds it to vLLM Neuron's model list |
| `factory.py` | Registry entry for `Gemma4ForConditionalGeneration`, `Gemma4ForCausalLM` and `Gemma3ForConditionalGeneration`; rejects non-BF16 quantization, Gemma 3 options that are not implemented, and Gemma 4 MoE configurations outside the implemented one (top-k <= 8, GELU-tanh experts) |
| `config.py` | `Gemma4Config`, parsed from the HF `text_config` (and the global-layer fields that transformers 5.17 drops), or from a Gemma 3 config through transformers' `Gemma3TextConfig`; `LayerGeometry` per layer |
| `torch_ops.py` | RMSNorm, V-norm, RoPE, prefill attention, checkpoint mapping and the Gemma 3 `1 + w` fold, with no vLLM imports (the CPU tests run them against Hugging Face) |
| `model.py` | Text decoder, KV-cache spec and binding, weight loading |
| `moe.py` | Gemma 4 26B-A4B router and routed experts (decode `NF.moe_tkg`, prefill `kernels/moe_prefill.py`, torch fallback) |
| `kernels/moe_prefill.py`, `kernels/nkilib_moe_gelu/` | MoE prefill through a patched copy of the nki-library 2.34 `moe_cte` shard_on_block kernel with a GELU-tanh gate (stock 2.34 returns NaN for GELU); provenance in `kernels/README.md` |
| `kv_write.py` | NKI kernels that write new K/V rows into, and gather blocks from, the paged cache |
| `global_dcp.py` | Global-layer KV layout (`GEMMA4_GLOBAL_DCP`, `GEMMA4_KONLY_KV`): which rank owns which rows of a page, the derived K of the K-only cache, the partial attention with its log-sum-exp and the exact merge; pure PyTorch |
| `kernels/swa_decode.py` | NKI decode attention on precomputed Q/K/V for the head_dim 256 layers (`GEMMA4_D256_DECODE`, on by default) and, opt-in, the head_dim 512 global layers (`GEMMA4_D512_DECODE=1`), plus the DMA-descriptor guard, the frame planner and the torch-side input/output layout |
| `kernels/prefill_attention.py` | Prefill attention through the installed nki-library 2.34 `attention_cte` at head_dim 128 / 256 / 512 (`GEMMA4_PREFILL_KERNEL`, on by default for every model): single-shot, and later chunks with the paged-cache prior (sliding layers: trailing window only). Approach from Armin Agha-Ebrahim's implementation; see [NKI prefill attention](#nki-prefill-attention) |
| `kernels/mlp_cte_231.py`, `kernels/nkilib_mlp_cte_231/` | Prefill MLP through an unmodified copy of the nki-library 2.31 CTE MLP kernel (`GEMMA4_MLP_CTE231`; dense Gemma 4 at per-rank width <= 672, i.e. 31B at TP=32, by default), the kernel Armin Agha-Ebrahim's implementation uses; see [NKI prefill attention](#nki-prefill-attention) for the profile |
| `kernels/decode_torch.py` | The PyTorch decode attention (head_dim 512 layers by default, every layer with `GEMMA4_D256_DECODE=0`, the per-step fallback, and the reference of the kernel tests) |
| `kernels/nkilib_d256/` | Patched copies of two nki-library 2.34 files (`attention_tkg.py`, `attention_block_tkg.py`), selectable with `GEMMA4_D256_KERNEL=vendored`; provenance in `kernels/README.md` |
| `kernels/nkilib_g4_d512/` | Patched copy of the nki-library 2.34 Gemma 4 `attention_tkg.py` (V-gather batch capped at 64 KiB per DMA descriptor element); used only by the head_dim 512 path |
| `kernels/decode.py` | Wrapper sketch around the vendored fused `attention_block_tkg`; not called (that kernel has no V-norm) |

## Architecture notes

- Layers repeat five sliding-window layers (head_dim 256, 16 KV heads, 1024-token window) and one global layer (head_dim 512, 4 KV
  heads, V = K, partial RoPE). Both head dims are above the 128 accepted by the plugin's NKI attention kernels (`MAX_HEAD_DIM` in
  `functional/attention/attention_cte.py`), so the plugin's attention path is PyTorch over the gathered blocks, with float32
  scores. Decode attention of the head_dim 256 layers runs by default through an NKI kernel that calls nki-library directly (see
  [NKI decode attention](#nki-decode-attention)); the head_dim 512 global layers can opt in. Prefill stays PyTorch.
- At TP=4 the MLP intermediate size per rank is 5376. The prefill MLP kernel requires `ceil(I / 512) <= 8`, so prefill splits I into two
  chunks and sums the partial down projections (the sum is exact because GeGLU is elementwise over I). Decode calls the kernel on the full
  width.
- Where the MLP kernel rejects a shape (gemma-3-1b decode: hidden size 1152 is not a multiple of 256, which TKG needs at LNC=2), the
  MLP runs in torch with the tanh GELU written out (`torch_ops.geglu_mlp_torch`). The plugin's own fallback calls
  `F.gelu(approximate="tanh")`, which the Neuron compile path cannot trace. The decision uses the plugin's predicate
  (`vllm_neuron.functional.mlp._can_use_kernel`), or `torch_ops.mlp_kernel_fits` if that is not importable.
- transformers 5.17 drops `global_head_dim` and `num_global_key_value_heads` while parsing the Gemma 4 config. `config.py` reads them back
  from `config.json`.
- Gemma 4 E2B / E4B and MoE (gemma-4-26B-A4B): see [Gemma 4 E2B / E4B](#gemma-4-e2b--e4b) and
  [Gemma 4 26B-A4B](#gemma-4-26b-a4b-mixture-of-experts). Before these were implemented, the checkpoints loaded and produced
  meaningless output, so the base contrib rejected them at load. `factory.py` now rejects only MoE configurations outside the
  implemented one (more than 8 experts per token, an expert activation other than GELU-tanh).

## Gemma 4 E2B / E4B

Three additions, all off for the 31B and for Gemma 3 (their configs set none of the fields, so their graphs do not change: a
test compares prefill, chunked prefill and decode logits bit for bit against the previous code).

**KV sharing.** The last `num_kv_shared_layers` layers (E4B: 18 of 42, from layer 24; E2B: 20 of 35, from layer 15) project Q
only. Each reads the K/V of the last earlier layer of its own type (E4B: sliding layers read layer 22, full-attention layers
layer 23; E2B: 13 and 14), the layer transformers marks `store_full_length_kv`. vLLM's own mechanism
(`kv_sharing_target_layer_name`) is not read by the Neuron runner, which builds the cache from `get_kv_spec()` and binds it with
`bind_kv_cache()`, so the model does it itself:

- `config.py`: `is_kv_shared_layer`, `kv_source_layer`, `stores_shared_kv`; `LayerGeometry.kv_shared` / `kv_source_layer`.
- `get_kv_spec()` lists only the layers that compute K/V (E4B 24, E2B 15), which also leaves the shared layers' KV memory unused.
- `bind_kv_cache()` gives a shared layer its source's flat tensor (the same object) and geometry.
- A shared layer holds `q_proj_weight`, `q_norm` and `o_proj`, no K/V weights, and looks up its attention metadata under the
  source's layer name (the runner builds metadata only for spec layers). It writes nothing.
- `Gemma4Model.forward` keeps a per-forward dict keyed by layer type. The source puts this step's post-norm, post-RoPE K/V and
  the token returned by its `write_kv` there. Single-shot prefill attends over those K/V directly (as transformers does). A
  segmented prefill chunk reads the source's cache, which the source wrote earlier in the same graph, through the same flat
  tensor (the ordering the source's own segmented read relies on). Decode passes the source's token as `after=` to `gather_kv`
  or to the NKI decode kernel, so the shared layer's reads are ordered after the source's write of this step.
- The checkpoint still ships k_proj / v_proj / k_norm for the shared layers; they are not mapped (transformers ignores them too).
- With `attention_k_eq_v` false (E2B / E4B), the global layers keep `num_key_value_heads` (transformers applies
  `num_global_key_value_heads` only with K=V): 2 KV heads on E4B, 1 on E2B, so TP=4 replicates them x2 / x4.

**Per-layer input embeddings (PLE).** `embed_tokens_per_layer` (`[262144, L * 256]`, 5.25 GiB on E4B) is a
`VocabDimShardedEmbedding`, sharded and token-scattered like the main embedding. `per_layer_model_projection`, its norm and the
per-layer `per_layer_input_gate` / `per_layer_projection` / `post_per_layer_input_norm` are replicated (about 0.15 GiB on E4B), so
the PLE path needs no collective and works on the token-sharded prefill residual. The per-layer term is added after the MLP
residual and before `layer_scalar`, with the tanh GELU written out. `GEMMA4_NUM_LAYERS` keeps PLE: the loaders take the first
`num_hidden_layers` slices of the packed PLE tensors.

**Double-width MLP (E2B).** `use_double_wide_mlp` doubles the MLP width on the KV-shared layers (12288 instead of 6144);
`Gemma4MLP` takes its width from `config.get_layer_intermediate_size(layer_idx)`. At TP=4 that is 1536 / 3072 per rank, one CTE
chunk each.

The checkpoints also carry an audio tower and the vision / audio embedders; those tensors are not mapped. Serve text only
(`--limit-mm-per-prompt '{"image":0,"audio":0}'`).

**Decode attention at the E-variant shapes.** At TP=4 every rank holds 2 query heads and 1 KV head per layer (E4B replicates its
2 KV heads x2, E2B its 1 x4; the replication happens in the QKV loader, so the kernel sees one head). The sliding window is 512:
the runner's trimmed table is 17 blocks rounded up to 128 tokens, a 640-token frame (20 x 32 or 10 x 64). At LNC=2 with an odd
folded batch (1 sequence x 1 KV head) the `gemma4` kernel splits the prior across the two cores and pads the frame to 768 with
null blocks; even folded batches are split by batch at 640. Every serving bucket stays under the 64 KiB DMA-descriptor limit.
No kernel or planner change was needed.

**On hardware (Trn2 and Trn3).** E4B and E2B match Hugging Face at the 31B level (569 to 574 of 576 argmax, every disagreement a
near-tie; [README](../README.md#gemma-4-e2b--e4b-accuracy)), including prompts of 7k tokens, whose chunked prefill reads the
source layers' segmented cache from the shared layers. At E4B size the NKI and PyTorch decode attention give the same TPOT.

## Gemma 4 26B-A4B (mixture of experts)

Every layer runs the dense GeGLU MLP (I 2112) and 128 routed experts (top-8, GeGLU, I 704) side by side, with three more
norms (transformers `Gemma4TextDecoderLayer`):

```
m = mlp(pre_feedforward_layernorm(r))
e = experts(pre_feedforward_layernorm_2(r), router(r))          # router reads the raw residual r
h = r + post_feedforward_layernorm(post_feedforward_layernorm_1(m) + post_feedforward_layernorm_2(e)); h *= layer_scalar
```

- Router (`moe.py`, torch, float32): RMSNorm without a weight, `* router.scale * H**-0.5`, projection, softmax, top-k by K
  rounds of max (highest index among equal maxima, indices clamped into range for the kernels' indirect loads), renormalize
  over the top-k, then `* per_expert_scale` of the selected experts. The router tensors are bf16 in the checkpoint and held
  in float32. `GEMMA4_MOE_ROUTER=hf` reproduces transformers' bf16 roundings instead.
- Experts: TP shards the intermediate dimension (176 per rank at TP=4; all 128 experts on every rank). One weight layout for
  every path: `gate_up [E, H_p, 2, I_p]`, `down [E, I_p, H_p]`, H padded to 3072 (the prefill kernel reads whole 512-column
  tiles), I to at least 128 (TP=8: 88 -> 128). The loader splits the checkpoint's fused `gate_up_proj [E, 2I, H]` into gate
  and up rows, then slices I. Zero padding adds exactly zero.
- Decode: `NF.moe_tkg`, GELU-tanh, POST_SCALE; only the routed experts while `T * 8 / 128 < 1` (up to 15 tokens), every
  expert above.
- Prefill: `NF.build_blockwise_mapping`, then the vendored GELU-tanh `moe_cte` shard_on_block kernel (`kernels/moe_prefill.py`;
  LNC=2 only). The plugin's own `NF.moe_cte` cannot be used: nki-library 2.34 has no GELU branch there (NaN output), and its
  torch fallback raises for GELU-tanh.
  The kernel keeps each token's running sum over its 8 experts in float32 (`output_dtype`, a second change to the vendored
  copy; `GEMMA4_MOE_CTE_ACC=bf16` restores the stock BF16 sum). Its float32 `[T, H]` partial sum is cast to the model dtype in
  `model.py` just before the reduce-scatter / all-reduce with the dense MLP, so each rank rounds once instead of once per
  expert.
- Torch path (`torch_ops.geglu_experts_torch`, every expert on every token, traceable): CPU mode without the simulator, LNC=1
  prefill, or `GEMMA4_MOE_PREFILL` / `GEMMA4_MOE_DECODE=torch`.
- Collectives: prefill gathers the sequence-parallel shard once for both branches; the dense MLP and the experts each leave a
  partial sum per rank, and one reduce-scatter (prefill) or all-reduce (decode) over `[T, 2H]` combines them before the
  per-branch norms. The post-FFN norm is not fused into the MLP kernel on these layers.
- Attention: the global layers have 2 KV heads with K = V, so TP=4 replicates them x2 (`num_kv_replicas`); the sliding layers
  have 8 KV heads (2 per rank) and the 1024 window, the same per-rank geometry as the 31B, so the head_dim 256 decode kernel
  applies unchanged.
- Prefill token count: the blockwise mapping kernel needs the token count to be a multiple of `min(128, T // 16)` and the expert
  kernel works on 128-row tiles, so `moe.py` pads the expert input to the next power of two (up to 2048) or multiple of 128 with
  zero-weight rows. The serving buckets (512, 1024, ...) are already such sizes.
- **Bucket padding rows get zero routing weights** (`torch_ops.prefill_padding_mask`). The runner pads a prefill step to its
  bucket with token 0 at the position of the last real token, so a short prompt carries hundreds of identical padding rows. On
  Trn2, letting them through the router into the blockwise mapping and `moe_cte` made greedy output nondeterministic (the same
  request returned different first-token log-probabilities, -0.40 to -1.14). The torch and `moe_tkg` paths were deterministic,
  and the standalone kernels were deterministic even with 492 duplicated rows, so the in-graph interaction is not fully
  explained; giving the padding rows zero weights (as the plugin's own MoE models do with their padding mask) fixed it. A row is
  padding when its position repeats the previous row's, which needs no `argmax` and no host-side count. Only the `moe_cte`
  path applies the mask; the torch and `moe_tkg` graphs are unchanged.

**On hardware.** The vendored `moe_cte`, the stock `moe_tkg` and the head_dim 256 decode kernel compiled and ran on Trn2 and Trn3
with no change. Real weights on CPU (`model.py` at TP=1 against Hugging Face FP32, all 30 layers) agree on every argmax, with
per-layer hidden-state relative error about 5e-7, so the remaining differences on device are BF16 rounding. This model is very
sensitive to it. With the BF16 expert sum of the stock kernel, the strict gate (Hugging Face argmax on 9 chat-templated prompts x
48 greedy tokens) gave 416/432; the float32 expert sum gives 427/432, max margin 0.50 (424/432, max 0.33 against Hugging Face
FP32), better than the all-PyTorch path (419/432), at the same throughput ([README](../README.md#gemma-4-26b-a4b-accuracy)).
The gate uses chat-templated prompts because raw completion prompts send this instruction-tuned model into repetition loops,
where the BF16 reference itself moves by up to 9 logits with the CPU thread count; teacher-forcing on the FP32 greedy output is
kept as a secondary diagnostic. With the kernels, 1024 / 128 at one client runs at 41.7 tok/s (TPOT 18.1 ms) on Trn2, against
5.2 tok/s with every expert on the PyTorch path.

## Gemma 3 on the same definition

The two decoders share one skeleton: four norms per layer, GeGLU (`gelu_pytorch_tanh`), QK RMS norms before RoPE, scaled embeddings,
a tied LM head, and five sliding-window layers per full-attention layer. The differences are per-layer or per-model parameters:

| Parameter | Gemma 3 (12b; defaults from transformers 5.17 `Gemma3TextConfig`) | Gemma 4 31B |
|---|---|---|
| RMSNorm | `x * (1 + w)`; the `+1` is folded into the weight at load | `x * w` |
| Softmax scale | `query_pre_attn_scalar ** -0.5` (256 -> 1/16; 27b: 168) | 1.0 |
| head_dim / KV heads | 256 / 8 for both layer types (1b: 256 / 1; 27b: 128 / 16) | sliding 256 / 16, global 512 / 4 |
| V | `v_proj`, no V-norm | global layers K = V (`attention_k_eq_v`); V-norm on every layer |
| RoPE | sliding theta 1e4; full-attention theta 1e6 with linear scaling x8 | sliding 1e4; global 1e6 proportional, partial 0.25 |
| Per-layer scalar / final logit softcap | none / none | per-layer scalar / 30.0 |
| Window, vocabulary | 1024 (1b: 512), 262208 (1b: 262144) | 1024, 262144 |
| Checkpoint prefix | `language_model.model.` (1b: `model.`) | `model.language_model.` |

`config.py` dispatches on `model_type`. For `gemma3` / `gemma3_text` it sets `model_family="gemma3"` and the switches below; every switch
defaults to the Gemma 4 value, so the Gemma 4 graph does not change.

| Gemma 3 difference | Where |
|---|---|
| RMSNorm `(1 + w) * norm(x)` | `norm_offset`: norm weights are kept in float32 and `1 + w` is folded in at load (`torch_ops.fold_norm_offset`); the norm multiplies in float32 before the cast, as HF does. The pre-FFN norm runs in torch instead of inside the MLP kernel, which would apply the weight in bf16. |
| softmax scale `query_pre_attn_scalar ** -0.5` | `LayerGeometry.scaling` (Gemma 4: 1.0). The d256 decode kernel applies no scale, so Q is scaled first (1/16, exact in bf16). |
| one head_dim / KV-head count for both layer types | `global_head_dim = head_dim`, `num_global_key_value_heads = num_key_value_heads` |
| full-attention RoPE theta 1e6 with linear x8 | `LayerGeometry.rope_linear_factor` divides `inv_freq` (HF `_compute_linear_scaling_rope_parameters`) |
| no V-norm, K=V, layer_scalar or final softcap | `use_v_norm`, `attention_k_eq_v`, `use_layer_scalar`, `final_logit_softcapping=None` |
| checkpoint prefix `language_model.model.` (1b: `model.`) | `torch_ops.detect_text_prefix`; vision tower and projector tensors are never mapped |

By default (`GEMMA4_D256_DECODE=1`), Gemma 3 runs every head_dim 256 layer through `kernels/swa_decode.py`: the sliding layers on the runner's
trimmed window frame, and the full-attention layers on the full (or `decode_context_length_buckets`) table, starting at block 0 with no
window. `GEMMA4_D256_GLOBAL=0` keeps the full-attention layers on PyTorch. gemma-3-27b (head_dim 128) takes the PyTorch path.

## NKI decode attention

Measured on vLLM Neuron 0.32.0.1.3.0 with nki 0.8.0 / nki-library 2.34. The head_dim 256 path is on by default
(`GEMMA4_D256_DECODE=0` turns it off); the head_dim 512 path is opt-in (`GEMMA4_D512_DECODE=1`). The flags are listed in the
[top-level README](../README.md#nki-decode-attention-environment-flags) and in `kernels/README.md`.

**What moves to the kernel.** Only decode attention. The QKV projection, QK-norm, the scale-free V-norm and RoPE stay in torch, and
the cache write stays `kv_write.write_kv`. The nki-library fused block kernel (`attention_block_tkg`) is not used, because it has no
V-norm and Gemma 4's V-norm cannot be folded into the projection weights. `kernels/swa_decode.py` is one `nki.jit` kernel that:

1. takes the flat KV tensor of the shared buffer (the same object `write_kv` mutates; read only) and views it inside the kernel as the
   K and V block pools, so no torch op reads the cache (see the debugging story below for why that matters);
2. takes the per-head block table OR-ed with `write_token & 0`, so the reads are ordered after the cache write in the same graph;
3. builds the mask once, in the kernel, from frame coordinates: `pos - swa_kv_pos_offset`, window start `max(0, pos - W + 1)`
   (sliding layers) or no start position (global layers: slot `j` is visible when `j < pos`);
4. transposes Q and K in 128-wide d tiles, then calls an nki-library `attention_tkg` as a sub-kernel.

**Which `attention_tkg`.** `GEMMA4_D256_KERNEL=gemma4` (default) uses `nkilib.models.gemma4.attention.attention_tkg` from the
installed nki-library 2.34: same interface as the core kernel (precomputed Q/K/V, head_dim up to 512), plus `batch_shard_sprior_max`
and a partitioned K load. No patch is needed for it. `GEMMA4_D256_KERNEL=vendored` uses `kernels/nkilib_d256/attention_tkg.py`, a
patched copy of nki-library 2.34 `core/attention/attention_tkg.py`. The patches (from the `gemma3-trn2-perf-2.34` branch of a public
nki-library fork, rebased from 2.33) add a grouped stitch of the active-token K/V for `d_head > 128`; md5s of the base files, the
patch list and the licence note are in `kernels/README.md`. Delete the copies once a released nki-library carries the changes.

**Frames and sharding.** The sliding layers decode over the runner's window-trimmed table: 36 blocks x 32 = 1152 tokens for Gemma 4.
The stock core kernel at LNC=2 splits the prior across the two physical cores for small batches and then needs a multiple of 256
tokens per core, which 1152 is not. The `gemma4` kernel is given `batch_shard_sprior_max` = 2x the frame instead, so the folded batch
(B x KV heads, always even) is split by batch at every B and the frame is used as is. For the vendored kernel, `plan_frame` pads the
table with null blocks to 1280. The global layers (`GEMMA4_D512_DECODE=1`) use the full table (192 blocks x 64 = 12,288 tokens, or a
`decode_context_length_buckets` table) from block 0, the kernel's stock sharding rule by default (`GEMMA4_D512_SHARD=sprior`: 6144
tokens per core and a cross-core softmax combine), and no partitioned K load (one KV head per rank).

**DMA descriptor limit at head_dim 512.** The first hardware compile of the global-layer kernel failed in neuronx-cc 2.29 with
`NCC_IBVF083` ("vector DGE elem_size (innermost dim) exceeds the 64KB descriptor limit") at the V-prior block gather. The stock
nki-library 2.34 Gemma 4 kernel batches up to 128 V block rows into one indirect DMA, whose innermost element is
`rows x d x 2 bytes`: at d 512 that reaches 96 to 128 KiB as soon as folds or batches are batched (for example LNC=2, 4 sequences,
an 8192-token bucket). The NKI simulator does not model this limit. `kernels/nkilib_g4_d512/` caps the batch at
`64 KiB / (d x 2 bytes)` rows (64 at d 512; d <= 256 is unchanged), and a trace-time guard (`swa_decode.dma_elem_plan`) mirrors the
kernel's tiling, so any bucket that would still exceed the limit logs once and takes the PyTorch path. The guard's verdicts match
neuronx-cc 2.29 compiles of the stock kernel on 24 configurations, and all 48 patched configurations tested compile.

**Results on trn2 (one run per cell).** The head_dim 256 path lowered TPOT by 2.6 to 19 % on Gemma 4 31B and raised throughput by
5 to 26 % on Gemma 3 12B, with the same Hugging Face argmax agreement as the PyTorch path, so it is on by default. The head_dim 512
path, with decode context buckets, raised TPOT by 8 % at 1k-token prompts and 1 sequence and lowered it by 11 % at 4k-token prompts
and 4 sequences: with buckets the PyTorch global path reads only 2048 tokens at short contexts, and the kernel's fixed cost (d 512
K transposes on the tensor engine, the cross-core softmax combine) is larger. It stays opt-in. Tables are in the
[top-level README](../README.md#performance).

**Gemma 3.** Every head_dim 256 layer can take the kernel; the full-attention layers use the full table with no window. The kernel
applies no softmax scale, so Q is pre-scaled by `query_pre_attn_scalar ** -0.5` (1/16 for 256, exact in BF16).

**Trap: `print` inside a planning helper breaks the Dynamo trace.** The nki-library frame helpers
(`resize_cache_block_len_for_attention_tkg_kernel` and others) print an INFO line. Called from the model's `forward`, they run under
`torch.compile(fullgraph=True)`, and Dynamo cannot trace `print`, so the first hardware compile failed at trace time. The planning is
plain integer arithmetic on shapes, so it does not belong in the graph at all:

```python
@functools.lru_cache(maxsize=None)
def _plan_frame_cached(*shape_args):
    with contextlib.redirect_stdout(io.StringIO()):  # helpers print; run them eagerly
        return _plan_frame_impl(*shape_args)


@torch._dynamo.assume_constant_result
def plan_frame(*shape_args):
    return _plan_frame_cached(*shape_args)
```

`torch._dynamo.assume_constant_result` makes Dynamo call the function eagerly at trace time and bake the result in as a constant.
That is correct only because every argument is a Python int or str fixed for the graph (block count, block size, folded batch,
LNC, kernel choice); never use it on a function of tensor values.

**Eligibility.** BF16 cache, at most 128 decode tokens per step and at most 7 per sequence; the global layers also stop at
`GEMMA4_D512_MAX_TOKENS` (16). Anything else (FP8 cache, larger buckets, speculative decoding) takes the PyTorch path.

**Prefill.** See [NKI prefill attention](#nki-prefill-attention) below.

## NKI prefill attention

`kernels/prefill_attention.py`, on by default for every model (`GEMMA4_PREFILL_KERNEL`; Gemma 4 31B, E2B, E4B, 26B-A4B and Gemma 3
1B / 4B / 12B / 27B, validated on Trn2). The design follows Armin Agha-Ebrahim's
(GitHub `arminagha1234`) Gemma 4 31B vLLM Neuron implementation, which first showed on Trainium2 that nki-library `attention_cte`
handles head_dim 256 and 512 and that windowing the prior of the sliding layers fixes long-prompt prefill. The code here is a
separate implementation on this folder's flat paged cache; the differences are listed below.

**Calling the kernel.** nki-library 2.34 `core/attention/attention_cte.py` allows head_dim up to 512 (`_MAX_HEAD_DIM`): Q is loaded in
128-wide d tiles for QK, V in 512-wide tiles for PV, and the flash section shrinks to `8192 // ceil(d / 128)` keys (2048 at d 512). The
plugin's `NF.flash_attention` checks `MAX_HEAD_DIM = 128` and sends larger heads to PyTorch. Rather than patching the installed plugin,
the model wraps the installed kernel itself the same way the wrapper does: `wrap_nki(nki.jit()(attention_cte))[lnc]`, Q pre-scaled and
`scale=1.0` (the kernel's sliding-window and prefix paths need it; Gemma 4's scale is 1.0 anyway), `softmax_dtype=float32`, Q as
`[heads, T, d]`, K as `[kv_heads, d, T]`, V as `[kv_heads, T, d]`. GQA is native (the kernel maps 8 query heads to 4 or 1 KV heads), and
the causal and sliding-window masks are built in the kernel.

**Later chunks.** On a segmented step (`kv_segment_size > 0`), the earlier tokens are the kernel's prior (`k_prior`, `v_prior`,
`prior_used_len`). The model gathers them with `kv_write.gather_kv` from the flat cache, after the write token of this step's cache
write (or of the source layer on a KV-shared layer), so the read is ordered after the write. The gathered blocks also hold this chunk's
own rows; they sit at or after `prior_used_len` and are masked, and the chunk itself is the kernel's active K/V.

**Trailing window.** A sliding layer reads `n = ceil(window / block) + 1` blocks (33 at block 32 for window 1024), a static count, from
a runtime start block `max(0, (cached - window + 1) // block)` of this request's block table row (the block of the first token inside
the window of the chunk's first query), and `prior_used_len = cached - start * block`.
The kernel's mask is shift-invariant: relative to a prior that starts at `start * block`, query `i` of the chunk is at
`prior_used_len + i` and the window `q - k < 1024` is the same as in absolute positions. Each layer uses its own block size (the HMA
groups are 32 for sliding and 64 for global on 31B). Global layers read the whole row. `GEMMA4_PREFILL_SWA_WINDOW=0` reads the whole
row on the sliding layers too (same result; the simulator test checks the two agree).

**Only live blocks are gathered.** Before the gather, every column of the row that is not a live block of this request is
pointed at the block holding the last cached token: unallocated columns (-1), the null block (0, where the decode padding rows of
other requests write) and, for sliding layers, blocks vLLM freed because they fell out of the window (the start block above is
the first one that can still be live). Those positions sit beyond `prior_used_len` or before the window and are masked, but on
Trn2 reading them was not harmless: 26B-A4B with 2048-token chunks gave a different greedy token on a 3,545-token prompt (a
4-logit miss against Hugging Face) only when other requests were decoding at the same time, and with the kernel on the sliding
layers only, or off on segmented chunks, it did not flip, which leaves the global layers' whole-table read.
`test_prefill_attention_sim.py::test_prior_block_ids_reads_only_live_blocks` checks the rule.

**Differences from the contributed implementation.**

- No site-packages patch (theirs raises the plugin's `MAX_HEAD_DIM` to 512 with `patch_wrapper_512.py`, which would also change every
  other plugin model's head_dim > 128 path).
- The prior is gathered through this folder's flat-cache NKI gather, ordered after the cache-write token, instead of `index_select`
  over separate K and V caches.
- Default on for every model. KV-shared layers (E2B / E4B) run it on the source layer's K/V and cache; Gemma 3's scale
  (`query_pre_attn_scalar ** -0.5`) is folded into Q; Gemma 3 27B (head_dim 128) also uses this path rather than the plugin's
  head_dim 128 wrapper. The fused QKV / `o_proj` flags stay 31B-only (measured there only).
- Decode is this folder's NKI decode path; the contributed version decodes in fp32 PyTorch over the full table.
- The fused QKV projection (`NF.qkv_proj`) is gated per layer on the fused width (`(q + 2 kv) x d <= 4096`, the kernel's limit: the
  sliding layers at TP=4), not on `world_size >= 8`. `GEMMA4_PREFILL_QKV=auto` turns it on at TP >= 16 (measured faster
  there, 4 % slower at TP=4); `NF.o_proj` stays opt-in (no measurable change).

**TP=32 (8 devices): where the time went, and what changed.** Both implementations profiled on the same `trn2.48xlarge`
(rank 0, one 16k-token single-shot prefill; one 8k chunk of a 63k prompt). The contributed version's prefill graph was 5 %
shorter (713 vs 760 ms device time at 16k; 482 vs 507 ms per 8k chunk at 63k). Host time between graphs was under 0.1 ms in
both, and the optimization level was not the cause (`-O1`, the contributed stack's level, measured the same as the 0.32
default `-O2`). Per layer, between the attention all-gather and reduce-scatter:

| Per layer, 16k tokens | this folder (before) | contributed | this folder (after) |
|---|---:|---:|---:|
| sliding attention block | 3.66 ms | 3.01 ms | 3.23 ms (KV split) |
| global attention block | 8.14 ms | 6.72 ms | 7.68 ms |
| MLP block | 4.27 ms | 3.85 ms | 4.05 ms (2.31 MLP) |

- The `attention_cte` kernel itself takes the same time in both (0.46 ms sliding, 2.4 ms global on core 0).
- **KV-cache write**: `kv_write.py`'s kernels ran their whole loop on both cores of the LNC=2 pair, so each core wrote every row
  (16.8 MB per sliding layer at 16k, 1.0 ms of GpSimd indirect DMA). The contributed version's `index_put_` moved 4.2 MB per core.
  The tiles now split by `program_id` (each row once), 1.0 to 0.55 ms. Also applies to decode and to the segmented-prefill gather.
- **QKV**: the contributed version fuses QKV + QK-norm + RoPE (`NF.qkv_proj`) at TP >= 8; this folder ran a PyTorch matmul plus
  separate norm / RoPE passes. Now on at TP >= 16.
- **MLP**: same Tensor-engine work (3.25 vs 3.30 ms of matmuls); the nki-library 2.34 CTE MLP spends 1.4 ms per layer on the
  Sync DMA queue loading weights in smaller pieces, where 2.31 streams them on GpSimd. The 2.31 kernel, vendored unchanged, is
  used where the per-rank width is 672 (TP=32); at TP=16 (1344) it was slower end to end.
- Collectives: identical sizes and counts (121 reduce-scatters of 176 MB, 121 all-gathers of 5.5 MB per 16k step), 224 vs 237 ms.

**Limits.** One request per segmented step (the kernel takes one `prior_used_len`; vLLM Neuron prefills one request per step). FP8
cache on a segmented chunk takes the PyTorch path (the prior would need dequantizing).

**Tests.** `test/unit/test_prefill_attention_sim.py` (simulator, one TP=4 rank: d 256 with 8/4 heads, d 512 with 8/1; single-shot at
LNC 1 and 2; segmented chunks with priors of 512 to 8192 tokens in permuted blocks with poisoned tails; window vs whole-row gather;
negative controls), and in-model tests in `test/unit/test_e_variants_model_cpu.py` (prefill and a chunked prefill through the
kernel; the fused QKV per-layer equality; `NF.o_proj`).

## Decode profile: 1 vs 8 sequences

vLLM Neuron 0.32.0.1.3.0, Gemma 4 31B, TP=4, LNC=2, `--max-model-len 12288`, `GEMMA4_D256_DECODE=1` (sliding layers on the NKI
kernel, global layers on PyTorch), 1024 input / 128 output tokens with `--ignore-eos`. Device profiles of rank 0, captured from a live
server during decode-only windows (all prompts prefilled, `C` requests running, none waiting). Median device wall time per decode
step:

| Component (ms per step, rank 0) | B=1 | B=8 | Change |
|---|---:|---:|---:|
| Global-layer attention (PyTorch, FP32, 10 layers) | 1.95 | 16.30 | **+14.35** |
| Global-layer KV gather (`kv_write.py`, indirect DMA) | 1.92 | 13.99 | **+12.07** |
| Sliding-window attention kernel (50 layers) | 4.61 | 12.61 | **+8.00** |
| MLP (nki-library `mlp_tkg`) | 16.85 | 17.38 | +0.53 |
| QKV projection | 3.06 | 3.60 | +0.54 |
| Output projection (all layers) | 2.93 | 2.21 | -0.72 |
| KV write | 0.77 | 0.49 | -0.28 |
| Collectives (125 all-reduce) | 2.03 | 2.21 | +0.17 |
| Norms, residual, RoPE | 1.28 | 1.99 | +0.71 |
| LM head, embedding, sampling, other | 1.35 | 1.61 | +0.26 |
| **Device step** | **36.89** | **72.64** | **+35.75** |

The system trace puts the step period at 41.6-42.6 ms at B=1 and 80.0-82.7 ms at B=8, of which 88-89 % is device time, so the step is
device-bound. Findings:

- 96 % of the growth is three items, all proportional to batch x **padded** context: global attention, the global KV gather and the
  sliding-window kernel. The MLP, projections and collectives are batch-invariant and bound by weight reads (the MLP reads 10.4 GB
  per step, 84 % of the HBM floor).
- The global KV gather reads the `max_model_len`-padded table: 251.7 MB per physical core per step at B=1 (10 layers x 192 blocks x
  64 tokens x 512 x 2 bytes x K and V), 10.7x the live ~1.1k-token context. The gather kernel runs on both physical cores without
  splitting the work, so both repeat the full gather.
- Global attention at B=8 computes QK^T over the full 12,288-token padded context in FP32 (8.05 GFLOP per step).
- In the sliding-window kernel, 96 % of the tensor-engine FLOPs are transposes; its vector and scalar engine time grows 14x and 28x
  from B=1 to B=8.

Levers, in the order the profile ranks them: `decode_context_length_buckets` to shrink the global table to the context bucket;
reading the global KV inside the d512 kernel (`GEMMA4_D512_DECODE=1`) or splitting the gather across the physical cores; less
transpose and vector work in the sliding-window kernel at B=8; asynchronous scheduling for the 5-10 ms host gap.

Measured effect of the first two (1024 input / 128 output tokens, one run each): context buckets [2048, 4096, 8192] took TPOT at 8
sequences from 103 ms to 64.7 ms and at 1 sequence from about 41 ms to 37.8 ms. Adding `GEMMA4_D512_DECODE=1` on top did not help
at this context (40.9 ms at 1 sequence, 67.0 ms at 8); it helped at 4k-token prompts and 4 sequences (79.5 ms to 70.7 ms).

Capture notes: the profiler's device buffer did not fit next to the 8-sequence KV setting, so B=1 was captured with a smaller KV
cache; the B=8 capture needed a temporary admission override in the plugin scheduler (not part of this folder). Neither changes the
decode graph that was profiled.

## The KV cache: one flat tensor per shared buffer

vLLM's hybrid KV-cache manager put the sliding and global layers on one buffer in our runs. The runner binds each layer's K and V as views
of that buffer, so the two layer types see the same bytes with different shapes (`[N, 4, 32, 256]` and `[N, 1, 64, 512]`, for blocks of 32
and 64 tokens). The model therefore:

1. builds **one** flat tensor per shared buffer, keyed on the bytes of the buffer and not on the layer's own shape, so every layer on the
   buffer gets the same object (`_flat_kv`);
2. keeps **no** other reference to the per-layer views (`bind_kv_cache` does not store `k_cache` or `v_cache`), so the compiler is never
   given overlapping inputs;
3. writes new K/V rows with an NKI kernel (one indirect DMA per tile of 128 rows; an out-of-range row index writes nothing) on the flat
   tensor, and reads blocks with a gather kernel; prefill reads through views derived inside the graph;
4. maps padded slots (`-1`) to the null block with `paged_slot_indices`. A plain `slot // block_size` sends slot -1 to the last block of
   the cache.

In one experiment, replacing the gather kernel with a static slice of the cache in torch (in a graph that also writes the cache through
the kernel) took a 6-layer build from 12.8 to 105.7 ms per token. The decode path therefore reads the cache only through kernels.

## Debugging story: decode time grew with the KV cache size

**Symptom.** The full model gave correct answers but needed about 840 ms per decode token. A host profile put the time inside the compiled
graph. On a 6-layer build the time followed the number of KV blocks: 99.2 ms at 1300 blocks and 27.2 ms at 450. Removing the cache write
brought it to 12.7 ms.

**Hypotheses that were tested and did not explain it:**

| Hypothesis | Test | Result |
|---|---|---|
| Attention math (GQA expansion, float32) | grouped attention without GQA expansion | 100.7 to 98.6 ms |
| The block gather | static slice instead of the gather | worse: 251 ms |
| `index_put_` lowers badly | `index_copy_`, or `index_put_` with one index | 99.6 ms and 160 ms |
| A custom NKI write kernel fixes it | indirect-DMA row write, bit-exact against `index_put_` | 93.5 ms |
| Reads must be ordered after the write | read the original cache, ordered with a token | 86.2 ms |
| Passing the whole `[2, ...]` tensor, or a flat one | whole or flat operand | write-back merges went from 12 to 6 per step, not to 0 |

**What it was.** The device profile showed HBM traffic dominated by twelve ops of the form `select(mask, pad(x), base)`, about 2 GB each
(6 layers times K and V). With `TORCH_LOGS=aot_graphs`, each cache write was followed by `pad`, `arange(<size of the whole buffer>)`, a
comparison and a `where`. AOTAutograd merged the two overlapping views into one synthetic base and regenerated each view from it (see the
CPU reproduction below). Every write through a view became an `as_strided_scatter` into the base, which lowered to that
`pad + arange + where` over the entire buffer.

A plain-PyTorch reproduction on CPU (`aot_function` with `keep_inference_input_mutations=True`):

| Inputs | Graph arguments | Write-back ops |
|---|---|---|
| two non-overlapping views, same shape | 2 | `copy_` |
| two overlapping views, different shapes | 1 (merged) | `as_strided_scatter`, `scatter` |
| one input (view or not) | 1 | `copy_` |

A reference model on the same stack (Llama 3.2 1B, which updates its cache inside the attention kernel) had no buffer-sized
`arange` or `where` in any of its graphs, and its graphs ended with direct `copy_` into separate K and V arguments.

**Result** (6-layer build, 3 repetitions each, greedy-token hash unchanged):

| KV blocks | before | after |
|---|---|---|
| 1300 | 99.2 ms/token | 12.8 ms/token |
| 450 | 27.2 ms/token | 12.7 ms/token |

Between 450 and 1300 blocks the time after the change was the same.

## Checklist for the next port with layers of different shapes

1. Time a short decode at two `--num-gpu-blocks-override` values. If the time follows the block count, the cause is not the attention math.
2. Compile with `TORCH_LOGS=aot_graphs` and count `arange(<buffer size>)` and `where` ops in the decode and prefill graphs. Classify graphs
   by what they contain (write and gather kernels present), not by order: the order changed between runs. Also count the KV graph
   arguments; here the graph had one flat KV argument of 85,196,800 elements.
3. In a device profile, group HBM bytes by HLO op. In our case a few buffer-sized `select` and `pad` ops dominated.
4. Make sure every layer that shares a buffer receives the same tensor object, and that no other view of that storage is reachable from
   the module.
5. Gate every optimization on a greedy-token hash of a fixed prompt.
6. Keep shape planning out of the traced graph: any helper that prints or branches on Python state fails under
   `fullgraph=True`. Wrap integer-only planning in `torch._dynamo.assume_constant_result` (see the NKI decode section).
7. The compile cache does not key on kernel source or environment flags: use a fresh `VLLM_CACHE_ROOT` per A/B arm.
