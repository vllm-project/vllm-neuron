# Step-3.5-Flash: architecture and feature status

BF16 implementation of `stepfun-ai/Step-3.5-Flash` (`Step3p5ForCausalLM`) for
the native route of vLLM Neuron 0.32.0.1.3.0. The model uses all 45 decoder
layers and all 288 experts of the checkpoint. It does not use the 3
multi-token prediction (MTP) layers.

| File | Content |
|------|---------|
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point |
| `factory.py` | The registered `Step3p5ForCausalLM`: config checks, then the model |
| `config.py` | `Step3p5Config.from_configs` for the raw, the vLLM and the transformers config |
| `model.py` | Decoder, LM head, sampler, `get_kv_spec`, `bind_kv_cache`, `load_weights` |
| `attention.py` | Attention with the head-wise gate, prefill and decode |
| `moe.py` | Dense MLP, shared expert, routed experts |
| `layers.py` | Parallel layout, zero-centered RMSNorm, RoPE, router, SwiGLU clamp |
| `weights.py` | Weight loaders and checkpoint key mappings |

No shared plugin code is copied into this folder. The model imports the
shared building blocks of the release (`vllm_neuron.functional`,
`vllm_neuron.nn`, `vllm_neuron.model.kv_cache`, `vllm_neuron.model.neuron_config`,
the weight loaders and the parallel state).

## Architecture

| Parameter | Value |
|-----------|-------|
| hidden_size | 4096 |
| Decoder layers | 45 (the MTP layers 45-47 are not used) |
| Attention pattern | Full attention at layer `i % 4 == 0` (12 layers), sliding attention at the other 33 layers |
| Full attention | 64 query heads, RoPE theta 5e6, partial rotary factor 0.5 (64 of 128 dims), llama3 scaling |
| Sliding attention | 96 query heads, RoPE theta 1e4, full rotary, window 512 |
| KV heads, head_dim | 8, 128 |
| Attention scale | `head_dim ** -0.5` |
| QK norm | Zero-centered RMSNorm for each head, before RoPE |
| Output gate | `attn * sigmoid(g_proj(x))` for each head, before `o_proj` |
| Dense MLP | Layers 0-2, intermediate 11264 |
| MoE | Layers 3-44: 288 experts, top-8, intermediate 1280, one shared expert (1280) |
| Router | Sigmoid scores in fp32, selection-only bias, normalized weights, scale 3.0 |
| SwiGLU clamp | Routed experts of layers 43-44 (7), shared expert of layer 44 (16) |
| Normalization | Zero-centered RMSNorm `x * (1 + w)`, computed in fp32 |
| vocab_size | 128896, untied `lm_head` |

## Parallelism

The model uses TP and EP over one world group, with sequence parallelism in
prefill. EP splits the `tensor_parallel_size` ranks into `ep_degree` rows of
`tp_sub = tensor_parallel_size / ep_degree` ranks. Attention, the dense MLP,
and the shared expert shard over the `tp_sub` ranks of a row, and each row
holds a copy of them. The routed experts shard over the EP rows and over the
expert intermediate dimension. All collectives use the world group: the
copied layers scale their output weight by `1 / ep_degree` at load, so that
the world reduction gives the correct sum. `ep_degree` must be a power of 2,
which makes that scale exact in bf16.

The layout of the integration test is TP 64 with `ep_degree` 16 on one
trn2.48xlarge at LNC 2: `tp_sub` 4, so each rank has 16 (full) or 24 (sliding)
query heads and 2 KV heads, each EP row holds 18 experts, and the expert
intermediate shard is 320. The 64 query heads of `num_attention_heads` divide
by TP 64, so the vLLM head check passes. The model builds the head shards
itself, over `tp_sub` ranks only.

The constraints are: `tp_sub` divides 64, 96 and 8 (so `tp_sub` is 1, 2, 4 or
8), `ep_degree` divides 288, and the TP degree divides the vocabulary
(128896). With `--enable-expert-parallel`, set `ep_degree` in `neuron_config`:
the plugin default sets `ep_degree` to the TP degree, which gives `tp_sub` 1
and 288 / 64 experts, and the model rejects it.

## Partial RoPE in a permuted head layout

The full-attention layers rotate the first 64 of the 128 dims of each head,
with the HF rotate-half rule over those 64 dims. The loader permutes the dims
of each Q and K head, and of the `q_norm` and `k_norm` weights, with
`rope_head_permutation(128, 64)`: the first half of the new head holds rotary
dims 0-31 and pass-through dims 64-95, and the second half holds rotary dims
32-63 and pass-through dims 96-127. The RoPE tables put cos 1 and sin 0 on the
pass-through dims. The rotate-half rule over the full head then gives the HF
partial RoPE, and the pass-through dims do not change. Q and K get the same
permutation, so the attention scores do not change. The K cache holds K in
this order. The decode kernel and the torch paths therefore apply the
full-head RoPE that they support, with no partial-RoPE handling. The sliding
layers use the identity permutation.

## Kernels and torch paths

- Prefill attention: `NF.flash_attention` with the sliding window, or
  `NF.segmented_attention` when the runner passes a KV segment (prefix
  caching or chunked prefill, both untested).
- Decode attention: `NF.attention_decode` (the `attention_block_tkg` NKI
  kernel) without `W_out`. The kernel does the QKV projection, the QK norm,
  the RoPE and the paged attention. The model gives the kernel the
  zero-centered QK norm weight as `1 + w` in fp32. `NF.gen_attention_decode_mask`
  makes the causal mask and a banded mask for the sliding layers, for the 2 KV
  heads of the cache on each rank. The shared 2D block table goes to
  `NF.attention_decode`, which builds the per-head table of the kernel. The
  model writes the new K and V with `scatter_new_kv`, then applies the output
  gate and `o_proj` in torch. The decode context length must be a multiple of
  128.
- Prefill routed experts: `NF.moe_cte` (`shard_on_block`) with the gate clamp
  and the up clamp. The kernel clamps the gate before `silu`, so the model
  gives it `silu_inverse(limit)` as the gate upper limit. This equals the HF
  form `min(silu(g), limit)`, because `silu` is monotonic above its minimum.
  At LNC 1 the plugin runs `moe_cte` in its torch fallback, so the tested
  setup uses LNC 2.
- Decode routed experts: `NF.moe_tkg` (the `moe_tkg` NKI kernel) in
  all-expert mode with `POST_SCALE` affinities and the same clamps as prefill.
  Each rank runs its 18 local experts on all decode tokens. An expert that the
  router did not select has an affinity of 0. The torch expert path runs only
  when `can_run_kernel()` is false (CPU without the NKI simulator).
- Router: torch, in fp32. The checkpoint sets `need_fp32_gate`, and the
  modeling code that ships with the checkpoint computes the router logits in
  fp32. `NF.router` cannot apply a bias to the expert selection only. The
  top-k is an iterative argmax instead of `torch.topk`.
- Dense MLP and shared expert: torch for all layers. `NF.mlp` has no
  post-activation clamp.

## Load-time conversions

The loaders change the layout only. The one value change is an exact scale.

- Each HF Linear weight `[out, in]` is transposed to `[in, out]`.
- `q`, `k`, and `v` fuse into one `[H, q + 2 * kv]` tensor for each rank, in
  the permuted head layout of the full layers.
- The routed gate and up weights `[E, I, H]` fuse to `[E_local, H, 2 * I_shard]`.
- The routed down weight `[E, H, I]` becomes `[E_local, I_shard, H]`.
- `o_proj`, the dense `down_proj`, and the shared `down_proj` are multiplied
  by `1 / ep_degree`.
- The router weight and the router bias stay in fp32.

## KV cache

Each layer has one KV cache with the KV heads of the rank (2 at `tp_sub` 4)
and head_dim 128. The sliding layers also keep a full-length cache; the
attention code applies the 512-token window in its masks.

## Feature status

| Feature | Status |
|---------|--------|
| BF16 checkpoint, TP 64 + EP 16, LNC 2, one trn2.48xlarge | Device, vLLM Neuron 0.32.0.1.3.0: `test/integration/test_model.py` (both cases pass) and the `vllm serve` smoke |
| Batch 1 and batch 4 at a 2,048-token model length | Device: `test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` |
| Sliding window crossed in prefill and decode | Device: the 718-token prompt of `test/integration/test_model.py` (over the K5 bound; largest error against FP32 0.72x that of the CPU BF16 reference); CPU: `test/unit/test_tiny_engine.py` (16-token window) |
| Partial RoPE with llama3 scaling, permuted head layout | CPU: `test/unit/test_components.py`, `test/unit/test_tiny_engine.py` |
| Router, SwiGLU clamps, shared expert | CPU: `test/unit/test_components.py` |
| TP + EP layout, loaders, prefill and batched decode through vLLM | CPU: `test/unit/test_tiny_engine.py` (TP 4, `ep_degree` 2) |
| Prompts longer than 718 tokens, model lengths above 2,048 | Untested (the 1,452-token serve smoke checks lengths only) |
| Prefix caching, chunked or segmented prefill | Untested |
| Other TP degrees and `ep_degree` values, LNC 1, more than one node | Untested |
| Sampled (non-greedy) on-device sampling | Untested |
| MTP layers, speculative decoding | Not supported (the model rejects speculative decoding) |
| FP8 or other quantized weights | Not supported (the factory rejects them) |
| LoRA, `inputs_embeds` | Not supported |
