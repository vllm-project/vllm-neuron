# H2OVL-Mississippi on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
H2OVL-Mississippi: an InternViT-300M vision encoder, a pixel shuffle with the
`mlp1` projector, and a Mistral text decoder, in BF16. It is registered for
the architecture `H2OVLChatModel`. The target checkpoint is
`h2oai/h2ovl-mississippi-2b` at revision
`50fe0c0661b595aaf709a8a6b92fc5c207a681e4`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `H2OVLChatModel`, the registered class: vLLM's multimodal interface and the H2OVL processor of this architecture, the config and engine checks, then the build of the model |
| `config.py` | `H2OVLChatConfig` with the text (`llm_config`) and vision (`vision_config` plus the top-level image fields) sub-configs |
| `model.py` | The text decoder (head padding, padded RoPE), the padded `lm_head`, the image merge into the prompt, the KV cache wiring, the weight loading, and the encoder hooks of the model runner |
| `vision_encoder.py` | The vision encoder, the pixel shuffle and `mlp1`, which write the image tokens into the on-device encoder cache |
| `weight_loaders.py` | The head-padding loaders of the text attention, the fused QKV loaders of the vision attention, and the patch and position embedding loaders |
| `mlp_fp32_out.py` | The text MLP with an fp32 down-projection output (see below) |

## Architecture

| Field | Value (h2ovl-mississippi-2b) |
|-------|-------|
| Text decoder | Mistral: 24 layers, hidden size 2560, SwiGLU MLP with intermediate size 6912, RMSNorm (eps 1e-5) |
| Text attention | GQA, 32 Q heads, 8 KV heads, head_dim 80, no bias, full causal attention (`sliding_window` is null) |
| Text RoPE | Default 1D RoPE, theta 10000, `max_position_embeddings` 8192 |
| Vocabulary | 32010 (32000 base ids and 10 added tokens), `lm_head` not tied to the embedding |
| Vision encoder | InternViT-300M: 24 pre-norm layers, hidden size 1024, 16 heads, head_dim 64, fused QKV with bias, exact-GELU MLP with intermediate size 4096 and biases, layer scale, LayerNorm (eps 1e-6) |
| Vision input | 448 x 448 tiles, 14 x 14 patches (1024 patches and a CLS token per tile), learned position embedding |
| Projector | Pixel shuffle v2 with ratio 0.5 (256 tokens of 4096 dims per tile), then `mlp1`: LayerNorm, Linear 4096 to 2560, GELU, Linear 2560 to 2560 |
| Image tokens | `<img>`, 256 `<IMG_CONTEXT>` per tile, `</img>`; vLLM's processor puts them in place of `<image>` |
| Dtype | BF16 |

## Text decoder details

- **Head padding.** The checkpoint head_dim is 80. The fused QKV kernel and
  the decode attention kernel need a head_dim that divides 512, so the model
  pads each head to 128. `pad_head_dim` puts the real dims `[0:40]` at
  `[0:40]` and `[40:80]` at `[64:104]`, so a RoPE pair `(j, j + 40)` becomes
  the pair `(j, j + 64)` of a 128-dim head. The RoPE tables
  (`padded_rope_half`) hold the 40 real frequencies and 24 pad slots
  (cos 1, sin 0) in each half. The pad dims are zero in Q, K and V, so they
  add nothing to `q . k` and give a zero attention output, and the softmax
  scale stays `80 ** -0.5`. The KV cache holds 128-dim heads.
- **KV heads at TP 16.** 8 KV heads at TP 16: each rank holds 1 KV head, which
  two ranks share (`padded_qkv_weight_loader` gives rank `r` the KV head
  `r // 2`).
- **Vocabulary padding.** 32010 does not divide by 16. The LM head pads each
  vocab shard to a multiple of 128 columns (2048 at TP 16), sets the logits of
  the pad columns to the lowest value of the dtype, and keeps the 32010 real
  columns in the gathered logits. The on-device sampler takes the argmax over
  the padded shards.
- **fp32 MLP partials.** At TP > 1 each rank's down projection is a partial
  sum. The model keeps the partial in fp32, reduces in fp32, and casts the sum
  to BF16 once, instead of a BF16 partial on each rank. `mlp_fp32_out.py` has
  this MLP. It is the part of `vllm_neuron/functional/mlp.py` that this call
  needs, adapted: the `mlp` function of vLLM Neuron 0.32.0.1.3.0 gives the
  nkilib kernel a `torch.dtype` for `output_dtype`, where the kernel takes an
  NKI dtype, and its decode (TKG) path cannot write an fp32 output for a BF16
  input. `mlp_fp32_out` runs the prefill (CTE) kernel with the fp32 NKI dtype
  at every token count (with zero rows added to a multiple of the LNC degree
  and removed after the call), and the torch path otherwise. It imports the
  kernel wrapper and the PSUM tiling check of `vllm_neuron/functional/mlp.py`
  instead of copying them.

## Image path

1. vLLM's H2OVL processor (the processor of vLLM's own class for this
   architecture, which the factory keeps) cuts an image into 448 x 448 tiles
   and expands the `<image>` placeholder of the prompt. With the checkpoint
   defaults, a prompt with one image uses multi-scale adaptive cropping (two
   cropping passes and a thumbnail tile, up to 13 tiles); a prompt with more
   than one image uses one pass (up to 7 tiles for each image).
2. The model runner calls `embed_multimodal` with the tile pixels. The model
   splits the images of one call into encoder runs that fit the largest
   encoder bucket, allocates the encoder cache blocks of each image, and pads
   a run to its bucket with zero tiles that write to the scratch block.
3. The vision encoder graph runs one tile in each 1024-patch attention block:
   it pads the 1025 rows of a tile to 1152 (a multiple of 128), keeps the pad
   rows out of every query row with per-row attention bounds, drops the CLS
   and pad rows after the last layer, then runs the pixel shuffle and `mlp1`,
   and writes the 256 tokens of each tile into the encoder cache. With
   encoder DP, each DP group encodes its slice of the tiles, and an
   all-gather collects the tokens before the cache write.
4. The prefill graph reads the cached tokens through the encoder slot mapping
   of the model runner and puts them in the `<IMG_CONTEXT>` rows of the prompt
   embeddings (`merge_multimodal_embeddings`).

The plugin finds the encoder hooks of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsEncoderCacheLayout`) through its own model
registry, which does not hold contrib models. For this model it therefore uses
its defaults: a merge factor of 1, so one encoder cache block holds
`encoder_attention_block_size` rows (1024), and no per-step encoder budget.
`embed_multimodal` handles both: an image fills its cache blocks densely and
leaves the tail of its last block unused (the runner reads only the real rows
of each block), and several images in one call run as several encoder runs.
The factory declares none of these hooks.

## Kernel paths

| Component | Phase | Path |
|---|---|---|
| Text QKV | prefill | `NF.qkv_proj` with the fused RoPE on the padded heads |
| Text attention | prefill | `NF.flash_attention` over the tokens of the step when segmented prefill is off (the tested setup), `NF.segmented_attention` over the paged KV cache when it is on |
| Text KV write | prefill | `index_put_` at the slots of `paged_slot_indices` (`vllm_neuron.model.kv_cache`), so a padding slot (-1) writes the null block |
| Text output | prefill | `NF.o_proj`, then a reduce-scatter |
| Text attention | decode | `NF.attention_decode` (QKV, RoPE, attention, output projection, KV cache update), with `build_per_head_block_table` and `build_per_head_slot_mapping` of `vllm_neuron.model.kv_cache`, then an all-reduce |
| Text MLP | both | `mlp_fp32_out` (CTE kernel, fp32 output) at TP > 1, then an fp32 reduce; `NF.mlp` at TP 1 |
| Vision QKV | encoder | `NF.qkv_proj` with the QKV bias |
| Vision attention | encoder | `NF.flash_attention` with per-row bounds |
| Vision output | encoder | `NF.o_proj`, then an all-reduce and the bias |
| Vision MLP | encoder | `NF.mlp` with `skip_gate=True` and exact GELU, then an all-reduce and the fc2 bias |
| `mlp1` | encoder | torch matmuls, column- then row-parallel, then an all-reduce |

The embeddings, the norms, the patch embedding (a matmul over the unfolded
patches), the pixel shuffle and the sampling stay in torch. The encoder graph
compiles at `-O3` (`compiler_args_for`); the prefill and decode graphs keep
the base level.

## Feature status

| Feature | Status |
|---|---|
| Text prompts, image prompts with one image | Implemented; covered by `test/integration/test_model.py` at TP 16 and LNC 1 (device results pending) and by `test/unit/test_tiny_model_cpu.py` on CPU |
| Batch 1 and batch 4 | Covered by the integration test (device results pending) |
| Prompts up to about 1,300 tokens at a 4096-token model length | Covered by the integration test (device results pending); longer prompts are untested |
| Images of 5 tiles (multi-scale adaptive cropping of a 448 x 448 picture) | Covered by the integration test (device results pending); other tile counts run only in the CPU unit tests |
| Several images in one call (encoder runs) | CPU unit tests only |
| Segmented (chunked) prefill | Implemented (`NF.segmented_attention`); untested |
| Encoder TP and DP other than TP 4 x DP 4 | CPU unit tests only (encoder TP 2 x DP 2) |
| Prefix caching, LoRA, speculative decoding, pipeline parallelism | Not supported or untested |
| Quantization, FP8 KV cache | Refused by the factory |
| Precomputed image embeddings, disaggregated encoder roles | Refused |
| Non-greedy on-device sampling, asynchronous scheduling | Untested |
