# Keye-VL-1.5 on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
Keye-VL-1.5: a SigLIP vision encoder, the `mlp_AR` projector, and a Qwen3
text decoder with a 3D M-RoPE, in BF16. It is registered for the architecture
`KeyeVL1_5ForConditionalGeneration`. The target checkpoint is
`Kwai-Keye/Keye-VL-1_5-8B` at revision
`b4d413e4f42a3999af1f5ba0e281c7d51d6b93de`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `KeyeVL1_5ForConditionalGeneration`, the registered class: vLLM's multimodal interface and vLLM's Keye-VL-1.5 processor, the config and engine checks, then the build of the model |
| `config.py` | `KeyeVL1_5Config` with the text (top-level fields) and vision (`vision_config`) sub-configs |
| `model.py` | The text decoder, the `lm_head`, the image merge into the prompt, the M-RoPE positions, the KV cache wiring, the weight loading, and the encoder hooks of the model runner |
| `vision_encoder.py` | The vision encoder and the projector, which write the image tokens into the on-device encoder cache |
| `vision_inputs.py` | The CPU inputs of the encoder (window order, bilinear position corners, vision RoPE) and the text M-RoPE positions |
| `vision_packing.py` | The block packing of the encoder inputs, adapted from `vllm_neuron/model/qwen3_vl/utils/vision_block_packing.py` |
| `weight_loaders.py` | The vision Q, K and V fusing loaders, the padded vision MLP loaders and the patch embedding loader |

The text decoder, the generation wiring (`model.py`), the vision encoder
forward with its cache write (`vision_encoder.py`) and the block packing
(`vision_packing.py`) are adapted from the Qwen3-VL model of vLLM Neuron
0.32.0.1.3.0 (`vllm_neuron/model/qwen3_vl/`). A contrib model cannot import
another model's package, and the Keye-VL-1.5 layers differ (see below), so
the folder holds its own copies. The shared building blocks (`NF.*` kernels,
`vllm_neuron.nn`, the KV cache helpers, the weight loaders, the merge of the
encoder cache into the prompt) come from the plugin.

## Architecture

| Field | Value (Keye-VL-1_5-8B) |
|-------|-------|
| Text decoder | Qwen3: 36 layers, hidden size 4096, SwiGLU MLP with intermediate size 12288, RMSNorm (eps 1e-6) |
| Text attention | GQA, 32 Q heads, 8 KV heads, head_dim 128, per-head RMSNorm on Q and K before the RoPE, no bias, full causal attention (`use_sliding_window` is false) |
| Text RoPE | 3D M-RoPE, theta 8.0e6, `mrope_section` [16, 24, 24]: chunk i of the rotary frequencies takes its position from the axis i % 3 (temporal, height, width), `max_position_embeddings` 131072 |
| Vocabulary | 151936, `lm_head` not tied to the embedding |
| Vision encoder | SigLIP: 27 pre-norm layers, hidden size 1152, 16 heads, head_dim 72, separate Q, K and V with bias, tanh-GELU MLP with intermediate size 4304, LayerNorm (eps 1e-6), `post_layernorm` |
| Vision input | 14 x 14 patches (one frame per patch), a learned 27 x 27 position table resized to the patch grid by bilinear interpolation (`align_corners` false), 2D RoPE over the (row, column) of each patch, theta 10000 |
| Projector (`mlp_AR`) | 2 x 2 merge (4608 dims), LayerNorm (eps 1e-5), Linear 4608 to 4608, GELU, Linear 4608 to 4096 |
| Image tokens | `<|vision_start|>`, one `<|image_pad|>` per merged token (h * w / 4), `<|vision_end|>`; vLLM's processor expands the one `<|image_pad|>` of the prompt |

## Differences from the Qwen3-VL model of the plugin

- Chunked M-RoPE sections (`[TTT...HHH...WWW]`), not interleaved.
- No deepstack levels: the encoder cache holds the main image tokens only.
- The patch embedding is a Conv2d with stride equal to its kernel. It runs as
  one matmul on the flattened patch.
- The vision checkpoint stores Q, K and V as separate tensors. The loaders
  fuse the head slices of each rank.
- The vision MLP uses the tanh GELU and runs through `NF.mlp` with
  `skip_gate=True`. Each rank pads its intermediate shard (538 columns at
  encoder TP 8) with zeros to 640 columns. At encoder TP 1 the 4352 padded
  columns are more than one prefill kernel call takes (4096), so the MLP runs
  as two calls of 2176 columns and adds the outputs. The zero padding is
  exact: the pad columns give `gelu(0) = 0`, and the pad rows of fc2 are zero.
- The vision RoPE and the 4-corner position blend run in FP32 and round to
  BF16 one time, as the FP32 RoPE and the FP32 `F.interpolate` of the
  checkpoint's forward do.
- The image processor gives the patches in raster order. The model reorders
  them into window order (the 4 patches of each 2 x 2 window together), so
  the projector merges 4 consecutive rows. The RoPE tables and the position
  corners use the same order. The attention is full over each image, so the
  order does not change it.
- An image's tokens fill its encoder cache blocks densely, and the tail of
  the last block can stay unused (see "Image path").

## Image path

1. vLLM's Keye-VL-1.5 processor (the processor of vLLM's own class for this
   architecture, which the factory keeps) runs the checkpoint's image
   processor and expands the `<|image_pad|>` placeholder to the image tokens.
2. The model runner calls `embed_multimodal` with the raster-order patches
   and the `(t, h, w)` grid of each image. The model splits the images of one
   call into encoder runs that fit the largest encoder bucket, packs the
   images into attention blocks (FFD packing, which keeps each image in one
   block and can put several images in one block), allocates the encoder cache
   blocks of each image, and builds the CPU inputs: the window-order patches,
   the position corners and FP32 weights, the FP32 RoPE tables, the
   block-local attention bounds and the cache slot of each merged row. Pad
   rows write to the scratch block. Every check runs before the first cache
   block is allocated.
3. The vision encoder graph runs the blocks (pads each block to a multiple of
   128 rows for the attention kernel), the projector, and writes the image
   tokens into the encoder cache.
4. The prefill graph reads the cached tokens through the encoder slot mapping
   of the model runner and puts them in the `<|image_pad|>` rows of the prompt
   embeddings (`merge_multimodal_embeddings`). `get_mrope_input_positions`
   gives the 3D positions: text positions count up on all axes; the tokens
   of an image take (0, row, column) of its merged grid, plus the position
   that follows the text before it; the text after it continues from the
   largest position plus one.

The plugin finds the encoder hooks of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsEncoderCacheLayout`) through its own model
registry, which does not hold contrib models. For this model it therefore uses
its defaults: a merge factor of 1, so one encoder cache block holds
`encoder_attention_block_size` rows (1024), no per-step encoder budget, and
no request check of the image size against the encoder blocks.
`embed_multimodal` handles the first two: an image fills its cache blocks
densely and leaves the tail of its last block unused (`EncoderCacheBlocks`
records the real rows of each block, and the readers skip the tail), and
several images in one step run as several encoder runs. An image with more
patches than the largest attention block raises a `ValueError` in the encoder
step. The factory declares none of these hooks.

## Kernel paths

| Component | Phase | Path |
|---|---|---|
| Text QKV | prefill | `NF.qkv_proj` with the fused QK RMSNorm and M-RoPE |
| Text attention | prefill | `NF.flash_attention` over the tokens of the step when segmented prefill is off (the tested setup), `NF.segmented_attention` over the paged KV cache when it is on |
| Text KV write | prefill | `index_put_` at the slots of `paged_slot_indices` (`vllm_neuron.model.kv_cache`), so a padding slot (-1) writes the null block |
| Text output | prefill | `NF.o_proj`, then a reduce-scatter |
| Text attention | decode | `NF.attention_decode` (QKV, QK RMSNorm, RoPE, attention, output projection, KV cache update) with the shared block table and slots, then an all-reduce |
| Text MLP | both | `NF.mlp` |
| Vision QKV | encoder | `NF.qkv_proj` with the bias |
| Vision attention | encoder | FP32 2D RoPE in torch, then `NF.flash_attention` with per-row bounds |
| Vision output | encoder | `NF.o_proj`, then an all-reduce and the bias |
| Vision MLP | encoder | `NF.mlp` with `skip_gate=True` and the tanh GELU, then an all-reduce and the fc2 bias |
| Projector | encoder | torch matmuls, column- then row-parallel, then an all-reduce |

The embeddings, the norms, the patch matmul, the position blend and the
sampling stay in torch. The decode graph and the encoder graph compile at
`-O3` (`compiler_args_for`); the prefill graph keeps the base level.

## Parallelism

| Feature | Status | Notes |
|---|---|---|
| Text TP | TP 8 at LNC 1 on device (vLLM Neuron 0.32.0.1.3.0); TP 2 in the CPU tests | TP 8 gives each rank 4 Q heads and 1 KV head. The TP degree must divide the 32 Q heads, the intermediate size and the 151936 vocabulary rows, and divide or be a multiple of the 8 KV heads. |
| Sequence parallelism (text prefill) | Yes | All-gather before attention and the MLP, reduce-scatter after. The prefill bucket must be larger than and divisible by the TP degree. |
| Vision encoder TP | Encoder TP 8 on device (vLLM Neuron 0.32.0.1.3.0); encoder TP 2 in the CPU tests | Set `"tp_size"` in `encoder_neuron_config`. The 16 heads and the 4304 intermediate columns must divide by it. |
| Vision encoder DP | Untested | Without `"tp_size"` the encoder runs at TP 1 and scatters the attention blocks over the encoder DP group. |
| Quantization | No | The factory refuses a quantization other than BF16 and a quantized checkpoint. |

## Limits

- The checkpoint geometry: SiLU in the text MLP, no attention bias, no
  sliding window, the M-RoPE with sections that cover the head dimension, the
  tanh GELU in the vision MLP, and the learned position table. The factory
  refuses other values.
- Images only. A video input raises a `ValueError`, and the factory refuses
  an engine whose `limit_mm_per_prompt` allows video.
- `encoder_neuron_config` is required. An image must fit one attention block
  (`encoder_attention_block_size` patches); the tested block holds 1024
  patches, for example a 448 x 448 image.
- One engine runs the vision encoder and the text decoder. The disaggregated
  encoder roles (`mm_encoder_only`, `mm_language_model_only`) are refused.
- Precomputed image embeddings (`image_embeds`) raise an error.
- The KV cache is BF16. A chunked prefill needs segmented prefill: the factory
  refuses `max_num_batched_tokens` below `max_model_len` when segmented
  prefill is off.

## Feature status

| Feature | Status | Covered by |
|---|---|---|
| Text and image prompts, one 448 x 448 image per prompt | Tested on device: PASSED at batch 1 and batch 4 on vLLM Neuron 0.32.0.1.3.0 | `test/integration/test_model.py` (TP 8, LNC 1; batch 1 and 4) |
| Image merge, M-RoPE positions, prefill with padding slots, decode | CPU only | `test/unit/test_tiny_model_cpu.py::test_image_prefill_and_decode_match_reference` (tiny checkpoint, TP 2) |
| Several images in one encoder call | CPU only | `test/unit/test_tiny_model_cpu.py::test_images_of_one_step_split_into_bucket_runs` |
| Image tokens of images of different sizes against the reference | CPU only: passes on a host CPU without Neuron devices (BC 0.9907), fails on the host CPU of the `trn2.48xlarge` (BC 0.9898, below 0.99); see the README validation report | `test/unit/test_tiny_model_cpu.py::test_image_encoder_matches_reference` |
| Images other than 448 x 448 | CPU only (tiny encoder; see the row above); untested on device | `test/unit/test_tiny_model_cpu.py`, `test/unit/test_vision_inputs.py` |
| More than one image in one prompt | CPU only (tiny checkpoint); untested on device | `test/unit/test_tiny_model_cpu.py::test_image_prefill_and_decode_match_reference` |
| Logit accuracy for prompts of fewer than 300 tokens with 16 generated tokens, at `--max-model-len 2048` | Tested on device | `test/integration/test_model.py` |
| Context up to 1,959 positions (a 1,447-token text prompt and 512 generated tokens) | Serve smoke on device: lengths and finish reason only, no reference comparison | README validation report (long-prompt serve smoke) |
| Positions above 1,959, up to 2,048 and beyond | Untested | - |
| Video | Not supported | - |
| Segmented (chunked) prefill | Untested | - |
| Prefix caching, LoRA, speculative decoding, pipeline parallelism | Untested or not implemented | - |
| Non-greedy on-device sampling | Untested | - |
