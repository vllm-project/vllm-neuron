# Mage-VL on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
Mage-VL: a ViT vision tower with a 3D RoPE and a 2 x 2 patch merger, and a
dense Qwen3 text decoder with 1D RoPE, in BF16. It is registered for the
architecture `MageVLForConditionalGeneration`. The target checkpoint is
`microsoft/Mage-VL` at revision `d88b153285f1633a61b2f693c59c8576693af185`,
which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `MageVLForConditionalGeneration`, the registered class: vLLM's multimodal interface, the image processor (Qwen2-VL image path), the config and engine checks, then the build of the model |
| `config.py` | `MageVLConfig` with the text (`text_config`) and vision (`vision_config`) sub-configs |
| `model.py` | The `lm_head`, the sampler, the image path of the model runner (`embed_multimodal`), the KV cache wiring and the weight loading |
| `text_model.py` | The text decoder and the merge of the image tokens into the prompt |
| `vision_encoder.py` | The vision tower, which writes the image tokens into the on-device encoder cache |
| `vision_rope.py` | The patch positions, the 3D RoPE tables and the RoPE channel permutation (CPU side) |
| `vision_packing.py` | The block packing of the vision inputs, adapted from `vllm_neuron/model/qwen3_vl/utils/vision_block_packing.py` |
| `weight_loaders.py` | The vision QKV loaders with the RoPE channel permutation, and the patch embedding loader |

The text decoder (`text_model.py`), the generation wiring (`model.py`), the
vision attention, MLP and merger with the cache write (`vision_encoder.py`)
and the block packing (`vision_packing.py`) are adapted from the Qwen3-VL
model of vLLM Neuron 0.32.0.1.3.0 (`vllm_neuron/model/qwen3_vl/`), with the
differences listed below. The shared building blocks (`NF.*` kernels,
`vllm_neuron.nn`, the KV cache helpers, the weight loaders, the merge of the
encoder cache into the prompt) come from the plugin.

## Architecture

| Field | Value (Mage-VL) |
|-------|-------|
| Text decoder | Qwen3: 36 layers, hidden size 2560, SwiGLU MLP with intermediate size 9728, RMSNorm (eps 1e-6) |
| Text attention | GQA, 32 Q heads, 8 KV heads, head_dim 128, per-head RMSNorm on Q and K before the RoPE, no bias, full causal attention |
| Text RoPE | 1D RoPE, theta 5.0e6, `max_position_embeddings` 262144; image tokens take their 1D token positions |
| Vocabulary | 151936, `lm_head` not tied to the embedding |
| Vision tower | ViT: 24 pre-norm layers, hidden size 1024, 16 heads, head_dim 64, fused QKV with bias, exact GELU MLP with intermediate size 4096, LayerNorm with bias (eps 1e-6), a LayerNorm after the patch embedding, no pooling head |
| Vision input | 16 x 16 patches, `temporal_patch_size` 1, a Conv2d patch embedding without bias; 3D (t, h, w) RoPE with a 4:6:6 frequency split, theta 10000, interleaved rotate_half |
| Merger | LayerNorm (eps 1e-6), 2 x 2 merge (4096 dims), Linear 4096 to 4096, GELU, Linear 4096 to 2560 |
| Image tokens | `<|vision_start|>`, one `<|image_pad|>` per merged token (h * w / 4), `<|vision_end|>`; the processor expands the one `<|image_pad|>` of the prompt |

## Differences from the Qwen3-VL model of the plugin

- 1D RoPE, not M-RoPE. The model does not implement `SupportsMRoPE`, so the
  model runner passes the 1D positions, as the checkpoint's code uses for
  image prompts.
- No deepstack levels: the encoder cache holds the main image tokens only.
- No learned position embedding in the vision tower: the 3D RoPE gives the
  position. The patch embedding is a Conv2d with stride equal to its kernel
  and no bias. It runs as one matmul on the flattened patch. A LayerNorm
  follows it.
- The vision RoPE rotates interleaved channel pairs. The QKV loaders permute
  the Q and K channels of each head (even channels first, odd second), and
  the RoPE tables use the same permutation, so the split rotate_half gives the
  same attention scores. The vision RoPE runs in FP32, as in the checkpoint's
  code.
- The text MLP pads each rank's intermediate shard to a multiple of 128 with
  zeros (608 to 640 channels at TP 16). The pad columns give zero
  activations and the pad rows of `down_proj` are zero, so the output does not
  change.
- An image's tokens fill its encoder cache blocks densely, and the tail of
  the last block can stay unused (see "Image path").

## Image path

1. The processor of `factory.py` runs the checkpoint's image processor
   (`Qwen2VLImageProcessor`, which writes the patches of each 2 x 2 window
   next to each other) and expands the `<|image_pad|>` placeholder to the
   image tokens. It reuses vLLM's Qwen2-VL prompt expansion for images.
2. The model runner calls `embed_multimodal` with the patches and the
   `(t, h, w)` grid of each image. The model splits the images of one call
   into encoder runs that fit the largest encoder bucket, packs the images
   into attention blocks (FFD packing, which keeps each image in one block
   and can put several images in one block), allocates the encoder cache
   blocks of each image, and builds the CPU inputs: the BF16 patches, the FP32
   RoPE tables of the patch positions, the block-local attention bounds and
   the cache slot of each merged row. Pad rows write to the scratch block.
   Every check runs before the first cache block is allocated.
3. The vision encoder graph runs the blocks (it pads each block to a multiple
   of 128 rows for the attention kernel), the merger, and writes the image
   tokens into the encoder cache.
4. The prefill graph reads the cached tokens through the encoder slot mapping
   of the model runner and puts them in the `<|image_pad|>` rows of the prompt
   embeddings (`merge_multimodal_embeddings`).

The plugin finds the encoder hooks of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsEncoderCacheLayout`, `SupportsMaxPixels`)
through its own model registry, which does not hold contrib models, so it
uses its defaults: a merge factor of 1 (one encoder cache block holds
`encoder_attention_block_size` rows, 1024), no per-step encoder budget, and
no request check of the image size. `embed_multimodal` handles the first two:
an image fills its cache blocks densely and leaves the tail of its last block
unused (`EncoderCacheBlocks` records the real rows of each block), and several
images in one step run as several encoder runs. An image with more patches
than the largest attention block raises a `ValueError` in the encoder step;
`"max_pixels": 262144` in `--mm-processor-kwargs` makes the image processor
resize every image to at most 1024 patches.

## Kernel paths

| Component | Phase | Path |
|---|---|---|
| Text QKV | prefill | `NF.qkv_proj` with the fused QK RMSNorm and RoPE |
| Text attention | prefill | `NF.flash_attention` over the tokens of the step when segmented prefill is off (the tested setup), `NF.segmented_attention` over the paged KV cache when it is on |
| Text KV write | prefill | `index_put_` at the slots of `paged_slot_indices` (`vllm_neuron.model.kv_cache`), so a padding slot (-1) writes the null block |
| Text output | prefill | `NF.o_proj`, then a reduce-scatter |
| Text attention | decode | `NF.attention_decode` (QKV, QK RMSNorm, RoPE, attention, output projection, KV cache update) with the shared block table and slots, then an all-reduce |
| Text MLP | both | `NF.mlp` |
| Vision QKV | encoder | `NF.qkv_proj` with the bias |
| Vision attention | encoder | FP32 3D RoPE in torch, then `NF.flash_attention` with per-row bounds |
| Vision output | encoder | `NF.o_proj`, then an all-reduce and the bias |
| Vision MLP and merger | encoder | torch matmuls with the exact GELU, column- then row-parallel, then an all-reduce and the bias |

The embeddings, the norms, the patch matmul and the sampling stay in torch.
The decode graph and the encoder graph compile at `-O3`
(`compiler_args_for`); the prefill graph keeps the base level.

## Parallelism

| Feature | Status | Notes |
|---|---|---|
| Text TP | TP 16 at LNC 1 on device (integration test and serve smokes, vLLM Neuron 0.32.0.1.3.0); TP 2 in the CPU tests | TP 16 gives each rank 2 Q heads and 1 KV head. The TP degree must divide the 32 Q heads, the 9728 intermediate channels and the 151936 vocabulary rows, and divide or be a multiple of the 8 KV heads. |
| Sequence parallelism (text prefill) | Yes | All-gather before attention and the MLP, reduce-scatter after. The prefill bucket must be larger than and divisible by the TP degree. |
| Vision TP | Encoder TP 16 on device (integration test); encoder TP 2 in the CPU tests | Set `"tp_size"` in `encoder_neuron_config`. The 16 heads, the 4096 intermediate channels and the 4096 merger channels must divide by it. |
| Vision DP | Untested | Without `"tp_size"` the encoder runs at TP 1 and scatters the attention blocks over the encoder DP group. |
| Quantization | No | The factory refuses a quantization other than BF16 and a quantized checkpoint. |

## Limits

- The checkpoint geometry: SiLU in the text MLP, no attention bias, no
  sliding window, the default 1D RoPE; a LayerNorm vision tower without the
  pooling head and without merger position embeddings, `temporal_patch_size`
  1 and the exact GELU. The factory and the config refuse other values.
- Images only. A video input raises a `ValueError`, and the factory refuses
  an engine whose `limit_mm_per_prompt` allows video. The StreamMind gate of
  the checkpoint is not part of generation and is not implemented.
- `encoder_neuron_config` is required. An image must fit one attention block
  (`encoder_attention_block_size` patches); the tested block holds 1024
  patches, for example a 512 x 512 image.
- One engine runs the vision tower and the text decoder. The disaggregated
  encoder roles (`mm_encoder_only`, `mm_language_model_only`) are refused.
- Precomputed image embeddings (`image_embeds`) raise an error.
- The KV cache is BF16. A chunked prefill needs segmented prefill: the factory
  refuses `max_num_batched_tokens` below `max_model_len` when segmented
  prefill is off.

## Feature status

| Feature | Status | Covered by |
|---|---|---|
| Text and image prompts through `LLM.generate`, one 448 x 448 image per prompt, up to 240 positions (a 224-token prompt and 16 generated tokens) | Working on device (TP 16, LNC 1; batch 1 and 4) | `test/integration/test_model.py` |
| Text prompts through `vllm serve`, up to 1,959 positions in one prefill step | Working on device (TP 16, LNC 1); token counts only for the long prompt, no reference comparison | Serve smokes in the README validation report |
| vLLM processor, encoder cache and image request through the model runner | Working on device (TP 16); CPU at TP 1 | `test/integration/test_model.py`; `test/unit/test_tiny_e2e_cpu.py` (tiny checkpoint) |
| Image merge, prefill with padding slots, decode | Working on device (TP 16, one image); CPU at TP 2 | `test/integration/test_model.py`; `test/unit/test_tiny_model_cpu.py::test_image_prefill_and_decode_match_reference` (tiny checkpoint) |
| Text prefill and decode | Working on device (TP 16); CPU at TP 2 | `test/integration/test_model.py`; `test/unit/test_tiny_model_cpu.py::test_text_prefill_and_decode_match_reference` |
| Image tokens of images of different sizes, cache blocks of `encoder_attention_block_size` rows (128 in the test) and of 8 rows | CPU only | `test/unit/test_tiny_model_cpu.py::test_image_encoder_matches_reference` |
| Several images in one encoder call | CPU only | `test/unit/test_tiny_model_cpu.py::test_images_of_one_step_split_into_bucket_runs` |
| Vision RoPE and patch positions against the checkpoint's code | CPU only | `test/unit/test_vision_rope.py` |
| Images other than 448 x 448, more than one image in one prompt | CPU only (tiny checkpoint); untested on device | `test/unit/test_tiny_model_cpu.py` |
| Image requests through `vllm serve` | Untested | - |
| Positions above 240 (logits) and 1,959 (serve), model lengths above 2,048, up to `max_position_embeddings` | Untested | - |
| Video, the StreamMind gate | Not supported | - |
| Segmented (chunked) prefill | Untested | - |
| Prefix caching, LoRA, speculative decoding, pipeline parallelism | Untested or not implemented | - |
| Non-greedy on-device sampling | Untested | - |
