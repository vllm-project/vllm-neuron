# PaddleOCR-VL on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
PaddleOCR-VL: a SigLIP-style NaViT vision encoder, the 2 x 2 merge projector
and an ERNIE-4.5 style text decoder with 3D M-RoPE, in BF16. It is registered
for the architecture `PaddleOCRVLForConditionalGeneration`. The target
checkpoint is `PaddlePaddle/PaddleOCR-VL-1.6` at revision
`132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `PaddleOCRVLForConditionalGeneration`, the registered class: vLLM's multimodal interface and processor, the config checks, then the build of the model |
| `config.py` | `PaddleOCRVLConfig` with the text (`text_config`) and vision (`vision_config`) sub-configs, and the TP check |
| `model.py` | The text decoder, the `lm_head`, the image merge into the prompt, the M-RoPE positions, the KV cache wiring, the weight loading, and the encoder hooks of the model runner |
| `vision_encoder.py` | The vision encoder and the projector, which write the projected image rows into the on-device encoder cache |
| `vision_preprocessing.py` | The host-side patch order, position-grid weights, 2D RoPE tables, attention bounds and M-RoPE positions |
| `weight_loaders.py` | The loaders that fuse the vision q, k and v biases and turn the patch convolution into a matmul weight |

The text attention and MLP, the backbone and top-level forward, the vision
attention, MLP and projector, and two preprocessing functions are adapted from
the Qwen3-VL model of the plugin (`vllm_neuron/model/qwen3_vl/`), which has
the same tensor-parallel and block-packed layout. Each adapted class or
function names its source in its docstring. Nothing is imported from that
package.

## Architecture

| Field | Value (PaddleOCR-VL-1.6) |
|-------|-------|
| Text decoder | ERNIE-4.5 style: 18 layers, hidden size 1024, SwiGLU MLP with intermediate size 3072, RMSNorm (eps 1e-5) |
| Text attention | GQA, 16 Q heads, 2 KV heads, head_dim 128, full attention, no bias, no QK-norm |
| Text RoPE | 3D M-RoPE, theta 5.0e5, `mrope_section` [16, 24, 24] in contiguous chunks (temporal, height, width), `max_position_embeddings` 131072 |
| Vocabulary | 103424 (the tokenizer has 100295 base tokens and 101316 in all), separate `lm_head.weight` |
| Vision encoder | 27 layers, hidden size 1152, 16 heads, head_dim 72, patch 14 (Conv2d), tanh GELU MLP with intermediate size 4304, LayerNorm (eps 1e-6), 2D RoPE (theta 1.0e4), a learned 27 x 27 position grid resized per image (half-pixel bilinear) |
| Projector | LayerNorm (eps 1e-5), a 2 x 2 patch merge, then `linear_1`, erf GELU and `linear_2` to 1024 |
| Image tokens | `<|IMAGE_PLACEHOLDER|>` (100295) between `<|IMAGE_START|>` and `<|IMAGE_END|>`; one token for each 28 x 28 pixels |
| Dtype | BF16 |

Two settings of the transformers classes differ from the checkpoint's own
code, and this implementation follows the checkpoint:

- The checkpoint has a separate `lm_head.weight` and `tie_word_embeddings`
  false in `config.json`, but the transformers config class ties the head for
  this checkpoint (its text config defaults to a tied head, and the outer
  config takes that value). `load_weights` reads `lm_head.weight` when the
  checkpoint has it. The HF reference of the tests unties the head.
- The transformers vision embeddings resize the position grid with
  `align_corners=True`; the checkpoint's own code uses
  `align_corners=False` (half-pixel). The HF reference of the tests sets the
  latter.

## Image path

1. vLLM's PaddleOCR-VL processor (the processor of vLLM's own class for this
   architecture, which the factory keeps) resizes the image so that each side
   is a multiple of 28 and its area is at most `max_pixels`, and expands the
   one image token of the prompt to one token per 2 x 2 patch window.
2. The model runner calls `get_mrope_input_positions` for the 3D M-RoPE
   positions of the prompt (text tokens on the diagonal, image tokens on their
   `(t, h, w)` grid), and `embed_multimodal` with the pixel values.
   `vision_preprocessing.py` orders the patches so that each 2 x 2 window is
   four adjacent rows, and builds the position-grid corners and weights, the
   2D RoPE tables and the attention bounds in the same order. Each image takes
   one attention block of `encoder_attention_block_size` rows, so an image
   must have at most that many patches (the tested 1024-row block holds a
   448 x 448 image, the `max_pixels` of the tested setup).
3. One encoder call runs as many images as the compiled encoder graph has
   blocks. The encoder DP group splits the blocks, each rank encodes its
   blocks, and the projected rows are all-gathered and written into the
   encoder cache blocks of each image. The unused blocks of a call write to
   the scratch block.
4. The prefill graph reads the cached rows through the encoder slot mapping
   of the model runner (`merge_multimodal_embeddings` of
   `vllm_neuron.functional`) and puts them in the image placeholder rows of
   the prompt embeddings.

The plugin finds the encoder hooks of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsEncoderCacheLayout`, `SupportsMaxPixels`)
through its own model registry, which does not hold contrib models. For this
model it therefore uses its defaults: a merge factor of 1, so one encoder
cache block holds `encoder_attention_block_size` rows, no per-step encoder
budget cap, and no `max_pixels` check against the encoder block. The model
allocates the cache rows of each image itself, writes at most
`encoder_attention_block_size / 4` rows per image, and checks that each image
fits one encoder block. The factory declares none of these hooks.

## Kernel paths

- Text prefill: all-gather from sequence parallelism, the fused QKV +
  M-RoPE kernel (`NF.qkv_proj`), the KV cache write, attention, the O
  projection kernel and a reduce-scatter. The KV cache write maps the write
  slots through `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a
  padding slot (-1) writes the null block. With segmented prefill on
  (`kv_segment_size` in the metadata), attention is `NF.segmented_attention`
  over the cached context and the current chunk. Otherwise it is
  `NF.flash_attention` over the current step, which is the whole prompt (see
  Limits).
- Text decode: the fused attention kernel (`NF.attention_decode`) with QKV,
  RoPE, the in-place KV cache write and the O projection, then an all-reduce.
- Text MLP: `NF.mlp`, with a reduce-scatter in prefill and an all-reduce in
  decode.
- Vision: the patch matmul, the position-grid lookup and weighted sum,
  `NF.qkv_proj` with bias, the 2D RoPE in float32 (as the reference),
  `NF.flash_attention` with `bound_min` / `bound_max` per row (non-causal),
  `NF.o_proj`, the tanh GELU MLP, the post LayerNorm and the projector. The
  block rows are padded to a multiple of 128 for the attention kernel.
- The decode graph and the vision encoder graph compile at `-O3`
  (`compiler_args_for`); prefill keeps the base level.

## Parallelism

- Tensor parallelism of the text decoder over the Q and KV heads, the MLP
  intermediate dimension and the vocabulary (embedding and `lm_head`). With
  fewer KV heads than ranks, a group of ranks shares one KV head. TP 8 gives
  each rank 2 Q heads and 1 KV head. The fused decode kernel needs an even Q
  head count per rank, so the TP check accepts 1, 2, 4 and 8.
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- Data parallelism of the vision encoder over the attention blocks: in the
  tested setup the 8 ranks of the text decoder run the encoder at DP 8, one
  block each, and each rank holds the full encoder. Tensor parallelism of the vision encoder
  over its heads, the MLP width and the projector width
  (`encoder_neuron_config.tp_size`) is in the code; the CPU unit tests run
  encoder DP 2 only.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject projection
bias, a text `hidden_act` other than `silu`, a RoPE type other than
`default`, `mrope_section` values that do not fill `head_dim / 2`, a vision
`hidden_act` other than `gelu_pytorch_tanh`, a TP size other than 1, 2, 4 or
8, a quantization other than BF16, a missing `encoder_neuron_config`, the
disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`),
`encoder_graph_shapes` (the model needs explicit `num_encoder_input_buckets`
and one `encoder_attention_block_size`), an encoder attention block that is
not a multiple of 128, and an encoder bucket smaller than the block. Without
segmented prefill, the prefill attention sees only the tokens of the current
step, so the factory rejects `max_num_batched_tokens` smaller than
`max_model_len` in that case. `embed_multimodal` rejects video input and an
image with more patches than the encoder block. Speculative decoding raises an
error.

## Feature status

| Feature | Status |
|---|---|
| OCR request (one image and the task prompt), BF16 | Supported; covered by the integration test on vLLM Neuron 0.32.0.1.3.0 at TP 8 and LNC 1 (a 448 x 448 page, 1024 patches, 256 image tokens, a 269-token prompt, sent through `LLM.generate`): within every two-way bound at batch 1 and batch 4; CPU: `test/unit/test_tiny_e2e_cpu.py` and `test/unit/test_tiny_model_cpu.py` (tiny model, 448 x 448 and 448 x 308 images). No image request went through the server |
| Text prompt, model length 2048 | Covered by the integration test on vLLM Neuron 0.32.0.1.3.0 (6- and 11-token prompts; the 6-token prompt is over K5 at one generated token in both cases and within the per-prompt FP32 checks `PER_PROMPT_CHECKS`, which the test asserts); the serve smoke checks only that a completion comes back, and the 242-token long-prompt smoke only the token counts and the finish reason |
| Contexts above 285 tokens (the OCR prompt plus 16 generated tokens), model length above 2048 | Untested |
| Images larger than 1024 patches (`max_pixels` above 448 x 448) | Untested; needs a larger `encoder_attention_block_size` |
| One-step prefill (segmented prefill off) | Used by the integration test and the serve smoke on vLLM Neuron 0.32.0.1.3.0 |
| Batch decode | Covered by the batch-4 integration case on vLLM Neuron 0.32.0.1.3.0 (each prompt in 4 rows); other batch sizes are untested in the logit test |
| Segmented (chunked) prefill | In the code, untested |
| More than one image in one prompt | Untested |
| Encoder TP (`encoder_neuron_config.tp_size` > 1) | In the code, untested |
| On-device greedy sampling | Used by the integration test and the serve smoke |
| Non-greedy on-device sampling | Untested |
| Video input, disaggregated encoder | Not supported |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA | Untested |
| Speculative decoding | Not supported |
