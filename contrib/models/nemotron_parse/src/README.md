# Nemotron-Parse v1.1 on vLLM Neuron

This directory holds the `NemotronParseForConditionalGeneration` implementation
for the native route (`neuron_native`). The target checkpoint is
`nvidia/NVIDIA-Nemotron-Parse-v1.1`, a document-parsing model: it reads one
page image and writes the page text as markdown, with optional bounding boxes
and element classes.

## Architecture

| Part | Value |
|------|-------|
| Image encoder | RADIO v2.5-H (ViT-H/16): 32 pre-norm blocks, width 1280, 16 heads, MLP 5120 (exact GELU), LayerNorm eps 1e-6 |
| Encoder input | One 2048 x 1648 image: 128 x 103 patches, 4 CLS tokens and 4 registers, CPE position embedding (top-left crop of the 128 x 128 grid) |
| Neck | `conv1` (1x1, 1280 to 1024), LayerNorm, `conv2` (1x4, stride 4 along the width), LayerNorm; summary row from the 3 teacher CLS tokens through `sum_proj` and a LayerNorm |
| Encoder rows | 128 x 25 + 1 = 3201 rows of width 1024 for each image |
| Decoder | MBart decoder: 10 layers, d_model 1024, 16 heads (MHA, head_dim 64), MLP 4096 (exact GELU), pre-LN with bias, scaled embedding, embedding LayerNorm and final LayerNorm, no position embedding |
| Vocabulary | 52352, untied `lm_head` |
| Compute dtype | BF16 (the checkpoint stores FP32) |

### Decoder with an image prefix

The checkpoint is an encoder-decoder model: each decoder layer has causal
self-attention and cross-attention to the encoder rows. vLLM Neuron serves it
as a decoder with an image prefix:

- The processor (`processor.py`) inserts 3201 placeholder tokens (`<s>`, id 0)
  at the start of the decoder prompt, one for each encoder row. The text prompt
  follows. vLLM's own processor for this architecture is an encoder-decoder
  processor, so `factory.py` registers this one in its place.
- `embed_multimodal` runs the encoder and writes the 3201 rows of each image
  into one block of the on-device encoder cache
  (`encoder_attention_block_size` must be at least 3201).
- Each decoder layer has one paged KV cache. Prefill computes the
  cross-attention K/V of the encoder rows and writes them to the rows below
  position N = 3201. The self-attention K/V of the text tokens go to the rows
  from N on.
- Self-attention reads the rows `[N, pos]`, and cross-attention reads the rows
  `[0, N)`. The decoder has no position embedding, so the absolute position of
  a text token has no numerical effect.
- In decode, a padding row of the batch has a position below N. Its attention
  bounds keep it on its own token, so that it stays finite.

The decoder keeps its residual stream in FP32 and rounds it once, after the
final LayerNorm. The LayerNorms before the decode attention and the MLP run in
FP32 and round once.

### Config and processor

The checkpoint config is remote code, and its RADIO config needs `timm`.
`hf_config.py` gives native config classes with the same fields, and
`plugin.py` registers them with `transformers.AutoConfig`, so vLLM loads the
config without remote code. The native config sets `is_encoder_decoder` to
false, because the model is served as a decoder.

The processor makes the pixels natively (the remote image processor needs
`albumentations` and OpenCV): RGB, a resize that keeps the aspect ratio when
the image is larger than 2048 x 1648, centre padding with black, and the CLIP
mean and standard deviation. The resize uses OpenCV when it is installed and a
torch bilinear resize otherwise.

## Files

| File | Content |
|------|---------|
| `plugin.py` | `vllm.general_plugins` entry point: the config classes and the factory |
| `hf_config.py` | Native HF config classes for the checkpoint config |
| `factory.py` | The registered class: vLLM's class with this folder's processor, and `from_configs` for the Neuron runner |
| `processor.py` | The decoder-prefix multimodal processor and the image preprocessing |
| `config.py` | `NemotronParseConfig` with the decoder and encoder sub-configs |
| `model.py` | The decoder, the KV-cache layout, `embed_multimodal` and the weight loading |
| `radio_encoder.py` | The RADIO encoder and the neck |
| `weight_loaders.py` | Load-time layout changes of the encoder tensors; the fused QKV loaders are adapted from `vllm_neuron/model/qwen3_vl/weight_loaders.py` at v0.32.0.1.3.0 |

## Parallelism

Tensor parallelism shards the decoder heads, the decoder MLP and the
vocabulary, and the encoder TP group shards the encoder heads and the encoder
MLP. The head counts (16 and 16), the MLP sizes and the vocabulary must divide
by the TP size, so TP 1, 2, 4, 8 and 16 are legal. The device test uses TP 8 with
encoder TP 8: 2 decoder Q heads, 2 KV heads and 2 encoder heads on each rank.

- No sequence parallelism: each rank holds the whole prefill sequence.
- The patch embedding, the position embedding and the neck are replicated.
- Prefill uses the NKI flash attention with key bounds; decode uses the fused
  attention kernel with a per-head block table.
- The decode and encoder graphs compile at `-O3` (`compiler_args_for`), unless
  the caller sets an optimization level.

## Feature status

The statuses come from the code in this folder and from the tests in `test/`.
Device results are pending.

| Feature | Status |
|---|---|
| BF16 weights (FP32 checkpoint, BF16 compute) | Implemented; CPU tiny end-to-end test |
| One image for each prompt, 2048 x 1648 processor size | Implemented; device test pending |
| TP 8 at LNC 1, single node | Device test pending |
| TP 1, 2 on CPU (tiny checkpoint) | CPU tiny end-to-end test |
| Batch > 1, padding rows in a decode batch | CPU tiny end-to-end test; device test (batch 4) pending |
| Prompts of 3201 image rows plus a short text prompt, 16 output tokens, `max_model_len` 4096 | Device test pending |
| Longer text or output (up to 4096 positions) | Untested |
| Contexts above 4096 (the checkpoint allows 9000) | Untested |
| Prefill in one step (`max_num_batched_tokens` and the prefill bucket at least the prompt and at least 3328) | Required |
| Chunked or segmented prefill, prefix caching | Not supported |
| Text-only requests (no image) | Not supported; the output is not meaningful |
| More than one image in a prompt | Not supported |
| Repetition penalty with on-device sampling | Untested |
| Speculative decoding | Not supported (the decode path takes one token for each sequence) |
| Quantization, FP8 KV cache, LoRA | Not supported |

## Tests

- `test/unit/test_nemotron_parse_cpu.py`: the entry point, the config loading
  without remote code, vLLM's resolution of the factory and the processor, the
  config mapping and the rejected configs, the image preprocessing, the weight
  loaders and the weight mappings.
- `test/unit/test_tiny_e2e.py`: a tiny random checkpoint served by `LLM(...)` in
  CPU mode at TP 1 and TP 2, against the PyTorch reference, after the encoder
  warmup of each worker.
- `test/integration/test_model.py`: the real checkpoint on Neuron at TP 8,
  batch 1 and batch 4, logits against the PyTorch reference.
- `test/nemotron_parse_reference.py`: the reference (plain torch RADIO and
  neck, `transformers.MBartForCausalLM` decoder).
