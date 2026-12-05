# MonkeyOCRv2 on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
MonkeyOCRv2: a SwiGLU ViT vision encoder with a 2 x 2 patch merger and a Qwen3
text decoder, in BF16. It is registered for the architecture
`MonkeyOCRv2ForCausalLM`. The target checkpoint is
`zenosai/MonkeyOCRv2-B-Parsing` at revision
`e8871a0057c98378219b369f924a25ba10f392bf`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `MonkeyOCRv2ForCausalLM`, the registered class: vLLM's multimodal interface, the multimodal processor (vLLM's Qwen2-VL processor with the MonkeyOCRv2 processing info), the config checks, then the build of the model |
| `config.py` | `MonkeyOCRv2Config` with the text (`text_config`) and vision (`vision_config`) sub-configs |
| `model.py` | The text decoder, the `lm_head`, the image merge into the prompt, the KV cache wiring, the weight loading, and the encoder hooks of the model runner |
| `vision_encoder.py` | The vision encoder and the merger, which write the image tokens into the on-device encoder cache |
| `vision_inputs.py` | The host-side 2D RoPE tables of the vision encoder |
| `vision_packing.py` | The host-side packing of the images into attention blocks, the attention bounds and the encoder cache slots, adapted from `vllm_neuron/model/qwen3_vl/utils/vision_block_packing.py` |

The text attention and MLP, the backbone and top-level forward, the vision
attention, MLP, merger and encoder cache write, the fused vision `qkv` loader
and the packing helpers are adapted from the Qwen3-VL model of the plugin
(`vllm_neuron/model/qwen3_vl/`) at vLLM Neuron 0.32.0.1.3.0, which has the same
tensor-parallel and block-packed layout. Each adapted module names its source
in its docstring. Nothing is imported from that package.

## Architecture

| Field | Value (MonkeyOCRv2-B) |
|-------|-------|
| Text decoder | Qwen3: 28 layers, hidden size 1024, SwiGLU MLP with intermediate size 3072, RMSNorm (eps 1e-6) |
| Text attention | GQA, 16 Q heads, 8 KV heads, head_dim 128, a per-head QK RMSNorm before the RoPE, full attention, no bias |
| Text RoPE | Default 1D RoPE, theta 1.0e6, `max_position_embeddings` 40960. Image tokens take their sequence positions |
| Vocabulary | 151936 (the tokenizer has 151643 base tokens and 151669 in all), `tie_word_embeddings` true; the checkpoint also stores `lm_head.weight`, with the same values as the embedding |
| Vision encoder | 12 layers, width 768, 12 heads, head_dim 64, patch 14 (a Conv2d with bias, then RMSNorm), SwiGLU MLP (`fc1`, `fc3`, `fc2`, no bias) with intermediate size 3072, RMSNorm (eps 1e-5), 2D RoPE (theta 1.0e4) with interleaved row and column frequencies, `post_trunk_norm` |
| Merger | LayerNorm (eps 1e-6), a 2 x 2 patch merge, then `mlp.0` (3072), erf GELU and `mlp.2` to 1024 |
| Image tokens | `<|image_pad|>` (151655) between `<|vision_start|>` and `<|vision_end|>`; one token for each 28 x 28 pixels |
| Dtype | BF16 |

## Image path

1. The processor of `factory.py` runs the checkpoint's processor (a Qwen2.5-VL
   processor with the Qwen2-VL image processor). It resizes the image so that
   each side is a multiple of 28 and its area is at most `max_pixels`, and
   vLLM's Qwen2-VL prompt update expands the one `<|image_pad|>` of the prompt
   to one token per 2 x 2 patch window.
2. The model runner calls `embed_multimodal` with the patches and their grid.
   It packs the images into attention blocks of
   `encoder_attention_block_size` rows (each image in one block, with bounds
   that keep the attention of each image to itself), computes the 2D RoPE
   tables, allocates the encoder cache blocks of each image and runs the
   compiled vision encoder. The encoder writes each merged row into its cache
   slot.
3. The prefill graph merges the cached image rows into the prompt embeddings
   at the image token positions (`merge_multimodal_embeddings`), through the
   encoder slot mapping of the runner.

The plugin reads the encoder cache layout of a model from its own model
registry, which does not hold contrib models, so the cache blocks of this
model have `encoder_attention_block_size` rows. An image fills its blocks from
the start, and the tail of its last block stays unused.

## Feature status

| Feature | Status | Notes |
|---|---|---|
| Text-only prompts | Tested | The integration test on vLLM Neuron 0.32.0.1.3.0 (a chat-format prompt and a raw prompt, 16 generated tokens each); the serve smokes on 0.32.0.1.3.0 ran four raw prompts of up to 248 tokens with no reference comparison |
| One image per prompt | Tested | The integration test on 0.32.0.1.3.0: one 448 x 448 page (1024 patches, 256 image tokens) through `LLM.generate`; not run through `vllm serve` |
| Several images per prompt | Untested on device | The CPU unit tests encode two and three images in one call |
| Video | Not supported | The checkpoint's code has no video path. The processor takes images only, and `embed_multimodal` rejects video inputs |
| TP | Tested at TP 8, LNC 1 | The integration test and the serve smokes on 0.32.0.1.3.0. The factory accepts TP 1, 2, 4, 8 and 16 (16 Q heads, 8 KV heads). The CPU unit tests run TP 1 and TP 2 |
| Encoder parallelism | Tested at encoder DP 8 (encoder TP 1) | The integration test on 0.32.0.1.3.0. Encoder TP must divide the 12 vision heads. The CPU unit tests run encoder TP 2 and encoder DP 2 |
| Context | Tested up to 291 tokens | The integration test on 0.32.0.1.3.0: the 275-token OCR prompt and 16 generated tokens, at a model length of 2048; longer contexts are untested |
| Prefill | One step per prompt | Used by the integration test and the serve smokes on 0.32.0.1.3.0. A chunked prefill needs segmented prefill (`kv_segment_size_buckets`), which is untested; the factory rejects a chunked prefill without it |
| Batch decode | Tested at batch 4 | The batch-4 integration case on 0.32.0.1.3.0 (each prompt in 4 rows) |
| On-device greedy sampling | Tested | The integration test and the serve smokes on 0.32.0.1.3.0; non-greedy sampling is untested |
| Quantization | Not supported | The factory accepts BF16 only |
| FP8 KV cache | Not supported | The factory accepts a BF16 KV cache only |
| Disaggregated encoder roles | Not supported | The factory rejects `mm_encoder_only` and `mm_language_model_only` |
| Prefix caching, LoRA, speculative decoding | Untested | |
