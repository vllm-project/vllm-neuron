# R-4B (RForConditionalGeneration): implementation card

This folder serves [YannQi/R-4B](https://huggingface.co/YannQi/R-4B) at
revision `0fbbf22db6867d9ac260d8181ac655fd915c9415` on the native vLLM Neuron
route. R-4B is a LLaVA-OneVision style model: a SigLIP vision tower, a
two-layer projector and a Qwen3-4B text decoder, with anyres image crops. A
request takes text, or text with one image, and gives text out.

## Architecture

| Parameter | Text decoder | Vision tower |
|---|---|---|
| Hidden size | 2560 | 1152 |
| Layers | 36 | 26 |
| Attention heads | 32 query, 8 KV (GQA) | 16 (full attention within a crop) |
| Head dimension | 128 | 72 |
| Intermediate size | 9728 (SwiGLU) | 4304 (GELU, tanh approximation) |
| Normalization | RMSNorm, QK RMSNorm before RoPE | LayerNorm |
| Position encoding | Default 1D RoPE, theta 1,000,000 | Learned position embedding (729 rows) |
| Vocabulary | 152000, LM head tied to the embedding | - |
| Image input | - | 384 x 384 crops, patch 14, 729 patches per crop |

The projector is LayerNorm, linear (1152 to 2560), GELU (erf) and linear
(2560 to 2560). The vision feature is the output of the last SigLIP encoder
layer (`vision_feature_layer` -1, strategy `full`); the SigLIP
`post_layernorm` is not applied, as in the checkpoint's model code.

The anyres packing puts the 729 tokens of the base crop first. Then it adds
the crop grid as one feature map, cut to the aspect ratio of the image (the
unpad step), with one `image_newline` token at the end of each row. The
packing order is that of `pack_image_features` in the checkpoint's model
code. A 384 x 384 image has a 1 x 2 grid (3 crops) and 1512 image tokens.

## Files

| File | Contents |
|---|---|
| `plugin.py` | The `vllm.general_plugins` entry point: `register()` registers the factory with vLLM's `ModelRegistry`. |
| `factory.py` | `RForConditionalGeneration` for vLLM's registry: vLLM's multimodal processor of the architecture, the `SupportsMultiModal` interface, the config and engine checks, and `from_configs`. |
| `config.py` | `RConfig`, `RTextConfig` and `RVisionConfig`, and the checks of the config features that the model implements. |
| `model.py` | The full model: the forward step, the LM head and the sampler, `embed_multimodal`, the encoder warmup inputs, the KV spec and the weight loading. |
| `text_model.py` | The text decoder, adapted from the BF16 Qwen3-VL text decoder of vLLM Neuron 0.32.0.1.3.0 with the default 1D RoPE in place of M-RoPE. |
| `vision_encoder.py` | `RVisionModel`: the SigLIP tower, the projector, the anyres gather and the encoder cache write. |
| `anyres.py` | The host-side anyres helpers: the grid selection, the unpad ranges, the packed token order and the patch rows of the crops. |

## Kernel paths

| Module | Prefill | Decode |
|---|---|---|
| Text attention | `NF.qkv_proj` (QK RMSNorm and RoPE fused), `NF.flash_attention`, `NF.o_proj` | `NF.attention_decode` |
| Text MLP | `NF.mlp` | `NF.mlp` |
| Vision attention | `NF.qkv_proj` with bias, `NF.flash_attention` with per-row bounds, `NF.o_proj` | - |
| Vision MLP | `NF.mlp` with `skip_gate=True` and the tanh GELU, intermediate dimension in chunks of at most 4096 columns | - |
| Image token merge | `merge_multimodal_embeddings` | - |

Each NF op has a torch fallback that its eligibility check selects, and the CPU
unit tests run the fallbacks. With segmented prefill (`kv_segment_size` in the
attention metadata) the prefill attention runs `NF.segmented_attention` over
the paged cache; that path is untested. The norms, the patch embedding, the
projector, the anyres gather and the LM head use torch.

## Parallelism

- The text decoder uses TP, with sequence parallelism between the layers in
  prefill. At TP 16 each rank holds 2 query heads and 1 KV head; each KV head
  is replicated on 2 ranks.
- The vision tower uses the encoder TP and DP groups of the plugin. The tested
  setup is encoder TP 1 with encoder DP 16: each rank holds the whole tower and
  encodes its share of the 768-row attention blocks, and the ranks all-gather
  the projected blocks. One block holds one crop (729 patch rows and 39 pad
  rows), and the attention bounds of every row are the 729 patch rows of its
  crop.
- The packed tokens of an image go into the on-device encoder cache, in cache
  blocks of 768 rows (R-4B has no token merge, so a cache block has the rows
  of one attention block).

## Feature status

| Feature | Status |
|---|---|
| Text prompts, image prompts (one image per prompt) | Implemented. Covered on vLLM Neuron 0.32.0.1.3.0 by `test/integration/test_model.py` (TP 16, LNC 1, model length 2,048, batch 1 and 4), and by the tiny model of `test/unit/test_tiny_model_cpu.py` (TP 2 on CPU). |
| One 384 x 384 image (3 crops) | Covered by the integration test. Other image sizes: the 3- and 5-crop grids of the tiny model on CPU only. |
| Prompts up to 1,529 tokens with 16 generated tokens (1,545 positions) | Covered by the integration test. The long-prompt serve smoke generates to 1,959 positions (a 1,447-token text prompt and 512 tokens) without a reference comparison. Longer contexts, up to the 40,960 positions of the config, are untested. |
| Encoder TP 1 with encoder DP 16 | Covered by the integration test. Encoder TP 2 and encoder DP 2 on CPU only (tiny model). |
| More than one image per prompt | Not supported (the HF model uses only the base crop then; vLLM's processor does not model it). |
| Video, precomputed image embeddings | Not supported: `embed_multimodal` raises. |
| Segmented (chunked) prefill | Implemented through `NF.segmented_attention`; untested. The factory refuses a chunked prefill without segmented prefill. |
| Quantization, FP8 KV cache | Not supported: the factory refuses them. |
| Disaggregated encoder roles | Not supported: the factory refuses `mm_encoder_only` and `mm_language_model_only`. |
| Prefix caching, LoRA, speculative decoding, non-greedy sampling | Untested. |
