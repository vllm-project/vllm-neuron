# LightOnOCR on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
LightOnOCR: a Pixtral vision encoder, the LightOnOCR projector and a Qwen3 text
decoder, in BF16. It is registered for the architecture
`LightOnOCRForConditionalGeneration`. The target checkpoint is
`lightonai/LightOnOCR-1B-1025` at revision
`7e3e7b0cb83e237e7d237af5a583a002ea632547`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `LightOnOCRForConditionalGeneration`, the registered class: vLLM's multimodal interface and processor, the config checks, then the build of the model |
| `config.py` | `LightOnOCRConfig` with the text (`text_config`) and vision (`vision_config` plus the projector fields) sub-configs |
| `model.py` | The text decoder, the `lm_head`, the image merge into the prompt, the KV cache wiring, the weight loading, and the encoder hooks of the model runner |
| `vision_encoder.py` | The Pixtral vision tower and the projector, which write the merged image tokens into the on-device encoder cache |
| `vision_preprocessing.py` | The host-side patch order, patches, 2D rope tables and attention bounds of one image |
| `merge_image_embeds.py` | The merge of the cached image tokens into the prompt embeddings |
| `mlp_norm.py` | An FP32 RMSNorm for the CPU path of the decode MLP, adapted from `_torch_rms_norm` in `vllm_neuron/functional/mlp.py` (see Kernel paths) |

## Architecture

| Field | Value (LightOnOCR-1B-1025) |
|-------|-------|
| Text decoder | Qwen3: 28 layers, hidden size 1024, SwiGLU MLP with intermediate size 3072 |
| Text attention | GQA, 16 Q heads, 8 KV heads, head_dim 128, per-head RMSNorm on Q and K before RoPE (QK-norm), full attention, no bias |
| Text RoPE | Default 1D RoPE, theta 1.0e6, `max_position_embeddings` 8192 |
| Vocabulary | 151936, `lm_head` tied to the embedding |
| Vision tower | Pixtral: 24 layers, hidden size 1024, 16 heads, head_dim 64, patch 14, 2D axial RoPE (theta 1.0e4), SiLU gated MLP with intermediate size 4096, RMSNorm (eps 1e-5) |
| Projector | RMSNorm, a 2 x 2 patch merge (`merging_layer`), then `linear_1`, GELU and `linear_2`, no bias |
| Image tokens | `<|image_pad|>` (151655); one token for each 28 x 28 pixels, no break or end tokens |
| Dtype | BF16 |

The checkpoint's `config.json` has `model_type` "mistral3"; vLLM builds a
`Mistral3Config`, and `LightOnOCRConfig.from_configs` reads its text and
vision sub-configs.

## Image path

1. vLLM's LightOnOCR processor (the processor of vLLM's own class for this
   architecture, which the factory keeps) resizes the image so that its
   longest edge is at most 1540 pixels and each side is a multiple of 28, and
   expands the one `<|image_pad|>` token of the prompt to one token per merged
   image token.
2. The model runner calls `embed_multimodal` with the pixel values.
   `vision_preprocessing.py` orders the patches so that each 2 x 2 merge
   window is four adjacent rows, pads them to the encoder attention block, and
   sets the attention bounds to the real patches. One image runs in one block:
   the tested block of 12288 rows holds the largest image (110 x 110 = 12100
   patches).
3. The vision encoder graph runs the tower and the projector and writes the
   merged tokens (one quarter of the block rows) to the start of the encoder
   cache block that the image owns. The rows past the image's tokens are zero.
4. The prefill graph reads the cached tokens through the encoder slot mapping
   of the model runner and puts them in the image placeholder rows of the
   prompt embeddings.

The plugin finds the encoder hooks of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsEncoderCacheLayout`) through its own model
registry, which does not hold contrib models. For this model it therefore uses
its defaults: a merge factor of 1, so one encoder cache block holds
`encoder_attention_block_size` rows (12288), and no per-image encoder budget.
The model owns one cache block for each image and writes at most 3072 merged
rows into it, so these defaults fit; the block count comes from the
scheduler's encoder cache budget. The factory declares none of these hooks.

## Kernel paths

- Text prefill: all-gather from sequence parallelism, the fused input
  RMSNorm + QKV + QK-norm + RoPE kernel (`NF.qkv_proj`), the KV cache write,
  attention, the O projection kernel and a reduce-scatter. The KV cache write
  maps the write slots through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) writes the null block.
  With segmented prefill on (`kv_segment_size` in the metadata), attention is
  `NF.segmented_attention` over the cached context and the current chunk.
  Otherwise it is `NF.flash_attention` over the current step, which is the
  whole prompt (see Limits).
- Text decode: the fused attention block kernel (`NF.attention_decode`) with
  the input RMSNorm, QKV, QK-norm, RoPE, the in-place KV cache write and the O
  projection, then an all-reduce. At one KV head per rank the kernel gets a 3D
  view of the cache and the 2D block table; with more KV heads per rank it
  gets the per-head block table of `build_per_head_block_table`. The write
  slots come from `build_per_head_slot_mapping`.
- Text MLP: `NF.mlp`. Decode folds the post-attention RMSNorm and the
  attention residual add into the kernel. When the NKI kernel cannot run (CPU
  mode), the torch path of `NF.mlp` would normalize in BF16, which differs
  from the FP32 `Qwen3RMSNorm` of HF; the decode MLP then adds the residual
  and normalizes with `mlp_norm.py` (FP32, then cast back) before `NF.mlp`.
  This is the only copied code: one function of 10 lines, so that the CPU
  path matches HF without a change to the shared MLP.
- Vision: `NF.qkv_proj`, the 2D rope in torch, `NF.flash_attention` with
  `bound_min` / `bound_max` per row (non-causal), `NF.o_proj` and `NF.mlp`.
  The patch embedding, the norms, the projector and the cache write are torch.
- The decode graph and the vision encoder graph compile at `-O3`
  (`compiler_args_for`); prefill keeps the base level.

## Parallelism

- Tensor parallelism of the text decoder over the Q and KV heads, the MLP
  intermediate dimension and the vocabulary (embedding and `lm_head`). With
  fewer KV heads than ranks, a group of ranks shares one KV head. TP 8 gives
  each rank 2 Q heads and 1 KV head.
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- Tensor parallelism of the vision encoder over its 16 heads and the MLP
  intermediate dimension (`encoder_neuron_config.tp_size`, 8 in the tested
  setup); the patch embedding, the norms and the projector are replicated.
  The encoder data-parallel path (the blocks scatter across the encoder DP
  group) is in the code and untested.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject a text
`hidden_act` other than `silu`, attention bias, `use_sliding_window=True`, a
RoPE type other than `default`, a projector with bias or an activation other
than GELU, a `vision_feature_layer` other than the last layer, a vision
`head_dim` that does not give the hidden size, a quantization other than BF16,
a missing `encoder_neuron_config`, the disaggregated encoder roles
(`mm_encoder_only`, `mm_language_model_only`), an encoder attention block that
is not a multiple of 128, and an encoder bucket larger than the block. Without
segmented prefill, the prefill attention sees only the tokens of the current
step, so the factory rejects `max_num_batched_tokens` smaller than
`max_model_len` in that case. Precomputed `image_embeds` raise an error; send
the image as pixel data.

## Feature status

| Feature | Status |
|---|---|
| OCR request (one image and an instruction), BF16 | Supported; covered by the integration test on vLLM Neuron 0.32.0.1.3.0 at TP 8 and LNC 1, batch 1 and 4 (a 1176 x 1540 page, 9240 patches, 2310 image tokens, 16 generated tokens), through `LLM.generate`; not run through `vllm serve`. CPU: `test/unit/test_tiny_e2e_cpu.py` and `test/unit/test_tiny_model_cpu.py` (tiny model, 392 x 504 image) |
| Text prompt, model length 4096 | Covered by the integration test on 0.32.0.1.3.0 (`The color of the sky is`, 16 generated tokens); the serve smokes on 0.32.0.1.3.0 ran three short prompts and one 2,311-token prompt with no reference comparison |
| Contexts above 2,345 tokens (the OCR prompt plus 16 generated tokens) | No logit check; the long-prompt serve smoke reached 2,823 positions with no reference comparison |
| Contexts above 2,823 tokens, model length above 4096 | Untested |
| One-step prefill (segmented prefill off) | Used by the integration test and the serve smokes on 0.32.0.1.3.0 (prompts of up to 2,329 tokens) |
| Batch decode | Covered by the batch-4 integration case on 0.32.0.1.3.0 (decode graph for 4 sequences) |
| Segmented (chunked) prefill | In the code, untested |
| More than one image in one prompt | Untested |
| On-device greedy sampling | Used by the integration test and the serve smokes on 0.32.0.1.3.0 |
| Non-greedy on-device sampling | Untested |
| Precomputed image embeddings, disaggregated encoder | Not supported |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
