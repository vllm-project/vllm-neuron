# LLaVA-NeXT on Neuron: model card

This is the architecture and feature-status card of the code in this folder.
The model README (`../README.md`) has the usage, the tested setup and the
validation report.

## Files

| File | Contents |
|---|---|
| `plugin.py` | The `vllm.general_plugins` entry point: registers `LlavaNextForConditionalGeneration` with vLLM's `ModelRegistry` by its `"module:Class"` string |
| `factory.py` | The class that vLLM registers: vLLM's LLaVA-NeXT multimodal processor, the config and engine checks, and `from_configs` |
| `config.py` | The text, vision and top-level config dataclasses, built from the HF config |
| `model.py` | The Mistral text decoder, the `lm_head`, the image merge into the prompt, the KV cache wiring, the weight loading, and `embed_multimodal` |
| `vision_encoder.py` | The CLIP tower, the projector and the encoder cache write |
| `anyres.py` | The anyres layout on the host: crop grid, unpad region, token order, cache write indices, crop buckets |
| `weight_loaders.py` | The fused vision QKV loaders and the packed patch-embedding loader |
| `activation.py` | The CLIP MLP (NKI kernel, or torch where the kernel cannot run), with `_get_activation_fn` adapted from `vllm_neuron/functional/mlp.py` |

## Architecture

| Part | Parameter | Value (llava-v1.6-mistral-7b-hf) |
|------|-----------|-------|
| Text decoder (Mistral) | layers, hidden size, MLP width | 32, 4096, 14336 |
| | Q heads, KV heads, head dimension | 32, 8, 128 |
| | RoPE theta, RMSNorm eps | 1e6, 1e-5 |
| | attention | full causal on every layer (`sliding_window` null) |
| | vocabulary | 32064 (the image token is 32000) |
| Vision tower (CLIP ViT-L/14-336) | layers used, hidden size, heads | 23 of 24, 1024, 16 |
| | crop size, patches per crop | 336, 576 (24 x 24) and a class token |
| | activation, norm | `quick_gelu`, LayerNorm with bias |
| Projector | `linear_2(gelu(linear_1(x)))` | 1024 -> 4096 -> 4096 |

The checkpoint stores float16. The model loads it and runs in BF16.

The model uses the output of vision layer 22 (0-based; `vision_feature_layer
= -2`) and removes the class token (`vision_feature_select_strategy =
"default"`). It does not load `post_layernorm` and vision layer 23, because
the selected feature does not use them.

## Image path

1. vLLM's LLaVA-NeXT processor (the processor of vLLM's own class for this
   architecture, which the factory keeps) picks the grid pinpoint that fits
   the image best (`image_grid_pinpoints`), cuts one base crop and a grid of
   336 x 336 crops, and expands the one `<image>` token of the prompt to one
   token per image feature.
2. The model runner calls `embed_multimodal` with the pixel values and the
   image sizes. `anyres.plan_image_layout` gives, for each image, the crop
   count and the source of each image token: the 576 base-crop features first,
   then the grid feature map without the padding rows or columns that the
   processor added (`unpad`), with one `image_newline` at the end of each row.
   For example, a 640 x 480 image selects the 672 x 672 pinpoint: 5 crops, and
   2,340 image tokens (576 + 36 rows of 48 features and one newline).
3. Whole images are grouped into encoder calls of one compiled crop bucket.
   The encoder graph runs the crops (one crop in one 640-row attention block,
   the 63 padding rows masked by the attention bounds), the projector, and
   writes each feature and each newline to its encoder cache row
   (`index_put_` with the host-computed write indices). Features that the
   unpad step removes, and the padding crops, go to the scratch block.
4. The prefill graph reads the cached rows through the encoder slot mapping
   of the model runner and puts them in the image placeholder rows of the
   prompt embeddings (`NF.merge_multimodal_embeddings`).

The plugin reads the encoder hooks of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsEncoderCacheLayout`) through its own model
registry, which does not hold contrib models. For this model it therefore uses
its defaults: a merge factor of 1, so one encoder cache block holds
`encoder_attention_block_size` rows (640), and no per-step encoder budget.
`embed_multimodal` follows that layout: an image fills its cache blocks densely
and leaves the tail of its last block unused, and a step whose images do not
fit the largest bucket together runs as several encoder calls. The factory
declares none of these hooks.

## Kernel paths

- Text prefill: all-gather from sequence parallelism, the fused input
  RMSNorm + QKV + RoPE kernel (`NF.qkv_proj`), the KV cache write, causal
  `NF.flash_attention` over the tokens of the step, the output projection
  kernel (`NF.o_proj`) and a reduce-scatter. The KV cache write maps the
  write slots through `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so
  a padding slot (-1) writes the null block.
- Text decode: the fused attention block kernel (`NF.attention_decode`) with
  the input RMSNorm, QKV, RoPE, the in-place KV cache write and the output
  projection, then an all-reduce. At one KV head per rank the kernel gets a 3D
  view of the cache and the 2D block table; with more KV heads per rank it
  gets the per-head block table of `build_per_head_block_table`. The write
  slots come from `build_per_head_slot_mapping`.
- Text MLP: `NF.mlp`. Prefill normalizes on the sequence-parallel shard before
  the all-gather; decode folds the post-attention RMSNorm and the attention
  residual add into the kernel.
- The TP reductions of the text decoder (the reduce-scatter of prefill and the
  all-reduce of decode) sum the partial outputs in FP32 and cast the sum back
  to BF16 one time. A BF16 reduction would round at each step of the ring,
  while one full projection rounds its output one time.
- Vision: `NF.qkv_proj` with the fused `layer_norm1` and the QKV bias,
  `NF.flash_attention` with the crop bounds (non-causal), `NF.o_proj` and the
  CLIP MLP (`activation.vision_mlp`). The MLP runs the NKI MLP kernel with
  `skip_gate=True` and `ActFnType.Swish`, which the kernel computes as
  `x * sigmoid(1.702 * x)`, the CLIP `quick_gelu`. Where the kernel cannot run
  (CPU mode), the torch path of `NF.mlp` maps `Swish` to SiLU, so
  `activation.py` runs the same MLP in torch with `quick_gelu`. This is the
  only adapted plugin code: `_get_activation_fn` and a short torch MLP.
- The patch embedding (one matrix multiplication), the class and position
  embeddings, `pre_layrnorm`, `layer_norm2` and the projector stay in torch.
- The decode graph and the vision encoder graph compile at `-O3`
  (`compiler_args_for`); prefill keeps the base level.

## Parallelism

- Tensor parallelism of the text decoder over the Q and KV heads, the MLP
  intermediate dimension and the vocabulary (embedding and `lm_head`). With
  fewer KV heads than ranks, a group of ranks shares one KV head. TP 16 gives
  each rank 2 Q heads and 1 KV head.
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- Data parallelism of the vision tower over the crops of an encoder call
  (encoder DP, the default resolution of the encoder config): each rank
  encodes its share of the crops, and an all-gather collects them before the
  cache write. The encoder TP path (heads and MLP width sharded over the
  encoder TP group) is in the code; encoder TP above 1 is untested.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject a text
`hidden_act` other than `silu`, a sliding window, a RoPE type other than
`default`, a vision `hidden_act` other than `quick_gelu`, a projector
activation other than GELU, a list of vision feature layers, a feature
strategy other than `default`, a checkpoint without `image_newline`, a
quantization other than BF16 or a quantized checkpoint, a missing
`encoder_neuron_config`, an attention block other than one crop (640 for
336 x 336 crops), `encoder_graph_shapes`, encoder buckets whose largest one
holds fewer crops than one image needs, the disaggregated encoder roles, the
component data-parallel options, the FP8 packed KV cache, a KV cache dtype
other than BF16, speculative decoding, decode context parallelism, and a
prefill that would not run in one step (a step budget below the model length,
segmented prefill, or prefix caching).

A prompt can hold one image in the tested setup (`--limit-mm-per-prompt
'{"image": 1}'`). Precomputed image embeddings raise an error.

## Feature status

| Feature | Status |
|---|---|
| Text prompts, image prompts (one image) | Covered by `test/integration/test_model.py` on Trn2 (vLLM Neuron 0.32.0.1.3.0, logit validation against HF) and by `test/unit/test_tiny_e2e_cpu.py` on CPU |
| Anyres layout, unpad, `image_newline` | Covered by `test/unit/test_anyres.py` against transformers and by `test/unit/test_tiny_model_cpu.py` |
| Batch 1 and batch 4 | Covered by the integration test on Trn2 |
| `vllm serve` text completions | Serve smoke on Trn2: three short text prompts and one 2,330-token text prompt with 512 generated tokens, with no reference comparison. No image request went through the server |
| Context up to 2,374 tokens at a 4096-token model length | Covered by the integration test on Trn2 (2,358-token image prompt and 16 generated tokens) |
| Context up to 2,842 tokens | Reached only by the long-prompt serve smoke on Trn2 (2,330 prompt tokens and 512 generated tokens), with no reference comparison; longer contexts are untested |
| TP 16, LNC 1, encoder TP 1 and encoder DP 16 | Ran on Trn2: the integration test and the serve smoke |
| TP 2 with encoder DP 2, TP 1 | CPU unit tests only |
| Other TP or encoder TP degrees, LNC 2, Trn3 | Untested |
| More than one image per prompt | Untested |
| Chunked or segmented prefill, prefix caching | Rejected |
| Quantization, FP8 KV cache, speculative decoding | Rejected |
| LoRA, non-greedy on-device sampling | Untested |
