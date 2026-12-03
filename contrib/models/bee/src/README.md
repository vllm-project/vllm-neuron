# Bee-8B-RL on Neuron: architecture and feature status

`Open-Bee/Bee-8B-RL` (`BeeForConditionalGeneration`, revision
`ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8`) is a LLaVA-OneVision style
vision-language model: a SigLIP vision tower, a two-layer projector and a
Qwen3-8B text decoder. This folder runs it in BF16 on the native backend of
vLLM Neuron 0.32.0.1.3.0.

## Architecture

| Parameter | Value |
|---|---|
| Text decoder | Qwen3, 36 layers, hidden size 4096, intermediate size 12288, SiLU gated MLP |
| Text attention | 32 Q heads, 8 KV heads, head dim 128, per-head QK RMSNorm before RoPE, default RoPE (theta 1e6), full causal attention, no bias |
| Vocabulary | 152000, separate `lm_head` (no tied embeddings) |
| Vision tower | SigLIP, 26 layers, hidden size 1152, 16 heads (head dim 72), LayerNorm with bias |
| Vision MLP | intermediate size 4304, GELU with the tanh approximation |
| Tile | 384 x 384 pixels, patch size 14, 27 x 27 = 729 patches |
| Vision feature | the output of the last encoder layer, without `post_layernorm` (`vision_feature_layer` -1, strategy `full`) |
| Projector | LayerNorm(1152), Linear(1152, 16384), GELU (erf), Linear(16384, 4096), with biases |
| Image layout | `anyres_max_6`: one base tile and a grid of up to 6 x 6 tiles; unpad; bilinear downscale of a large grid; one `image_newline` row at the end of each row |
| Image token ID | 151669 |

## Files

| File | Content |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point. It registers the factory with vLLM's `ModelRegistry` by the lazy `"module:Class"` string. |
| `factory.py` | The `BeeForConditionalGeneration` class that vLLM resolves. It keeps vLLM's Bee processor (`LlavaNextMultiModalProcessor` with `BeeProcessingInfo`), declares `SupportsMultiModal`, checks the configs and the engine settings, and builds the model of `model.py`. |
| `config.py` | `BeeConfig`, `BeeTextConfig` and `BeeVisionConfig` from the HF config (a `PretrainedConfig`, a dict or a `config.json` path). They reject the settings that the model does not implement. |
| `model.py` | The model: LM head, on-device sampler, the host side of the image encode (`embed_multimodal`), the KV-cache spec and the weight loading. |
| `text_model.py` | The Qwen3 text decoder, adapted from `vllm_neuron/model/qwen3/model.py` of vLLM Neuron 0.32.0.1.3.0 without its FP8 KV-cache, Eagle3 and prompt-embedding paths, and with the image merge in prefill. A contrib folder does not import another model's package, so the layers are in this file. |
| `vision_encoder.py` | The SigLIP tower, the projector and the anyres pack in one graph that writes the image rows into the encoder cache. |
| `anyres.py` | Host helpers of the image layout: the tile grid, the unpad and downscale geometry, the 4-tap gather plan and the patch unfold. |

## Data flow of an image

1. vLLM's processor runs the checkpoint's HF image processor (one base tile
   and a grid of tiles, 384 x 384 each) and expands `<image>` to the image's
   tokens.
2. `embed_multimodal` computes the layout of each image, allocates its
   encoder-cache blocks (729 rows each), and splits the images into encoder
   calls that fit the largest bucket. An encoder call runs the smallest bucket
   that holds its tiles.
3. The vision graph embeds the patches (a matmul on unfolded patches), runs the
   26 SigLIP layers with one tile in each attention block (729 rows, padded to
   768 for the attention kernel, with per-row bounds), and runs the projector.
4. A 4-tap gather builds the image rows: the 729 base tile rows, then the
   unpadded grid rows, bilinearly downscaled when the grid is larger than
   about 6 tiles, with one newline row at the end of each row. A copied row is
   one tap with weight 1. The graph writes the rows into the encoder cache
   with `index_put_`; the unused rows of a bucket go to the scratch block.
5. In prefill, the text decoder merges the image rows at the image token
   positions through the encoder slot mapping of the runner
   (`merge_multimodal_embeddings`).

## Kernel paths

| Component | Phase | Path |
|---|---|---|
| Text QKV projection, QK RMSNorm and RoPE | prefill | `NF.qkv_proj` |
| Text attention | prefill | `NF.flash_attention`, or `NF.segmented_attention` with segmented prefill |
| Text output projection | prefill | `NF.o_proj` |
| Text attention block | decode | `NF.attention_decode` (QKV, QK RMSNorm, RoPE, attention and output projection in one kernel) |
| Text MLP | prefill and decode | `NF.mlp` |
| Image merge | prefill | `merge_multimodal_embeddings` |
| Vision QKV projection | encoder | `NF.qkv_proj` with bias |
| Vision attention | encoder | `NF.flash_attention`, bidirectional, with per-tile bounds |
| Vision output projection | encoder | `NF.o_proj` |
| Vision MLP and projector | encoder | `NF.o_proj` as a dense GEMM |

The patch embedding matmul, LayerNorm, GELU, RMSNorm, the anyres gather and
the encoder cache write stay in torch.

The projector computes its LayerNorm and its GELU in FP32 and rounds each
output to BF16, and the all-reduce sums the BF16 partial results of `linear_2`
of the TP ranks in FP32 and rounds once, after the bias. On the host CPU,
PyTorch computes the BF16 LayerNorm and GELU of the HF model with FP32
arithmetic inside the kernels as well. The weights and the outputs of every
layer stay BF16.

## Parallelism

- Text decoder: tensor parallelism. At TP 16 each rank holds 2 Q heads and
  1 KV head (each KV head on 2 ranks). Prefill uses sequence parallelism
  (reduce-scatter after the embedding, all-gather before each attention and
  MLP block, all-gather of the final hidden states). Decode keeps every token
  on every rank and all-reduces after each block. The LM head is
  column-parallel on the vocabulary.
- Vision tower: encoder tensor parallelism. Each rank holds `16 / TP` of the
  vision heads and shards the MLP and the projector. The per-rank MLP and
  projector sizes are zero-padded to a multiple of 128 for the GEMM kernel;
  the zero columns give zero output, so the result does not change. Every
  rank runs every tile. Encoder data parallelism is not supported.
- KV writes go through `paged_slot_indices` from `vllm_neuron.model.kv_cache`,
  which sends the padding slot -1 to the null block. Decode with more than one
  KV head per rank uses `scatter_new_kv`.

## Configuration

- `encoder_neuron_config`: `encoder_attention_block_size` 729 (one tile),
  each `num_encoder_input_buckets` value a multiple of 729, a largest bucket of
  at least 37 tiles (26973 rows; the tested buckets are 2916 and 29160), and
  `tp_size` equal to the TP degree.
- One encoder-cache block holds 729 rows, the plugin's default for a model
  without a custom cache layout. An image takes `ceil(rows / 729)` blocks.
- BF16 only. Quantized checkpoints and the FP8 KV cache are rejected.
- With segmented prefill off (the tested setup: `--max-num-batched-tokens`
  equal to `--max-model-len`), prefix caching must be off. A smaller step
  budget turns on the plugin's segmented prefill, which is untested.

## Feature status

| Feature | Status |
|---|---|
| Text prompts, batch 1 and batch 4, TP 16, LNC 1 | Covered by `test/integration/test_model.py` (two text prompts of 6 and 11 tokens, 16 generated tokens); passed on vLLM Neuron 0.32.0.1.3.0 (README validation report). |
| One image per prompt, batch 1 and batch 4, TP 16, LNC 1 | Covered by `test/integration/test_model.py` (one 1920 x 1080 image: 16 tiles, unpad and downscale, 5,090 image tokens, in the 40-tile bucket); passed on vLLM Neuron 0.32.0.1.3.0. Through `LLM.generate` only; no image request went through `vllm serve`. |
| Image layout (tile grid, unpad, downscale, newline rows, token count) | Covered by `test/unit/test_anyres.py` on CPU for 7 image sizes. |
| Vision tower, projector, image merge, prefill with padding slots, decode | Covered by `test/unit/test_tiny_model_cpu.py` on CPU (tiny random checkpoint, TP 2, encoder TP 2). |
| Weight loading and TP sharding | Covered by `test/unit/test_tiny_model_cpu.py` (tiny checkpoint) and `test/unit/test_config.py` (the mappings against the tensor names of the pinned checkpoint). |
| `vllm serve` with text prompts, TP 16, LNC 1 | Ran on vLLM Neuron 0.32.0.1.3.0: three short `/v1/completions` requests and one 5,095-token prompt with 512 generated tokens (5,607 positions), with no reference comparison. |
| Logit accuracy above 5,135 positions | Untested; the long-prompt serve smoke reached 5,607 positions with no reference comparison. |
| Contexts above 5,607 tokens | Untested. |
| The 4-tile encoder bucket, other image sizes on the device | Untested. |
| More than one image per prompt | Untested. |
| Segmented prefill | Untested. |
| Other TP degrees, LNC 2, Trn3 | Untested. |
| Video, precomputed image embeddings, disaggregated encoder roles | Not supported. |
| Quantization, FP8 KV cache, speculative decoding, prefix caching or chunked prefill without segmented prefill | Rejected by the factory. |
