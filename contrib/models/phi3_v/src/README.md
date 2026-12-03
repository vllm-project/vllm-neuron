# Phi-3-Vision (`Phi3VForCausalLM`): architecture and feature status

This folder implements `microsoft/Phi-3-vision-128k-instruct` (revision
`ed2772fabe9dc9acd0caad54b62761d92520cc44`) for the `neuron_native` backend of
vLLM Neuron 0.32.0.1.3.0. The model takes image and text input and gives text
output through standard vLLM generation.

## Files

| File | Content |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point. It registers `Phi3VForCausalLM` by the lazy `"phi3_v_neuron.factory:Phi3VForCausalLM"` string. |
| `__init__.py` | The package. Its names load on first use, so the entry point stays cheap. |
| `factory.py` | The class that vLLM registers. It keeps vLLM's Phi-3-Vision multimodal processor, declares `SupportsMultiModal`, validates the configs and builds the model through `from_configs`. |
| `config.py` | `Phi3VConfig` (`from_configs`), `Phi3VTextConfig`, `Phi3VVisionConfig`, and the image-token arithmetic. |
| `model.py` | The text decoder and the composed model: `forward`, `get_kv_spec`, `bind_kv_cache`, `load_weights`, `embed_multimodal`. |
| `vision_encoder.py` | CLIP, the HD transform and the projector, and the CPU-side gather plan. |
| `weight_loaders.py` | Checkpoint-to-shard loaders: the fused QKV and gate/up tensors, the padded head layout, the CLIP QKV fusion and the patch GEMM weight. |

The model code imports only the shared building blocks of the plugin
(`vllm_neuron.functional`, `vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils`, `vllm_neuron.model.neuron_config`,
`vllm_neuron.model.interfaces`, the parallel-state, checkpoint and
weight-loader utilities) and vLLM's public model and multimodal APIs. It
copies no plugin module.

## Architecture

| Part | Configuration |
|---|---|
| Text decoder | Phi-3: 32 layers, hidden size 3072, MLP size 8192, 32 query heads and 32 KV heads, head dimension 96, vocabulary 32064, RMSNorm, SiLU gated MLP, no bias |
| Position | LongRoPE (`su`): `original_max_position_embeddings` 4096, `max_position_embeddings` 131072. A step uses the long factors when one of its positions is 4096 or more, else the short factors |
| Image encoder | CLIP ViT-L/14 at 336 px, 16 heads. The model reads the output of layer 22, so layers 0 to 22 run |
| HD transform | A global crop and up to 16 sub crops (the processor's `num_crops` 16). 2x2 token merge, learned `sub_GN` and `glb_GN` separators, sub crops before the global crop |
| Projector | `Linear(4096, 3072)`, exact GELU, `Linear(3072, 3072)` |
| Image tokens | `h * 12 * (w * 12 + 1) + 157` for a grid of `h` x `w` sub crops. The largest image has 2653 tokens |
| Precision | BF16, the dtype of the checkpoint, for the weights and activations of every layer. The torch RMSNorm computes its variance in FP32, as the reference `Phi3RMSNorm` does |

## Topology

The tested setup is TP 16 on one trn2.48xlarge at LNC 1: 16 ranks, one
physical NeuronCore each.

- 16 is the largest TP degree: the CLIP encoder has 16 heads.
- Each rank holds 2 query heads and 2 KV heads of the text decoder, and one
  CLIP head (`encoder_neuron_config.tp_size` 16).
- One encoder call holds a bucket of 20 crops (`num_encoder_input_buckets`
  `[20]`): one image of up to 17 crops, or several smaller images. The model
  groups the images of a step into buckets and runs one encoder call per
  group.
- The text decoder uses sequence parallelism in prefill (all-gather before
  attention and MLP, reduce-scatter after) and tensor parallelism in decode
  (all-reduce).

### Padded head layout

The text head dimension is 96. The fused RoPE of the decode kernel accepts
64 or 128, so the attention keeps each head in a slot of width 128:
`[d0..d47, 0 x 16, d48..d95, 0 x 16]`.

- RoPE on 128 pairs element `i` with element `i + 64`. That is the pair of
  element `i` and element `i + 48` of the 96-wide head, so the rotation is
  exact.
- The QKV weight has zero columns and the O weight zero rows in the pad
  slots. The pad elements of Q, K and V are 0, so the attention output does
  not change. The softmax scale stays `96 ** -0.5`.
- The KV cache stores 128 elements per head. This adds a third to the KV cache
  and to the attention compute.

## Kernel map

| Component | Phase | Implementation |
|---|---|---|
| Text QKV projection with fused RMSNorm | prefill | `NF.qkv_proj` |
| Text RoPE | prefill | torch, on the padded layout, after the QKV kernel |
| Text KV cache write | prefill | `index_put_` with `paged_slot_indices`, which sends padding slots (-1) to the null block |
| Text attention | prefill | `NF.flash_attention` for a one-step prefill, `NF.segmented_attention` with segmented prefill |
| Text O projection | prefill | `NF.o_proj`, then reduce-scatter |
| Text attention | decode | `NF.gen_attention_decode_mask` for the KV-head-folded layout of 2 KV heads per rank, and the `NF.attention_decode` kernel (RMSNorm, QKV, fused RoPE on the padded layout, cache write, attention, O projection), then all-reduce |
| Text MLP | prefill | torch RMSNorm, all-gather, `NF.mlp`, reduce-scatter |
| Text MLP | decode | `NF.mlp` with fused RMSNorm and fused residual add, then all-reduce |
| Image merge | prefill | `VocabDimShardedEmbedding`, then `merge_multimodal_embeddings` from the on-device encoder cache |
| LM head and sampling | both | `neuron_nn.ColumnParallelLinear` and the on-device sampler |
| CLIP patch embedding | encoder | the stride-14 convolution as a GEMM on `NF.qkv_proj`, with the 588 patch features zero-padded to 640 |
| CLIP attention | encoder | `NF.qkv_proj` with fused LayerNorm, bidirectional `NF.flash_attention` over the 577 tokens padded to 640, `NF.o_proj` |
| CLIP MLP | encoder | `NF.qkv_proj` with fused LayerNorm, torch `quick_gelu`, `NF.qkv_proj` |
| Projector | encoder | `NF.qkv_proj`, torch exact GELU, `NF.qkv_proj` |
| HD gather | encoder | one `index_select` with indices that the CPU builds per bucket, then an `index_put_` into the encoder cache |

## Serving behaviour

- The front end runs vLLM's own Phi-3-Vision processor, which replaces each
  `<|image_N|>` placeholder of the chat prompt with the image tokens. The
  processor and the config come from the checkpoint's remote code, so serving
  needs `--trust-remote-code`.
- The runner gives the model its encoder cache with the default layout for a
  model outside the plugin registry: a block holds
  `encoder_attention_block_size` (default 2048) image tokens, and an image
  fills whole blocks from the start of its first block.
- A prompt must prefill in one step unless segmented prefill is on. The
  factory rejects `max_num_batched_tokens < max_model_len` when segmented
  prefill is off, because a later chunk would not attend to the earlier
  chunks.

## Feature status

| Feature | Status |
|---|---|
| Text prompts, BF16, TP 16, LNC 1 | Covered by `test/integration/test_model.py` (two text prompts of 7 and 12 tokens at batch 1 and 4, 16 generated tokens each); passed on vLLM Neuron 0.32.0.1.3.0 (README validation report) |
| One image per prompt (13 crops, 1921 image tokens) | Covered by `test/integration/test_model.py` (the 1939-token image prompt at batch 1 and 4, through `LLM.generate`); passed on vLLM Neuron 0.32.0.1.3.0 (README validation report) |
| Image encoder, HD transform, projector against the checkpoint's `image_embedding_phi3_v.py` | Covered on CPU by `test/unit/test_tiny_model_cpu.py` (a tiny checkpoint with 3 CLIP layers, of which the model runs 2; TP 2) |
| Image prefill, decode with 2 KV heads per rank, padding slots | Covered on CPU by `test/unit/test_tiny_model_cpu.py` (tiny text decoder, TP 2) |
| vLLM's placeholder expansion against the HF processor | Covered on CPU by `test/unit/test_config.py` |
| LongRoPE short and long tables against `transformers` | Covered on CPU by `test/unit/test_config.py`. On the device, every tested position is below 4096 and uses the short factors; the long factors are untested on the device |
| `vllm serve`, text prompts on `/v1/completions` | Run by the serve smoke of the README validation report on vLLM Neuron 0.32.0.1.3.0: three short prompts at `max_tokens` 32, and one 1922-token prompt with 512 generated tokens. The short smoke checks that each text is not empty, and the long-prompt smoke checks the lengths; neither compares the text with a reference |
| Images through `vllm serve` | Untested. The serve smoke sends text prompts only |
| Contexts above the 1955 tokens of the image case | No accuracy check. The long-prompt serve smoke ran one 2434-token context (1922 prompt tokens and 512 generated tokens) and checks only the lengths. Contexts above 2434 tokens are untested |
| `max_model_len` above 4096 | Untested |
| More than one image per prompt | Untested |
| Segmented (chunked) prefill | Implemented (`NF.segmented_attention`); untested |
| Prefix caching | Untested |
| Other TP degrees, LNC 2, Trn3 | Untested |
| Quantization, FP8 KV cache | Not supported. The factory rejects quantization other than BF16 |
| `image_embeds` input | Not supported. `embed_multimodal` raises |
| Disaggregated encoder (`mm_encoder_only`, `mm_language_model_only`) | Not supported. The factory rejects them |
| Sliding window | The checkpoint's window (131072) covers `max_position_embeddings`, so it never applies. The config rejects a smaller window |
