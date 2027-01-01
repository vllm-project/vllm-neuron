# LLaVA-1.5 on Neuron: implementation card

BF16 implementation of `LlavaForConditionalGeneration` for vLLM Neuron
0.32.0.1.3.0 on the native backend (`VLLM_NEURON_BACKEND=neuron_native`). The
checkpoint that the tests pin is `llava-hf/llava-1.5-7b-hf` at revision
`b234b804b114d9e37bb655e11cbbb5f5e971b7a9`. The model accepts text prompts and
prompts with one image.

## Architecture

| Part | Parameter | Value (llava-1.5-7b-hf) |
|------|-----------|-------------------------|
| Text | Layers | 32 Llama decoder layers |
| Text | Hidden size / intermediate size | 4096 / 11008 |
| Text | Attention | 32 query heads, 32 KV heads (MHA), head_dim 128, RoPE theta 10000 |
| Text | MLP | SiLU gated (gate, up, down), no bias |
| Text | Normalization | RMSNorm, eps 1e-5 |
| Text | Vocabulary | 32064, `lm_head` not tied |
| Vision | Tower | CLIP ViT-L/14 at 336 px, 23 of 24 layers used |
| Vision | Hidden size / intermediate size | 1024 / 4096, 16 heads |
| Vision | MLP | fc1, quick_gelu, fc2, with bias |
| Vision | Normalization | LayerNorm with bias |
| Projector | Layers | linear (1024 to 4096), GELU, linear (4096 to 4096) |
| Image | Tokens for each image | 576 (one `<image>` placeholder, id 32000) |

LLaVA reads the features of vision layer -2 and removes the class token. The
model does not build vision layer 23 or `post_layernorm`, because the output
does not use them.

## Files

| File | Content |
|------|---------|
| `config.py` | `LlavaConfig` with the text and vision sub-configs, and the checks of the checkpoint config |
| `factory.py` | The registered class: the vLLM multimodal interface, the LLaVA processor of vLLM, and the checks of the Neuron and engine settings |
| `model.py` | The Llama text decoder, the composed model, `embed_multimodal` and the weight loading |
| `vision_encoder.py` | The CLIP tower, the projector and the encoder-cache write |
| `weight_loaders.py` | The fused CLIP QKV loaders and the patch-embedding loader |
| `activation.py` | The CLIP MLP with `_get_activation_fn` adapted from `vllm_neuron/functional/mlp.py` |
| `plugin.py` | The `vllm.general_plugins` entry point |

## Implementation

- **Text decoder.** Prefill uses sequence parallelism over the TP ranks:
  `NF.qkv_proj` with the input RMSNorm and RoPE fused, a paged KV-cache write
  through `paged_slot_indices` (a padding slot of -1 goes to the null block),
  `NF.flash_attention`, `NF.o_proj` and `NF.mlp`. Decode uses the
  `NF.attention_decode` block kernel with the input RMSNorm fused and the KV
  write in the kernel, then `NF.mlp` with the residual add fused. The model
  gives the kernel the 4D cache, the shared `[B, num_blocks]` block table and
  the shared `[B, S]` write slots of vLLM; `NF.attention_decode` builds the
  per-head forms itself when a rank holds more than one KV head (2 at TP 16).
- **Prefill in one step.** The prefill attention reads only the tokens of the
  step. The factory therefore refuses chunked prefill
  (`--max-num-batched-tokens` below `--max-model-len`), segmented prefill
  (`kv_segment_size_buckets`) and prefix caching.
- **Vision tower.** The tower adds the class token to the 576 patches. This
  gives 577 rows, which the tower pads to 640. Bounds limit the bidirectional
  `NF.flash_attention` to the 577 real rows. The MLP runs `NF.mlp` with the
  LayerNorm fused, `skip_gate=True` and `ActFnType.Swish`, which the NKI kernel
  computes as `x * sigmoid(1.702 * x)` (quick_gelu). Where the kernel cannot run
  the shape (and on CPU), `activation.vision_mlp` runs the same computation in
  torch, because the torch path of `NF.mlp` maps `Swish` to SiLU. This is the
  one function adapted from the plugin.
- **Patch embedding.** The Conv2d patch embedding is one matmul on patchified
  pixels.
- **Encoder cache.** One encoder attention block and one cache block hold the
  576 tokens of one image (`encoder_attention_block_size` 576). The encoder
  writes the projector output into the on-device encoder cache, and the prefill
  graph merges it over the image placeholders through `encoder_slot_mapping`
  (`NF.merge_multimodal_embeddings`). When the images of one step need more
  tokens than the largest encoder bucket, `embed_multimodal` runs the encoder
  once for each group of images that fits.
- **Encoder parallelism.** The vision tower uses its own TP and DP groups. By
  default the encoder runs at encoder TP 1 and encoder DP equal to the world
  size, and each DP rank processes different images.
- **Weights.** The loader finds the key prefixes of each part (text, LM head,
  vision tower, projector) from the tensor names, so it reads the layout of
  the pinned checkpoint, the layout of transformers 4.52 to 4.57 exports, and
  the layout that `save_pretrained` of transformers 5 writes. The checkpoint
  is FP16; the model loads it as BF16.
- **Compiler arguments.** The decode graph and the vision encoder graph compile
  at `-O3`, prefill at the base level (`compiler_args_for`).

## Feature status

| Feature | Status | Notes |
|---------|--------|-------|
| Text prompts | Device results pending | The integration test: TP 16, LNC 1, batch 1 and 4, two short prompts, 2048-token model length |
| Image prompts | CPU only | The unit tests compare the vision tower, the projector, the merge and a vLLM request with one image against HF on a tiny random checkpoint. No image runs on Neuron in the tests |
| TP | TP 16 on device (pending) | TP 1 and TP 2 run in the CPU unit tests. The model refuses a TP size that does not divide the 32 query heads, the 32 KV heads (or a multiple of them) or the 32064-entry vocabulary |
| Sequence parallelism | Yes | Text prefill only |
| Encoder DP | DP 16 on device (pending) | Encoder TP 1 / DP 2 and TP 2 / DP 1 run in the CPU unit tests |
| Images per prompt | One | `--limit-mm-per-prompt '{"image": 1}'`; more than one is untested |
| Context length | 2048 | The integration test prompts are short; longer contexts are untested |
| Chunked or segmented prefill | No | Refused by the factory |
| Prefix caching | No | Refused by the factory |
| Quantization | No | BF16 only; other values and quantized checkpoints are refused |
| FP8 KV cache, LoRA, speculative decoding, decode context parallelism | No | Refused by the factory |
| Disaggregated encoder (separate encoder and language-model pools) | No | Refused by the factory |
| Image resolution | Fixed | 336 x 336 after the HF image processor |
