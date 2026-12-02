# OpenVLA on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
OpenVLA: the fused DINOv2 + SigLIP vision backbone, the MLP projector and a
Llama-2 language model, in BF16. It is registered for the architecture
`OpenVLAForActionPrediction`. The target checkpoint is `openvla/openvla-7b` at
revision `47a0ec7fc4ec123775a391911046cf33cf9ed83f`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `OpenVLAForActionPrediction`, the registered class: vLLM's multimodal interface and vLLM's OpenVLA processor, the config and engine checks, then the build of the model |
| `config.py` | `OpenVLATextConfig`, `OpenVLAVisionConfig` (with one `OpenVLAVisionTowerConfig` for each tower) and `OpenVLAConfig` |
| `model.py` | The top-level model: the `lm_head` and the sampler, the encoder-cache write of `embed_multimodal`, the encoder hooks of the model runner, the KV cache wiring and the weight loading |
| `text_model.py` | The Llama-2 language model, with the image merge into the prompt embeddings at prefill |
| `vision_encoder.py` | The two ViT towers and the projector, which write the image tokens into the on-device encoder cache |
| `weight_loaders.py` | The head-sharding loaders of the fused vision QKV projection, and the patch-embedding and transpose loaders |

## Architecture

| Part | Value (openvla-7b) |
|------|-------|
| Vision tower 1 (`featurizer`) | DINOv2 ViT-L/14 with 1 class token and 4 register tokens: hidden size 1024, 16 heads (head_dim 64), MLP 4096 with exact GELU, LayerNorm (eps 1e-6), LayerScale. The model uses blocks 0 to 22 of 24. |
| Vision tower 2 (`fused_featurizer`) | SigLIP So400m/14 without prefix tokens: hidden size 1152, 16 heads (head_dim 72), MLP 4304 with exact GELU, LayerNorm (eps 1e-6). The model uses blocks 0 to 25 of 27. |
| Vision input | 224 x 224 images, 14 x 14 patches, 256 patches, learned position embeddings on the patches |
| Projector | The concatenated features (2176) through Linear 2176 to 8704, GELU, Linear 8704 to 4096, GELU, Linear 4096 to 4096 |
| Image tokens | 256 for each image, the id 32000, right after BOS |
| Text model | Llama-2-7B: 32 layers, hidden size 4096, 32 Q heads and 32 KV heads (head_dim 128), SwiGLU MLP 11008, RMSNorm (eps 1e-6), default RoPE (theta 10000), `max_position_embeddings` 2048, no biases |
| Vocabulary | 32064, `lm_head` not tied to the embedding |
| Dtype | BF16 |

Prismatic reads each tower with `get_intermediate_layers(n={depth - 2})`: the
output of the second-to-last block, without the final norm and without the
prefix tokens. So the model builds only the blocks it reads; the last block
and the final norm of each tower and the SigLIP attention-pool head stay in
the checkpoint unread, and the load check of `load_weights` accepts exactly
those keys.

## Image path

1. vLLM's OpenVLA processor (the processor of vLLM's own class for this
   architecture, which the factory keeps) resizes the image to 224 x 224 and
   gives 6 channels: the DINOv2-normalized RGB, then the SigLIP-normalized
   RGB. It inserts 256 image tokens right after BOS.
2. The model runner calls `embed_multimodal` with the pixels. The model
   flattens them into 14 x 14 patches for each tower, splits the images of one
   call into encoder runs that fit the largest encoder bucket, allocates the
   encoder cache rows of each image, and pads a run to its bucket with zero
   images that write to the scratch block.
3. The vision graph runs one image in each 256-token attention block. The
   DINOv2 tower puts its 5 prefix tokens first and pads the 261 rows to 384 (a
   multiple of 128), with per-row attention bounds that mask the pad keys; the
   SigLIP tower runs the 256 rows as they are. After the last block used, the
   towers drop the prefix and pad rows, the projector maps the concatenated
   features to the text hidden size, and the graph writes the 256 tokens of
   each image into the encoder cache.
4. The prefill graph reads the cached tokens through the encoder slot mapping
   of the model runner and puts them in the image-token rows of the prompt
   embeddings (`merge_multimodal_embeddings`). A text-only prompt gets a slot
   mapping with only text positions, which the merge leaves alone.

The plugin finds the encoder hooks of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsEncoderCacheLayout`) through its own model
registry, which does not hold contrib models. For this model it uses its
defaults, which fit OpenVLA: a merge factor of 1, so one encoder cache block
holds `encoder_attention_block_size` rows (256, one image), and no per-step
encoder budget, which `embed_multimodal` handles by running several encoder
runs when one call has more images than a bucket holds. The factory declares
none of these hooks.

## Numerics

Weights and activations are BF16. The matmuls run in BF16, and the TP partial
sums are all-reduced in BF16, as in the plugin's Qwen3-VL vision encoder and
Llama model. In the vision backbone, a linear layer whose output needs no
all-reduce adds its bias in the matmul (`torch.addmm`), as `nn.Linear` does.
LayerNorm, GELU and RMSNorm take a BF16 input and give a BF16 output; their
internal arithmetic is FP32, as in the PyTorch kernels of these BF16 ops and
in the plugin's Llama RMSNorm.

## Kernel paths

| Component | Phase | Path |
|---|---|---|
| Text QKV | prefill | `NF.qkv_proj` with the fused RoPE |
| Text KV write | prefill | `index_put_` at the slots of `paged_slot_indices` (`vllm_neuron.model.kv_cache`), so a padding slot (-1) writes the null block |
| Text attention | prefill | `NF.flash_attention` over the tokens of the step |
| Text output | prefill | `NF.o_proj`, then a reduce-scatter |
| Text attention | decode | `NF.attention_decode` (QKV, RoPE, attention, output projection, KV cache update) with the mask of `NF.gen_attention_decode_mask`, then an all-reduce. At 2 KV heads per rank, `NF.attention_decode` converts the shared block table and write slots to the per-head mapping of the kernel. |
| Text MLP | both | `NF.mlp` |
| Image merge | prefill | `merge_multimodal_embeddings` |
| Vision QKV | encoder | `NF.qkv_proj` with the QKV bias |
| Vision attention | encoder | `NF.flash_attention` with per-row bounds |
| Vision output | encoder | `NF.o_proj`, then an all-reduce and the bias |
| Vision MLP, patch embedding, projector | encoder | torch matmuls (`torch.addmm` where no all-reduce follows) |

The embeddings, the norms, the LayerScale and the sampling stay in torch. The
decode graph and the encoder graph compile at `-O3` (`compiler_args_for`); the
prefill graph keeps the base level.

## Code from the plugin

- `text_model.py` is adapted from the BF16 path of the plugin's Llama model,
  `vllm_neuron/model/llama3/model.py` in vLLM Neuron 0.32.0.1.3.0. A contrib
  folder may not import another model's package, so the Llama decoder classes
  are copied, renamed and cut down to the paths that this model uses: the
  default RoPE, a BF16 KV cache, plain TP with sequence parallelism, the
  prefill of a whole prompt in one step, and the decode megakernel. The
  quantized variants, LoRA, decode context parallelism, the component data
  parallelism, segmented prefill and the Eagle3 hidden-state taps are removed,
  and `factory.py` refuses the settings that would need them. The prefill KV
  write uses `paged_slot_indices`.
- `vis_qkv_weight_loader` and `vis_qkv_bias_loader` in `weight_loaders.py` are
  adapted from `vllm_neuron/model/qwen3_vl/weight_loaders.py` in vLLM Neuron
  0.32.0.1.3.0: the timm towers store the fused QKV projection in the same
  `[Q_all | K_all | V_all]` layout.
- `compiler_args_for` follows the policy of the plugin's Qwen3-VL model.

The shared helpers come from the plugin: `paged_slot_indices`, `KVSpec` and
`LayerSpec` from `vllm_neuron.model.kv_cache`, the `NF.*` kernels, the
`vllm_neuron.nn` layers, the weight-loading helpers and the parallel groups.

## Parallelism

| Feature | Status | Notes |
|---|---|---|
| Text TP | TP 16 at LNC 1 on device (the integration test and the serve smoke on vLLM Neuron 0.32.0.1.3.0); TP 2 in the CPU tests | TP 16 gives each rank 2 Q heads and 2 KV heads. The TP degree must divide the 32 Q heads (and so the 32 KV heads), the 11008 MLP rows and the 32064 vocabulary rows. |
| Sequence parallelism (text prefill) | Yes | All-gather before attention and the MLP, reduce-scatter after. The prefill bucket must be larger than and divisible by the TP degree. |
| Vision TP | Encoder TP 16 on device (the image prompt of the integration test); encoder TP 2 in the CPU tests | The encoder TP degree must divide the 16 heads of each tower, the MLP widths 4096 and 4304 and the projector width 8704. Set `"tp_size"` in `encoder_neuron_config` to the TP degree. |
| Vision DP | No | The factory refuses an encoder DP degree above 1. |
| Component DP, DCP, EP | No | The factory refuses them. The model has no experts. |
| Quantization | No | The factory refuses a quantization other than BF16 and a quantized checkpoint. |

## Feature status

| Feature | Status | Covered by |
|---|---|---|
| Text prompts and an image prompt (one 224 x 224 image) | Tested on device (vLLM Neuron 0.32.0.1.3.0, `trn2.48xlarge`): both cases pass `result.passed` on the aggregate σ-ratio (0.9393) and the asserted per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` (3/3) | `test/integration/test_model.py` (TP 16, LNC 1; batch 1 and 4; README validation report) |
| Image encoder, image merge, decode, text-only prompt | On device (one image per prompt) and on CPU | `test/integration/test_model.py` (TP 16); `test/unit/test_tiny_model_cpu.py` (tiny checkpoint, TP 2) |
| Prefill with padding slots (-1) against the reference | CPU only | `test/unit/test_tiny_model_cpu.py` |
| Several images in one encoder call (2 encoder runs) | CPU only | `test/unit/test_tiny_model_cpu.py` |
| More than one image in one prompt | Not supported by vLLM's OpenVLA processor | - |
| Context up to 2048 tokens | Logit accuracy tested up to 299 positions (prompts of 7, 12 and 283 tokens, plus 16 generated tokens). The long-prompt serve smoke ran a 1,460-token text prompt with 512 generated tokens (1,972 positions) and checks only the lengths and the finish reason | `test/integration/test_model.py`; long-prompt serve smoke in the README validation report |
| Logit accuracy above 299 positions | Untested | - |
| Chunked or segmented prefill, prefix caching | Refused | `test/unit/test_config.py` |
| FP8 KV cache, quantization, speculative decoding | Refused | `test/unit/test_config.py` |
| LoRA, pipeline parallelism | Not implemented | - |
| Image requests through the OpenAI-compatible server | Untested | - |
| Non-greedy on-device sampling | Untested | - |
