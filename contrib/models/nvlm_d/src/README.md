# NVLM-D on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
NVLM-D: an InternViT-6B vision tower, a pixel shuffle with the `mlp1`
projector, and a Qwen2 text decoder, in BF16. It is registered for the
architecture `NVLM_D`. The target checkpoint is `nvidia/NVLM-D-72B` at
revision `11e9e0f8d265d65ddaa8f9445b6f55fdec9d686f`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `NVLMDForConditionalGeneration`, the registered class: vLLM's multimodal interface and the NVLM-D processor of this architecture, the config and engine checks, then the build of the model |
| `config.py` | `NVLMDConfig` with the text (`llm_config`) and vision (`vision_config` plus the top-level image fields) sub-configs |
| `model.py` | `NVLMDModel`: the text forward, `embed_multimodal` (the encoder runs and the encoder-cache writes), the encoder warmup inputs, the KV cache wiring and the weight loading |
| `text_model.py` | The Qwen2 text decoder with the LM head and the sampler |
| `vision_encoder.py` | InternViT-6B, the pixel shuffle and `mlp1`, which write the image rows into the on-device encoder cache |
| `packing.py` | The CPU layout of an encoder run: the runs of several images, the bucket, the per-row attention bounds and the cache rows |
| `weight_loaders.py` | The fused Q, K and V bias loader of the text decoder and the QKV loader of the vision attention |
| `layer_norm.py` | The LayerNorm of the `mlp1` torch path, with FP32 statistics |

Three files hold code adapted from vLLM Neuron 0.32.0.1.3.0, because a
contrib model does not import another model's package:

- `text_model.py` is the BF16 path of `vllm_neuron/model/llama3/model.py`
  (Llama has the Qwen2 decoder layout), trimmed to TP with sequence
  parallelism and extended with what Qwen2 and NVLM-D need: the Q, K and V
  bias, the image merge in the prefill and the `language_model.` checkpoint
  prefix. Its module docstring lists every change.
- `weight_loaders.py` holds `fused_qkv_bias_loader` of
  `vllm_neuron/model/gpt_oss/weight_loaders_bf16.py` (the TP case only) and
  `vis_qkv_weight_loader` of `vllm_neuron/model/qwen3_vl/weight_loaders.py`.
- `layer_norm.py` is `_torch_layer_norm` of `vllm_neuron/functional/mlp.py`
  with FP32 statistics, as `torch.nn.functional.layer_norm` computes them. The
  projector uses it only when the NKI MLP kernel cannot run (CPU mode).

The KV and RoPE helpers that the release ships are imported:
`paged_slot_indices` from `vllm_neuron.model.kv_cache` and
`hoist_rope_parameters` from `vllm_neuron.model.config_utils`.

## Architecture

| Field | Value (NVLM-D-72B) |
|-------|-------|
| Text decoder | Qwen2 (`llm_config.architectures` `Qwen2ForCausalLM`): 80 layers, hidden size 8192, SwiGLU MLP with intermediate size 29568, RMSNorm (eps 1e-6) |
| Text attention | GQA, 64 Q heads, 8 KV heads, head_dim 128, bias on Q, K and V, no bias on the output projection, full causal attention (no sliding window) |
| Text RoPE | `rope_theta` 1.0e6, `max_position_embeddings` 32768, dynamic NTK scaling (factor 3), which equals the default RoPE up to 32768 positions; this implementation computes the default RoPE and refuses a longer model length |
| Vocabulary | 152064, `lm_head` not tied to the embedding |
| Vision tower | InternViT-6B: 45 pre-norm layers, hidden size 3200, 25 heads of 128 padded with 7 zero heads to 32 (the checkpoint stores the padded QKV, QK norm and output projection), fused QKV without bias, QK RMSNorm whose variance covers the 3200 real dims, exact-GELU MLP with intermediate size 12800 and biases, layer scale, RMSNorm (eps 1e-6), no final norm |
| Vision input | 448 x 448 tiles, 14 x 14 patches (1024 patches and a CLS row per tile), learned position embedding; up to 6 tiles and a thumbnail tile per image (`max_dynamic_patch` 6, `use_thumbnail`) |
| Projector | Pixel shuffle v2 with ratio 0.5 (256 rows of 12800 dims per tile), then `mlp1`: LayerNorm (eps 1e-5), Linear 12800 to 29568, GELU, Linear 29568 to 8192, no Linear bias |
| Image tokens | `<Image>`, then for each tile its tag (`<tile_1>` ... `<tile_6>`, `<tile_global_thumbnail>` for the thumbnail) and 256 `<|vision_pad|>`, then `</Image>`; vLLM's processor puts them in place of `<image>\n` |
| Dtype | BF16 (the checkpoint stores some attention tensors in FP32; the loaders cast them to BF16) |

## Image path

1. vLLM's NVLM-D processor (the processor of vLLM's own class for this
   architecture, which the factory keeps) cuts an image into 448 x 448 tiles
   and expands the `<image>\n` placeholder of the prompt. Only the
   `<|vision_pad|>` positions are image rows (`is_embed`); the tags are text.
2. The model runner calls `embed_multimodal` with the tile pixels. The model
   splits the images of one call into encoder runs that fit the largest
   encoder bucket, allocates the encoder cache blocks of each image, and pads
   a run to its bucket with zero tiles that write to the scratch block.
3. The vision graph runs one tile in each 1152-row attention block: it pads
   the 1025 rows of a tile to 1152 (a multiple of 128), masks the pad rows
   with per-row attention bounds, splits the blocks over the encoder DP
   ranks, drops the CLS and pad rows after the last layer, runs the pixel
   shuffle and `mlp1`, gathers the blocks of the DP ranks and writes the 256
   rows of each tile into the encoder cache.
4. The prefill graph reads the cached rows through the encoder slot mapping
   of the model runner and puts them in the `<|vision_pad|>` rows of the
   prompt embeddings (`merge_multimodal_embeddings`).

The plugin finds the encoder hooks of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsEncoderCacheLayout`) through its own model
registry, which does not hold contrib models. For this model it therefore
uses its defaults: a merge factor of 1, so one encoder cache block holds
`encoder_attention_block_size` rows (1152), and no per-step encoder budget.
`embed_multimodal` handles both: an image fills its cache blocks densely and
leaves the tail of its last block unused (the runner reads only the real rows
of each block), and several images in one call run as several encoder runs.
The factory declares none of these hooks.

## Kernel paths

| Component | Phase | Path |
|---|---|---|
| Text QKV | prefill | `NF.qkv_proj` with the fused RoPE and the Q, K and V bias |
| Text attention | prefill | `NF.flash_attention` over the tokens of the step when segmented prefill is off (the tested setup), `NF.segmented_attention` over the paged KV cache when it is on |
| Text KV write | prefill | `index_put_` at the slots of `paged_slot_indices` (`vllm_neuron.model.kv_cache`), so a padding slot (-1) writes the null block |
| Text output | prefill | `NF.o_proj`, then a reduce-scatter |
| Text attention | decode | `NF.gen_attention_decode_mask` once per step, then `NF.attention_decode` (QKV with bias, RoPE, attention, output projection, KV cache update), then an all-reduce |
| Text MLP | both | `NF.mlp` |
| Image merge | prefill | `merge_multimodal_embeddings` |
| Vision QKV | encoder | `NF.qkv_proj`, then the QK RMSNorm in torch with a cross-rank sum of squares over the real dims |
| Vision attention | encoder | `NF.flash_attention` (bidirectional) with per-row bounds, one tile per block |
| Vision output | encoder | `NF.o_proj`, then an all-reduce and the bias |
| Vision MLP | encoder | `NF.mlp` with the fused RMSNorm, `skip_gate=True`, exact GELU and the fc1 bias, then an all-reduce and the fc2 bias |
| `mlp1` | encoder | `NF.mlp` with the fused LayerNorm and `skip_gate=True`, in chunks of the intermediate dim with an FP32 sum, then an FP32 all-reduce; `fc2` is zero-padded to 12800 output columns because the kernel needs the input size at the output |

The embeddings, the norms of the text decoder, the patch embedding (a matmul
on the flat patches), the pixel shuffle and the sampling stay in torch. The
decode graph and the encoder graph compile at `-O3` (`compiler_args_for`);
the prefill graph keeps the base level.

## Parallelism

| Feature | Status | Notes |
|---|---|---|
| Text TP | TP 64 on device; TP 4 in the CPU tests | TP 64 gives each rank 1 Q head and 1 KV head, and each KV head is on 8 ranks. The TP degree must divide the 64 Q heads, the 29568 intermediate rows and the 152064 vocabulary rows, and the TP degree and the 8 KV heads must divide one another. |
| Sequence parallelism (text prefill) | Yes | All-gather before attention and the MLP, reduce-scatter after. The prefill bucket must be larger than and divisible by the TP degree. |
| Vision encoder TP | Encoder TP 8 on device; encoder TP 2 in the CPU tests | The 32 padded heads give 4 heads per rank at encoder TP 8. The encoder TP degree must divide 32, 12800 and 29568. |
| Vision encoder DP | Encoder DP 8 on device; encoder DP 2 in the CPU tests | The blocks of an encoder run are split over the encoder DP ranks and gathered before the cache write. Trn2 refuses some rank strides of the DP group (at LNC 1, a stride of 4), so encoder TP 8 is the setting with TP 64 at LNC 1. |
| Quantization | No | The factory refuses a quantization other than BF16 and a quantized checkpoint. |

## Limits

- The checkpoint geometry: 448 x 448 tiles of 14 x 14 patches,
  `downsample_ratio` 0.5, `select_layer` -1, `ps_version` v2, the default or
  dynamic RoPE within 32768 positions, no sliding window, SiLU in the text
  MLP, GELU and RMSNorm in the vision tower, the QK norm, no vision QKV bias,
  an untied LM head. The factory refuses other values.
- `encoder_neuron_config` is required, with an `encoder_attention_block_size`
  of at least 1152 that is a multiple of 128, and `num_encoder_input_buckets`.
  The factory refuses an engine whose `mm_processor_kwargs` let an image have
  more tiles than the largest bucket holds.
- One engine runs the vision tower and the text decoder. The disaggregated
  encoder roles (`mm_encoder_only`, `mm_language_model_only`) are refused.
- Precomputed image embeddings (`image_embeds`) raise an error.
- An image takes whole encoder-cache blocks of 1152 rows, while the scheduler
  budgets the cache in image tokens, so many distinct small images cached at
  once can fill the blocks first.
- The KV cache is BF16. A chunked prefill needs segmented prefill: the factory
  refuses `max_num_batched_tokens` below `max_model_len` when segmented
  prefill is off.

## Feature status

| Feature | Status | Covered by |
|---|---|---|
| Text prompts, and an image prompt with one 3-tile image (2 tiles and the thumbnail) | On device (vLLM Neuron 0.32.0.1.3.0) | `test/integration/test_model.py` (TP 64, LNC 1; batch 1 and 4) |
| Images of 1 or 2 tiles | CPU only | `test/unit/test_tiny_model_cpu.py` |
| Images of 4 to 7 tiles | Untested | - |
| Image merge with tile tags between the image rows, prefill with padding slots, decode | On device (the image prompt) and on CPU | `test/integration/test_model.py`; `test/unit/test_tiny_model_cpu.py` (tiny checkpoint, TP 4) |
| Encoder DP scatter and gather, cross-rank QK norm, zero heads | On device (encoder TP 8, encoder DP 8) and on CPU | `test/integration/test_model.py`; `test/unit/test_tiny_model_cpu.py` (encoder TP 2, encoder DP 2) |
| Several images in one encoder call | CPU only | `test/unit/test_tiny_model_cpu.py` |
| More than one image in one prompt | Untested | - |
| Context up to 2048 tokens | Logits checked up to 807 positions (a 791-token prompt and 16 generated tokens); one 1,447-token text prompt with 512 generated tokens (1,959 positions) served without a logit check | `test/integration/test_model.py`; the long-prompt serve smoke in the README validation report |
| Context above 2048 tokens | Untested | - |
| Segmented (chunked) prefill | Untested | - |
| Prefix caching, LoRA, speculative decoding, pipeline parallelism | Untested or not implemented | - |
| Non-greedy on-device sampling | Untested | - |
