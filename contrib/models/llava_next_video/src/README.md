# LLaVA-NeXT-Video on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
LLaVA-NeXT-Video: a CLIP ViT-L/14-336 vision tower, a 2 x 2 average pool, a
two-layer projector and a Llama (vicuna-7b) text decoder with linear RoPE
scaling, in BF16. It is registered for the architecture
`LlavaNextVideoForConditionalGeneration`. The target checkpoint is
`llava-hf/LLaVA-NeXT-Video-7B-hf` at revision
`f417d9edeb69a9eaa88283780332d00ce3c66593`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `LlavaNextVideoForConditionalGeneration`, the registered class: vLLM's multimodal interface and vLLM's LLaVA-NeXT-Video processor, the config and engine checks, then the build of the model |
| `config.py` | `LlavaNextVideoConfig` with the text (`text_config`) and vision (`vision_config` plus the top-level video fields) sub-configs |
| `text_model.py` | The Llama text decoder: RMSNorm, the default and linear RoPE, the attention, the MLP, the decoder layer and the backbone with the video merge |
| `vision_encoder.py` | The CLIP tower, the spatial pool and the projector, which write the video tokens into the on-device encoder cache |
| `model.py` | The `lm_head`, the on-device sampler, `embed_multimodal`, the encoder warmup inputs, the KV cache wiring and the weight loading |

`text_model.py` is adapted from the Llama model of vLLM Neuron 0.32.0.1.3.0
(`vllm_neuron/model/llama3/model.py`). A contrib model cannot import another
model's package, so the folder holds its own copy. The copy keeps only the
BF16 tensor-parallel path that this model uses; the differences are listed
below. The shared building blocks (`NF.*` kernels, `vllm_neuron.nn`, the KV
cache helpers, the weight loaders, the merge of the encoder cache into the
prompt) come from the plugin.

## Architecture

| Field | Value (LLaVA-NeXT-Video-7B-hf) |
|-------|-------|
| Text decoder | Llama: 32 layers, hidden size 4096, SwiGLU MLP with intermediate size 11008, RMSNorm (eps 1e-5), no bias |
| Text attention | 32 Q heads and 32 KV heads (multi-head), head_dim 128, full causal attention |
| Text RoPE | theta 10000, linear scaling with factor 2.5 (positions divided by 2.5), `max_position_embeddings` 4096 |
| Vocabulary | 32064, `lm_head` not tied to the embedding; the tokenizer has 32002 ids (`<video>` is 32000, `<image>` is 32001) |
| Vision tower | CLIP ViT-L/14-336: 24 pre-norm layers, hidden size 1024, 16 heads, head_dim 64, separate Q, K and V with bias, quick-GELU MLP with intermediate size 4096, LayerNorm (eps 1e-5) |
| Video features | 336 x 336 frames, 576 patches of 14 x 14 per frame; feature layer -2 (layers 0 to 22 run), the CLS token dropped, a 2 x 2 average pool to 144 tokens per frame |
| Projector | Linear 1024 to 4096, GELU (erf), Linear 4096 to 4096 |
| Video tokens | vLLM's processor expands the one `<video>` token of the prompt to 144 tokens per frame |

## Differences from the Llama model of the plugin

- **Linear RoPE scaling.** `LlavaNextVideoRotaryEmbedding` divides the
  inverse frequencies by `factor` when `rope_type` is `linear`. The Llama
  model of the plugin implements the default and the `llama3` types.
- **The BF16 TP path only.** The copy has no quantized classes, LoRA,
  attention DP, MLP DP, embedding DP, DCP, FP8 KV cache, segmented prefill or
  Eagle3 hooks. The factory and the model reject the configurations that
  would need them.
- **Padding slots.** The prefill KV cache write maps the slots through
  `paged_slot_indices` (`vllm_neuron.model.kv_cache`), so a padding slot (-1)
  writes the null block.
- **Video merge.** In prefill, `merge_multimodal_embeddings` puts the cached
  video tokens into the rows of the `<video>` tokens.
- **Checkpoint keys.** The pinned checkpoint uses the key layout
  `language_model.model.*`, `language_model.lm_head.weight`,
  `vision_tower.vision_model.*` and `multi_modal_projector.*`. Its
  `image_newline` tensor belongs to the image path of LLaVA-NeXT and is not
  loaded.

## Video path

1. vLLM's LLaVA-NeXT-Video processor (the processor of vLLM's own class for
   this architecture, which the factory keeps) runs the checkpoint's video
   processor (resize to 336 on the short side, 336 x 336 center crop, CLIP
   normalization) and expands the `<video>` token to 144 tokens per frame.
2. The model runner calls `embed_multimodal` with `pixel_values_videos`. The
   model checks every video before the first cache block is allocated,
   allocates the encoder cache blocks of each video (the 144 rows of each
   frame, in frame order, fill the blocks densely), cuts each frame into its
   576 patch rows on the CPU, and runs the frames in encoder calls of the
   largest bucket (4 frames for the 2304-patch bucket). A padding frame of a
   call writes to the scratch block.
3. The vision encoder graph runs one frame per attention block (577 rows with
   CLS, padded to 640 rows for the attention kernel, with per-row bounds that
   mask the pad rows), the 23 CLIP layers, the pool and the projector, and
   writes the rows into the encoder cache.
4. The prefill graph reads the cached rows through the encoder slot mapping
   of the model runner and puts them into the rows of the video tokens.

The plugin finds the encoder hooks of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsEncoderCacheLayout`) through its own model
registry, which does not hold contrib models. For this model it therefore uses
its defaults: one encoder cache block holds `encoder_attention_block_size`
rows (576, four frames of 144 rows), and there is no per-step encoder budget.
`embed_multimodal` reads the block size from the cache and fills the blocks
densely, so it works with any block size, and it runs a video with more frames
than the largest bucket in more than one encoder call. The factory declares
none of these hooks.

## Kernel paths

| Component | Phase | Path |
|---|---|---|
| Text QKV | prefill | `NF.qkv_proj` with the fused RoPE |
| Text attention | prefill | `NF.flash_attention` over the tokens of the step (one-step prefill) |
| Text KV write | prefill | `index_put_` at the slots of `paged_slot_indices` |
| Text output | prefill | `NF.o_proj`, then a reduce-scatter |
| Text attention | decode | `NF.attention_decode` (QKV, RoPE, attention, output projection and KV cache update) with the shared block table and slots, then an all-reduce |
| Text MLP | both | `NF.mlp` (SwiGLU) |
| Vision QKV | encoder | `NF.qkv_proj` with the bias |
| Vision attention | encoder | `NF.flash_attention` with per-row bounds |
| Vision output | encoder | `NF.o_proj`, then an all-reduce and the bias |
| Vision MLP | encoder | `NF.mlp` with `skip_gate=True` and `ActFnType.Swish` (see below), then an all-reduce and the fc2 bias |
| Projector | encoder | torch matmuls with the erf GELU, replicated |

The nkilib MLP kernel computes `ActFnType.Swish` as `x * sigmoid(1.702 * x)`,
which is the CLIP quick GELU. The torch fallback of `NF.mlp` in vLLM Neuron
0.32.0.1.3.0 maps `Swish` to SiLU instead. So the vision MLP calls `NF.mlp`
only where the kernel runs (`can_run_kernel`), and runs its own torch path
with quick GELU otherwise (CPU mode, NKI kernels turned off). The CLIP shapes
(hidden size 1024, at most 4096 intermediate rows per rank) pass the tiling
checks of the kernel, so the choice is the same as the one `NF.mlp` makes.

## Parallelism

| Feature | Status | Notes |
|---|---|---|
| TP (text decoder) | Yes | TP 16 is the degree of the tests: 2 Q heads and 2 KV heads per rank. Other degrees that divide the 32 heads, 11008 and 32064 build; only the CPU unit tests run TP 2. |
| SP (prefill) | Yes | The prefill length must be larger than the TP degree and divide by it. |
| TP (vision tower) | Yes | The encoder TP degree must be the text TP degree: 16 heads at TP 16 give 1 head per rank. |
| Encoder DP | No | Rejected. |
| Attention DP, MLP DP, embedding DP, LM-head DP, DCP | No | Rejected. |
| Disaggregated encoder (EPD) roles | No | Rejected. |

## Feature status

| Feature | Status | Covered by |
|---|---|---|
| Text prompts | Device results pending | `test/integration/test_model.py` (two short prompts); `test/unit/test_tiny_model_cpu.py` and `test/unit/test_engine_cpu.py` on CPU |
| Video prompts (one video per prompt, 4 frames) | Device results pending | `test/integration/test_model.py` (one 4-frame video, 576 video tokens); `test/unit/test_tiny_model_cpu.py` and `test/unit/test_engine_cpu.py` on CPU |
| Videos with more frames than the largest bucket | CPU only | `test/unit/test_tiny_model_cpu.py` (a 3-frame video in two encoder calls of a 2-frame bucket) |
| Image input | No | vLLM's processor of this model takes videos only; `embed_multimodal` rejects image pixels |
| Context above the longest test prompt | Untested | The longest integration test prompt has 595 tokens |
| Chunked or segmented prefill | No | Rejected |
| FP8 KV cache, quantization | No | Rejected |
| Speculative decoding | No | Rejected |
| Prefix caching, LoRA, non-greedy on-device sampling | Untested | |
