# Skywork-R1V on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
Skywork-R1V: an InternViT-style vision encoder, a pixel shuffle with the
`mlp1` projector, and a Qwen2 text decoder, in BF16. It is registered for the
architecture `SkyworkR1VChatModel`. The target checkpoint is
`Skywork/Skywork-R1V-38B` at revision
`363f7c8e12c537b1ef468193597f9e58f998eab9`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point: the model and the `skywork_r1v` tokenizer mode |
| `tokenizer.py` | `load_tokenizer` and `SkyworkR1VTokenizer`, the tokenizer of the `skywork_r1v` tokenizer mode |
| `factory.py` | `SkyworkR1VChatModel`, the registered class: vLLM's multimodal interface and the InternVL-family processor of this architecture, the config and engine checks, then the build of the model |
| `config.py` | `SkyworkR1VConfig` with the text (`llm_config`) and vision (`vision_config` plus the top-level image fields) sub-configs |
| `model.py` | The text decoder, the `lm_head`, the image merge into the prompt, the KV cache wiring, the weight loading, and the encoder hooks of the model runner |
| `vision_encoder.py` | The vision encoder, the pixel shuffle and `mlp1`, which write the image tokens into the on-device encoder cache |
| `weight_loaders.py` | The fused Q, K and V bias loader of the text decoder, and the head-padding loaders of the vision encoder |

## Architecture

| Field | Value (Skywork-R1V-38B) |
|-------|-------|
| Text decoder | Qwen2: 64 layers, hidden size 5120, SwiGLU MLP with intermediate size 27648, RMSNorm (eps 1e-5) |
| Text attention | GQA, 40 Q heads, 8 KV heads, head_dim 128, bias on Q, K and V, no bias on the output projection, full causal attention (`use_sliding_window` is false) |
| Text RoPE | Default 1D RoPE, theta 1.0e6, `max_position_embeddings` 131072 |
| Vocabulary | 152064, `lm_head` not tied to the embedding |
| Vision encoder | 45 pre-norm layers, hidden size 3200, 25 heads, head_dim 128, fused QKV without bias, RMSNorm over all 3200 dims on Q and on K, exact-GELU MLP with intermediate size 12800 and biases, layer scale, RMSNorm (eps 1e-6) |
| Vision input | 448 x 448 tiles, 14 x 14 patches (1024 patches and a CLS token per tile), learned position embedding |
| Projector | Pixel shuffle v2 with ratio 0.5 (256 tokens of 12800 dims per tile), then `mlp1`: LayerNorm, Linear 12800 to 5120, GELU, Linear 5120 to 5120 |
| Image tokens | `<img>` (151665), 256 `<IMG_CONTEXT>` (151667) per tile, `</img>` (151666); vLLM's processor puts them in place of `<image>` |
| Tokenizer | Byte-level BPE `tokenizer.json` (151,643 BPE ids and 22 added tokens; BOS `<｜begin▁of▁sentence｜>` 151646, EOS `<｜end▁of▁sentence｜>` 151643), with the image tokens of `added_tokens.json` after its ids |
| Dtype | BF16 |

## Image path

1. vLLM's InternVL-family processor (the processor of vLLM's own class for
   this architecture, which the factory keeps) cuts an image into 448 x 448
   tiles and expands the `<image>` placeholder of the prompt. With
   `max_dynamic_patch` 1, the tested setting, an image is one tile.
2. The model runner calls `embed_multimodal` with the tile pixels. The model
   splits the images of one call into encoder runs that fit the largest
   encoder bucket, allocates the encoder cache blocks of each image, and pads
   a run to its bucket with zero tiles that write to the scratch block.
3. The vision encoder graph runs one tile in each 1024-patch attention block:
   it pads the 1025 rows of a tile to 1152 (a multiple of 128), masks the pad
   rows with per-row attention bounds, drops the CLS and pad rows after the
   last layer, then runs the pixel shuffle and `mlp1`, and writes the 256
   tokens of each tile into the encoder cache.
4. The prefill graph reads the cached tokens through the encoder slot mapping
   of the model runner and puts them in the `<IMG_CONTEXT>` rows of the prompt
   embeddings (`merge_multimodal_embeddings`).

The plugin finds the encoder hooks of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsEncoderCacheLayout`) through its own model
registry, which does not hold contrib models. For this model it therefore uses
its defaults: a merge factor of 1, so one encoder cache block holds
`encoder_attention_block_size` rows (1024), and no per-step encoder budget.
`embed_multimodal` handles both: an image fills its cache blocks densely and
leaves the tail of its last block unused (the runner reads only the real rows
of each block), and several images in one step run as several encoder runs.
The factory declares none of these hooks.

## Kernel paths

| Component | Phase | Path |
|---|---|---|
| Text QKV | prefill | `NF.qkv_proj` with the fused RoPE and the Q, K and V bias |
| Text attention | prefill | `NF.flash_attention` over the tokens of the step when segmented prefill is off (the tested setup), `NF.segmented_attention` over the paged KV cache when it is on |
| Text KV write | prefill | `index_put_` at the slots of `paged_slot_indices` (`vllm_neuron.model.kv_cache`), so a padding slot (-1) writes the null block |
| Text output | prefill | `NF.o_proj`, then a reduce-scatter |
| Text attention | decode | `NF.attention_decode` (QKV with bias, RoPE, attention, output projection, KV cache update), with `build_per_head_block_table` and `build_per_head_slot_mapping` of `vllm_neuron.model.kv_cache`, then an all-reduce |
| Text MLP | both | `NF.mlp` |
| Vision QKV | encoder | `NF.qkv_proj`, then the QK RMSNorm in torch with a cross-rank sum of squares |
| Vision attention | encoder | `NF.flash_attention` with per-row bounds |
| Vision output | encoder | `NF.o_proj`, then an all-reduce and the bias |
| Vision MLP | encoder | `NF.mlp` with `skip_gate=True` and exact GELU, then an all-reduce and the fc2 bias |
| `mlp1` | encoder | torch matmuls, column- then row-parallel, then an all-reduce |

The embeddings, the norms, the patch convolution and the sampling stay in
torch. The decode graph and the encoder graph compile at `-O3`
(`compiler_args_for`); the prefill graph keeps the base level.

## Parallelism

| Feature | Status | Notes |
|---|---|---|
| Text TP | TP 8 at LNC 2, the tested degree (`test/integration/test_model.py`); TP 2 in the CPU tests | TP 8 gives each rank 5 Q heads and 1 KV head. The TP degree must divide the 40 Q heads and the 152064 vocabulary rows. |
| Sequence parallelism (text prefill) | Yes | All-gather before attention and the MLP, reduce-scatter after. The prefill bucket must be larger than and divisible by the TP degree. |
| Vision encoder TP | Encoder TP 8, the tested degree; encoder TP 2 in the CPU tests | The 25 heads pad to 32 at TP 8 (4 head slots per rank, 7 pad heads with zero weights). Set `"tp_size"` in `encoder_neuron_config`; without it the encoder runs at TP 1 with encoder DP over the ranks, and the model logs a warning. |
| Vision encoder DP | Untested | The encoder scatters and gathers the tiles over the encoder DP group. |
| Quantization | No | The factory refuses a quantization other than BF16 and a quantized checkpoint. |

## Limits

- The checkpoint geometry: 448 x 448 tiles of 14 x 14 patches,
  `select_layer` -1, `ps_version` v2, the default RoPE, no sliding window,
  SiLU in the text MLP, GELU and RMSNorm in the encoder, no vision QKV bias.
  The factory refuses other values.
- `encoder_neuron_config` is required, with `encoder_attention_block_size`
  1024 and buckets of whole tiles. The factory refuses an engine whose
  `mm_processor_kwargs` let an image have more tiles than the largest bucket
  (the checkpoint default is up to 6 tiles plus a thumbnail tile).
- One engine runs the vision encoder and the text decoder. The disaggregated
  encoder roles (`mm_encoder_only`, `mm_language_model_only`) are refused.
- Precomputed image embeddings (`image_embeds`) raise an error.
- The KV cache is BF16. A chunked prefill needs segmented prefill: the factory
  refuses `max_num_batched_tokens` below `max_model_len` when segmented
  prefill is off.

## Tokenizer

`tokenizer.py` loads the byte-level BPE `tokenizer.json` of the checkpoint as
it is, with the generic fast tokenizer of transformers (`TokenizersBackend`).
That tokenizer appends the image tokens of `added_tokens.json` (`<img>`,
`</img>`, `<IMG_CONTEXT>` and six more) after the ids of `tokenizer.json`, in
the order of the file, so `<img>` is 151665, `</img>` 151666 and
`<IMG_CONTEXT>` 151667, and it prepends BOS as `tokenizer_config.json` sets
(`add_bos_token`). `plugin.py` registers it as the vLLM tokenizer mode
`skywork_r1v`, with vLLM's HF renderer; vLLM's InternVL-family processor then
takes the image token ids from it.

`tokenizer_config.json` names the class `LlamaTokenizerFast`. transformers
5.17.0, the version in the vLLM Neuron 0.32.0.1.3.0 image, loads that class
with a Metaspace pre-tokenizer and decoder in place of the byte-level ones,
numbers the added tokens again from 151643 (`<img>` 151643, `</img>` 151644,
`<IMG_CONTEXT>` 151645, BOS 151655, EOS 151652, ids that `tokenizer.json`
gives to other tokens) and adds no BOS. vLLM's default tokenizer mode loads
the tokenizer that way, so it is not supported: the serve command and the
tests use `--tokenizer-mode skywork_r1v`.

## Feature status

| Feature | Status | Covered by |
|---|---|---|
| Text and image prompts, one 448 x 448 tile per image | Yes on device: logits within every bound and no argmax divergence for 2 text prompts and 1 image prompt, batch 1 and 4, on vLLM Neuron 0.32.0.1.3.0 | `test/integration/test_model.py` (TP 8, LNC 2) |
| Tokenizer (`skywork_r1v` mode) | Yes on device: the logit test asserts the prompt ids against `tokenizer.json` and the engine's tokenizer, and the serve smoke ran with the mode; the CPU tests check the mode on a tiny tokenizer of the same layout | `test/integration/test_model.py`; README validation report (serve smoke); `test/unit/test_tokenizer.py` |
| vLLM's default tokenizer mode | Not supported (see Tokenizer) | - |
| Image merge, prefill, decode | On device for the image prompt of the logit test; with padding slots (-1) on CPU only | `test/integration/test_model.py`; `test/unit/test_tiny_model_cpu.py` (tiny checkpoint, TP 2) |
| Several images in one encoder call | CPU only | `test/unit/test_tiny_model_cpu.py` |
| Images of more than one tile | CPU only (a 2-tile image in the tiny encoder); untested on device | `test/unit/test_tiny_model_cpu.py` |
| More than one image in one prompt | Untested | - |
| Context up to 279 positions | Yes on device (logit test: the 263-token image prompt and 16 generated tokens) | `test/integration/test_model.py` |
| Context of 280 to 1,960 positions | Runs on device with no reference check: the long-prompt serve smoke, 1,448 prompt tokens and 512 generated tokens; logit accuracy is untested | README validation report (long-prompt serve smoke) |
| Context of 1,961 to 2,048 positions | Untested | - |
| Context above 2048 tokens | Untested | - |
| Segmented (chunked) prefill | Untested | - |
| Prefix caching, LoRA, speculative decoding, pipeline parallelism | Untested or not implemented | - |
| Non-greedy on-device sampling | Untested | - |
