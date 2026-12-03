# Mistral-Small-3.1 text decoder: architecture and feature status

This package implements the text path of `Mistral3ForConditionalGeneration`
for the `neuron_native` backend of vLLM Neuron 0.32.0.1.3.0: the Mistral text
decoder and the separate `lm_head` of
`mistralai/Mistral-Small-3.1-24B-Instruct-2503` (revision
`6422280d08bb8453a133c022ef110d6fdef41559`), in BF16. The Pixtral vision tower
and the multimodal projector are not implemented, and the model takes text
input only.

## Architecture

| Parameter | Text decoder (Mistral) |
|-----------|------------------------|
| Layers | 40 |
| Hidden size | 5120 |
| Intermediate size | 32768 |
| Attention heads | 32 query heads, 8 KV heads, head_dim 128 (explicit; not 5120 / 32) |
| Bias | None |
| Normalization | RMSNorm (eps 1e-5) |
| Activation | SwiGLU (SiLU) |
| Position | 1D RoPE (rotate_half), theta 1e9, no scaling |
| Attention | Full causal on every layer (`sliding_window` is null) |
| Vocabulary | 131072, separate `lm_head` |
| Context | 131072 (`max_position_embeddings`) |
| Checkpoint dtype | BF16 |

The checkpoint stores the text decoder under `language_model.model.*` and the
head as `language_model.lm_head.weight`. The weight mappings
(`build_text_weight_mappings` in `model.py`) fuse Q, K and V into one QKV
weight per layer and name no `vision_tower.*` or `multi_modal_projector.*`
tensor, so those are not read.

## Files

| File | Contents |
|------|----------|
| `config.py` | `Mistral3TextConfig`, built from the `text_config` of the checkpoint config, with the checks of the text features |
| `text_model.py` | RMSNorm, RoPE, attention, MLP and decoder layer, adapted from `vllm_neuron/model/llama3/model.py` at vLLM Neuron 0.32.0.1.3.0 |
| `model.py` | Embedding, decoder stack, final norm, LM head, sampler, KV spec, KV binding and weight loading |
| `checkpoint.py` | `hf_shard_dir`: the directory of HuggingFace-format shards that the weight loading reads |
| `factory.py` | The registered class; the quantization, parallelism, prefill, KV cache dtype, speculative decoding, LoRA and decode context parallel checks |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point |

The model imports the shared building blocks that vLLM Neuron 0.32.0.1.3.0
ships (`vllm_neuron.functional`, `vllm_neuron.nn`, `paged_slot_indices`,
`KVSpec` and `LayerSpec` from `vllm_neuron.model.kv_cache`, the weight loaders
of `vllm_neuron.utils.weight_loader`, and `SafetensorsCheckpoint` of
`vllm_neuron.utils.checkpoints`). It imports no other model package. The
decoder layers of `text_model.py` are adapted from the Llama reference
decoder of the same release, because the Mistral decoder has the same layer
structure; they keep the BF16 path with tensor parallelism and a prefill in
one step, and leave out quantization, LoRA, component data parallelism,
decode context parallelism, the FP8 KV cache, segmented prefill and the
speculative-decoding hooks.

## Checkpoint files

The repository has two copies of the weights: the HuggingFace layout in ten
`model-0000N-of-00010.safetensors` shards, listed in
`model.safetensors.index.json`, and the Mistral layout in
`consolidated.safetensors`, which the index does not list. The plugin's
`SafetensorsCheckpoint` reads every `.safetensors` file of the directory that
it gets. `hf_shard_dir` in `checkpoint.py` gives it a directory with the index
shards only, through the public loader API: a temporary directory of symbolic
links for a local checkpoint that also has `consolidated.safetensors`, and a
download of the index shards at the engine's `--revision` for a Hub id. The
loader then reads about 48 GB instead of about 96 GB. `test/unit/test_weights.py`
checks the selection.

## Kernel paths

- Prefill: all-gather from sequence parallelism, the fused QKV projection
  with RoPE (`NF.qkv_proj`), the KV cache write, causal `NF.flash_attention`
  over the tokens of the step, the output projection kernel (`NF.o_proj`) and
  a reduce-scatter. The KV cache write maps the write slots through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot (-1)
  writes the null block.
- Decode: the fused attention block kernel (`NF.attention_decode`) with QKV,
  RoPE, the in-place KV cache write and the output projection, then an
  all-reduce. The decode mask is built once per step and shared by the 40
  layers.
- MLP: `NF.mlp` (gate, up, SiLU and down). Prefill all-gathers from sequence
  parallelism and reduce-scatters; decode all-reduces.
- LM head: a column-parallel linear over the vocabulary, with on-device
  sampling (`vllm_neuron.nn.sampler.Sampler`).

## Feature status

| Feature | Status | Covered by |
|---------|--------|------------|
| Text generation, TP 16, LNC 1 | Working on Trn2 with vLLM Neuron 0.32.0.1.3.0 | `test/integration/test_model.py` (batch 1 and batch 4, model length 2048, both PASSED) and the serve smoke of the README validation report |
| Prefill in one step (model length 2048) | Working; logit accuracy checked on short prompts only | `test/integration/test_model.py`, two prompts of 7 and 12 tokens in the 2048-token prefill bucket. The long-prompt serve smoke (one 1,444-token prompt and 512 generated tokens) checks only the token counts and the finish reason |
| Decoder on CPU (TP 4, the per-rank geometry of TP 16) | Implemented | `test/unit/test_tiny_model_cpu.py` (padded prefill and two decode steps against HF) |
| vLLM pipeline on CPU (TP 2) | Implemented | `test/unit/test_tiny_e2e_cpu.py` (two text requests against HF) |
| Model lengths above 2048 | Untested | None |
| Other TP degrees on a device | Untested | None |
| Image input | Not implemented; vLLM rejects an image request | `test/unit/test_tiny_e2e_cpu.py` |
| Segmented or chunked prefill, prefix caching | Not supported; the factory rejects them | `test/unit/test_config.py` |
| Quantization, FP8 KV cache, LoRA, speculative decoding | Not supported; the factory rejects them | `test/unit/test_config.py` |

## Parallelism

The text decoder takes a TP degree that divides the 32 query heads and the
MLP intermediate size (32768), and for which the 8 KV heads divide by the TP
degree or the TP degree is a multiple of 8 (each KV head is then
replicated): 1, 2, 4, 8, 16 and 32. Only TP 16 runs on a device. At TP 16,
each rank has 2 query heads and 1 KV head, and each KV head is on 2 ranks.

Prefill uses sequence parallelism: the embedding scatters the tokens over the
ranks, each attention and MLP all-gathers them and reduce-scatters the
result, and the final norm output is all-gathered. The prompt length (after
bucketing) must be larger than the TP degree and divisible by it. Decode uses
all-reduce. Attention, MLP, embedding and LM head data parallelism and decode
context parallelism are not implemented, and the factory rejects them.

## Why the image path is not included

vLLM Neuron 0.32.0.1.3.0 reads the encoder hooks of a model
(`SupportsSpatialMerge`, `SupportsEncoderBudget`,
`SupportsEncoderCacheLayout`) through its own model registry
(`vllm_neuron.utils.mm_utils`), which does not hold contrib models. For a
contrib vision model it therefore uses a merge factor of 1, so one block of
the on-device encoder cache holds `encoder_attention_block_size` rows, and
each image takes at least one whole block. The scheduler's encoder cache
manager admits and keeps images by their token count. With Pixtral images of
a few hundred tokens and 1024-row blocks, the device cache runs out of blocks
while the scheduler still has room, and the model step then stops with
"Encoder cache full". This folder therefore serves the text path only.
