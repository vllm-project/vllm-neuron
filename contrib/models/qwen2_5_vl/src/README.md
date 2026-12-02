# Qwen2.5-VL text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of Qwen2.5-VL: the text decoder and the LM head. It is registered
for the architecture `Qwen2_5_VLForConditionalGeneration`. The target
checkpoint is `Qwen/Qwen2.5-VL-3B-Instruct` at revision
`66285546d2b821cf421d4f5eb2576359d3770cd3`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `Qwen2_5_VLForConditionalGeneration`, the registered class: config checks, then the build of the model |
| `config.py` | `Qwen2_5_VLTextConfig`, read from the flat (transformers 4.x) or the nested `text_config` (transformers 5.x) form |
| `model.py` | The decoder, the LM head, the KV cache wiring and the weight loading |

## Architecture

| Field | Value (Qwen2.5-VL-3B-Instruct) |
|-------|-------|
| Layers | 36 |
| Hidden size | 2048 |
| Intermediate size | 11008 (SwiGLU, `silu`) |
| Attention | GQA, 16 Q heads, 2 KV heads, head_dim 128, full attention (`use_sliding_window` false) |
| QKV bias | Yes; `o_proj` and the MLP have no bias |
| RoPE | M-RoPE with sections [16, 24, 24], theta 1.0e6. For text input it equals 1D RoPE |
| Vocabulary | 151936, LM head tied to the embedding (`tie_word_embeddings` true) |
| Dtype | BF16 |

The checkpoint holds the whole Qwen2.5-VL model: `model.*` (the text
decoder, 434 tensors) and `visual.*` (the vision tower, 390 tensors). It has
no `lm_head.weight`, because the LM head is tied to `model.embed_tokens.weight`.
The weight mappings read the 434 text tensors and nothing else; the LM head
loads from the embedding tensor. A checkpoint in the transformers 5.x key
layout (`model.language_model.*`) and a checkpoint with a separate
`lm_head.weight` map too.

M-RoPE splits the rotary frequencies into time, height and width sections and
gives each section its own position. Text tokens have the same position in all
three sections, so the rotation is the 1D RoPE of `rope_theta`, and the model
computes 1D RoPE. The model does not implement vLLM Neuron's `SupportsMRoPE`,
so the model runner gives it standard positions.

The checkpoint config has a `vision_config`, so the Neuron platform makes an
`encoder_neuron_config` for it, and the model runner passes that config to
`from_configs` with `text_neuron_config`. The model has no encoder and does
not use it.

## Kernel paths

- Prefill: all-gather from sequence parallelism, the input RMSNorm, the fused
  QKV + bias + RoPE kernel (`NF.qkv_proj`), the KV cache write, attention, the
  O projection kernel (`NF.o_proj`) and a reduce-scatter. With segmented
  prefill on (`kv_segment_size` in the metadata), attention is
  `NF.segmented_attention` over the cached context of the earlier chunks and
  the current chunk. Otherwise it is `NF.flash_attention` over the current
  step, which is the whole prompt (see Limits).
- Decode: the input RMSNorm, then the fused attention block kernel
  (`NF.attention_decode`) with QKV, bias, RoPE, the in-place KV cache write
  and the O projection, then an all-reduce. The model gives the kernel the
  bound 4D cache, the 2D block table and the `[B, S]` write slots;
  `attention_decode` builds the per-head mapping when a rank holds more than
  one KV head.
- MLP: `NF.mlp` (SwiGLU) on the per-rank intermediate columns (2752 at TP 4),
  with an all-gather and a reduce-scatter on prefill and an all-reduce on
  decode.
- KV cache writes of the model (prefill) map the write slots through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot (-1)
  writes the null block. The decode kernel skips a padding slot.
- LM head: a column-parallel linear layer sharded on the vocabulary, then the
  on-device sampler.

The top-level `forward` (LM head, logits gather and sampler) and the backbone
`forward` are adapted from `vllm_neuron/model/qwen3_vl/model_common.py`
(`Qwen3VLGenerationMixin` and `Qwen3VLTextBackboneForwardMixin`), without the
M-RoPE positions and the vision inputs. The folder imports nothing from
another model package.

## Parallelism

- Tensor parallelism over the Q and KV heads, the MLP intermediate dimension
  and the vocabulary (embedding and LM head).
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- With fewer KV heads than ranks, a group of ranks shares one KV head: at TP 4,
  ranks 0 and 1 hold KV head 0, and ranks 2 and 3 hold KV head 1. The TP
  degree must divide the Q heads, the intermediate size and the vocabulary,
  and must divide the KV heads or be a multiple of them. For
  Qwen2.5-VL-3B-Instruct that leaves TP 1, 2, 4, 8 and 16.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject
`use_sliding_window=True`, a `hidden_act` other than `silu`, a RoPE type
other than the Qwen2.5-VL M-RoPE (`mrope` in `config.json`, `default` in
transformers 5.x), a checkpoint dtype other than BF16, a quantization other
than BF16, and a TP degree that does not fit the heads (see Parallelism).
Without segmented prefill, the prefill attention sees only the tokens of the
current step, so the factory rejects `max_num_batched_tokens` smaller than
`max_model_len` in that case.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Supported; on a `trn2.48xlarge` with vLLM Neuron 0.32.0.1.3.0 at TP 4 and LNC 1, both cases of the integration test passed and both serve smokes returned every requested token; CPU: a tiny checkpoint through the vLLM engine in `test/unit/test_engine_cpu.py` |
| One-step prefill (segmented prefill off) | Supported; used by the integration test (prompts of 6 and 11 tokens) and by the serve smokes (prompts of up to 1,447 tokens) on the device; CPU: `test/unit/test_tiny_model_cpu.py` |
| Segmented prefill | Supported; CPU only (`test/unit/test_tiny_model_cpu.py`), untested on a device |
| Batch decode | Supported; covered by the batch-4 integration case on the device (passed); CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Two short prompts, model length 2048 | Covered by the integration test on the device (passed) |
| Contexts longer than the test prompts, up to the 2048-token model length | Logits untested; the long-prompt serve smoke ran one 1,447-token prompt with 512 generated tokens and checks only the token counts |
| Model length beyond 2048 tokens (up to 128000) | Untested |
| Tied LM head | Supported; used by the integration test on the device (passed); CPU: `test/unit/test_tiny_model_cpu.py` |
| Separate `lm_head.weight`; transformers 5.x key layout | Mapped; CPU mapping tests only (`test/unit/test_weight_mapping.py`), untested on a device |
| On-device greedy sampling | Used on the device by the integration test (`all_greedy`) and by the `temperature` 0 requests of the serve smokes |
| Non-greedy on-device sampling | Untested |
| Image or video input | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
