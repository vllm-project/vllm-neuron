# MiniCPM-o 2.6 text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of MiniCPM-o 2.6: the Qwen2 text decoder and its `lm_head`. It is
registered for the architecture `MiniCPMO`. The target checkpoint is
`openbmb/MiniCPM-o-2_6` at revision
`cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `MiniCPMO`, the registered class: config checks, then the build of the model |
| `config.py` | `MiniCPMOTextConfig`, read from the top-level fields of the HF `MiniCPMOConfig` |
| `model.py` | The decoder, the `lm_head`, the KV cache wiring and the weight loading |
| `weight_loaders.py` | The fused QKV bias loader and the padded, chunked MLP loaders |

## Architecture

| Field | Value (MiniCPM-o 2.6) |
|-------|-------|
| Layers | 28 |
| Hidden size | 3584 |
| Intermediate size | 18944 (SwiGLU, `silu`) |
| Attention | GQA, 28 Q heads, 4 KV heads, head_dim 128, full attention (`use_sliding_window` false) |
| QKV bias | Yes; `o_proj` and the MLP have no bias |
| RoPE | 1D, theta 1.0e6, no scaling |
| Vocabulary | 151700, separate `llm.lm_head.weight` (not tied) |
| Dtype | BF16 |

The HF `MiniCPMOConfig` is a `Qwen2Config` subclass, so the text decoder
fields are at the top level of `config.json`, next to `vision_config`,
`audio_config` and `tts_config`. The checkpoint holds the whole model:
`llm.*` (the text decoder and `llm.lm_head.weight`), `vpm.*` (SigLIP),
`resampler.*`, `apm.*` (Whisper), `audio_projection_layer.*` and `tts.*`. The
weight mappings read the 339 `llm.*` tensors and nothing else. Because the
config has a `vision_config`, the plugin fills in a default
`encoder_neuron_config` and the model runner passes it to the factory, which
does not use it: the model builds no encoder.

For a text-only prompt, the HF model embeds the tokens with
`llm.model.embed_tokens` and runs its `Qwen2ForCausalLM` on them, with no
embedding scale. This module computes the same decoder.

## Kernel paths

- Prefill: all-gather from sequence parallelism, the fused input RMSNorm +
  QKV + bias + RoPE kernel (`NF.qkv_proj`), the KV cache write, attention, the
  O projection kernel (`NF.o_proj`) and a reduce-scatter. With segmented
  prefill on (`kv_segment_size` in the metadata), attention is
  `NF.segmented_attention` over the cached context of the earlier chunks and
  the current chunk. Otherwise it is `NF.flash_attention` over the current
  step, which is the whole prompt (see Limits).
- Decode: the fused attention block kernel (`NF.attention_decode`) with the
  input RMSNorm, QKV, bias, RoPE, the in-place KV cache write and the O
  projection, then an all-reduce. The model gives the kernel the bound 4D
  cache, the 2D block table and the `[B, S]` write slots;
  `attention_decode` builds the per-head mapping when a rank holds more than
  one KV head. The kernel gets the QKV bias in FP32 (`decode_qkv_bias`), so it
  adds the BF16 checkpoint bias once after the projection, as the HF BF16
  linear does.
- MLP: `NF.mlp`. The per-rank intermediate dimension (4,736 at TP 4) is
  padded with zero columns to a multiple of 128 and split into equal chunks
  of at most 3,200 columns (two chunks of 2,432 at TP 4), because the prefill
  MLP kernel takes at most 4,096 columns. A zero gate and up column give a
  zero activation, and the matching down rows are zero, so the padding does
  not change the output. The chunk outputs are summed in FP32. On decode the
  first chunk also folds in the residual add.
- KV cache writes of the model (prefill) map the write slots through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot (-1)
  writes the null block. The decode kernel skips a padding slot.

## Parallelism

- Tensor parallelism over the Q and KV heads, the MLP intermediate dimension
  and the vocabulary (embedding and `lm_head`).
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- With fewer KV heads than ranks, a group of ranks shares one KV head. The TP
  degree must divide the Q heads, the intermediate size and the vocabulary, and
  must divide the KV heads or be a multiple of them. For MiniCPM-o 2.6 that
  leaves TP 1, 2 and 4.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject tied
embeddings, `use_sliding_window=True`, a `hidden_act` other than `silu`, a
RoPE type other than `default`, a quantization other than BF16, and a TP
degree that does not fit the heads (see Parallelism). Without segmented
prefill, the prefill attention sees only the tokens of the current step, so
the factory rejects `max_num_batched_tokens` smaller than `max_model_len` in
that case.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Implemented; device: `test/integration/test_model.py` (TP 4, LNC 1, vLLM Neuron 0.32.0.1.3.0, 2 prompts of 6 and 11 tokens, 16 generated tokens each) and the serve smoke; CPU: `test/unit/test_tiny_model_cpu.py` |
| One-step prefill (segmented prefill off) | Implemented; device: the integration test (prompts of 6 and 11 tokens) and the 1,447-token serve request (no logit check); CPU: `test/unit/test_tiny_model_cpu.py` |
| Segmented prefill | Implemented; CPU only (`test/unit/test_tiny_model_cpu.py`) |
| Batch decode | Implemented; device: `test_model_accuracy[4-2048]` (the same prompt in all 4 rows); CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Logits of prompts longer than the two test prompts; model length beyond 2048 tokens (up to 32768) | Untested |
| The vLLM `LLM(...)` engine path with `trust_remote_code=True` | Device: the integration test at TP 4; CPU: TP 1 in `test/unit/test_vllm_engine_cpu.py` |
| `vllm serve` with the `pip install` entry point | Device: the serve smoke at TP 4 (`/v1/completions`) |
| On-device greedy sampling | Used by the integration test |
| Non-greedy on-device sampling | Untested |
| Image, video or audio input; speech output | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
