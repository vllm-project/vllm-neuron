# Qwen2.5-Omni thinker text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of Qwen2.5-Omni: the thinker text decoder and the thinker `lm_head`.
It is registered for the architecture `Qwen2_5OmniModel`. The target
checkpoint is `Qwen/Qwen2.5-Omni-7B` at revision
`ae9e1690543ffd5c0221dc27f79834d0294cba00`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `Qwen2_5OmniModel`, the registered class: config checks, then the build of the model |
| `config.py` | `Qwen2_5OmniTextConfig`, read from `thinker_config.text_config` |
| `model.py` | The decoder, the `lm_head`, the KV cache wiring and the weight loading |

## Architecture

| Field | Value (Qwen2.5-Omni-7B) |
|-------|-------|
| Layers | 28 |
| Hidden size | 3584 |
| Intermediate size | 18944 (SwiGLU, `silu`) |
| Attention | GQA, 28 Q heads, 4 KV heads, head_dim 128, full attention |
| QKV bias | Yes; `o_proj` and the MLP have no bias |
| RoPE | M-RoPE with sections [16, 24, 24], theta 1.0e6. For text input it equals 1D RoPE |
| Vocabulary | 152064, separate `thinker.lm_head.weight` (not tied) |
| Dtype | BF16 |

The checkpoint holds the whole Qwen2.5-Omni model: `thinker.model.*` (the text
decoder), `thinker.lm_head.weight`, `thinker.visual.*`, `thinker.audio_tower.*`,
`talker.*` and `token2wav.*`. The weight mappings read the 339 tensors of the
thinker text decoder and its `lm_head` and nothing else.

M-RoPE splits the rotary frequencies into time, height and width sections and
gives each section its own position. Text tokens have the same position in all
three sections, so the rotation is the 1D RoPE of `rope_theta`, and the model
computes 1D RoPE. The model does not implement vLLM Neuron's `SupportsMRoPE`,
so the model runner gives it standard positions.

## Kernel paths

- Prefill: all-gather from sequence parallelism, the fused input RMSNorm +
  QKV + bias + RoPE kernel (`NF.qkv_proj`), the KV cache write, attention, the
  O projection kernel and a reduce-scatter. With segmented prefill on
  (`kv_segment_size` in the metadata), attention is `NF.segmented_attention`
  over the cached context of the earlier chunks and the current chunk.
  Otherwise it is `NF.flash_attention` over the current step, which is the
  whole prompt (see Limits).
- Decode: the fused attention block kernel (`NF.attention_decode`) with the
  input RMSNorm, QKV, bias, RoPE, the in-place KV cache write and the O
  projection, then an all-reduce. The model gives the kernel the bound 4D
  cache, the 2D block table and the `[B, S]` write slots;
  `attention_decode` builds the per-head mapping when a rank holds more than
  one KV head.
- MLP: the per-rank intermediate dimension is split into chunks of at most
  3200 columns (3200 and 1536 at TP 4), because the prefill MLP kernel takes
  at most 4096 columns. The chunk outputs are summed in FP32. On decode the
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
  must divide the KV heads or be a multiple of them. For Qwen2.5-Omni-7B that
  leaves TP 1, 2 and 4.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject tied
embeddings, `use_sliding_window=True`, a `hidden_act` other than `silu`, a
RoPE type other than `default`, a quantization other than BF16, an
`encoder_neuron_config`, and a TP degree that does not fit the heads (see
Parallelism). Without segmented prefill, the prefill attention sees only the
tokens of the current step, so the factory rejects `max_num_batched_tokens`
smaller than `max_model_len` in that case.

## Feature status

| Feature | Status |
|---|---|
| BF16 thinker text generation | Supported; logits validated by the integration test on Trn2 at TP 4, LNC 1 (vLLM Neuron 0.32.0.1.3.0), and run by the serve smokes |
| One-step prefill (segmented prefill off) | Supported; used by the integration test (prompts of 6 and 11 tokens) and the serve smokes (prompts up to 1,447 tokens) on a device; CPU: `test/unit/test_tiny_model_cpu.py` |
| Segmented prefill | Supported; CPU only (`test/unit/test_tiny_model_cpu.py`), untested on a device |
| Batch decode | Supported; covered by the batch-4 integration case on a device (each prompt in all 4 rows); CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Two short prompts (6 and 11 tokens), model length 2048 | Covered by the integration test (PASSED at batch 1 and batch 4) |
| Contexts longer than the test prompts | Logits untested. The long-prompt serve smoke runs one 1,447-token prompt with 512 generated tokens and checks only the lengths and the finish reason |
| A sequence that fills all 2048 positions; model length beyond 2048 tokens (up to 32768) | Untested |
| On-device greedy sampling | Used by the integration test |
| Non-greedy on-device sampling | Untested |
| Image, video or audio input; speech output | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
