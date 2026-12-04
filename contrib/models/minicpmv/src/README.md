# MiniCPM-V 4 text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of MiniCPM-V 4: the Llama text decoder and its `lm_head`. It is
registered for the architecture `MiniCPMV`. The target checkpoint is
`openbmb/MiniCPM-V-4` at revision
`c0d840f2874630f618bb5e6b23c697de4d76f055`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `MiniCPMV`, the registered class: config and engine checks, then the build of the model |
| `config.py` | `MiniCPMVTextConfig`, read from the top-level fields of the HF `MiniCPMVConfig` |
| `model.py` | The decoder, the `lm_head`, the KV cache wiring and the weight loading |

`model.py` is adapted from the BF16 path of the Llama model in
`vllm_neuron/model/llama3/model.py` of vLLM Neuron 0.32.0.1.3.0: the decoder
is the Llama decoder with the Llama tensor names under the `llm.` prefix. The
changes are the RoPE frequencies (LongRoPE, see below), the weight keys, and
the removal of the quantized variants, the data-parallel options, decode
context parallelism, LoRA, the Eagle3 hidden-state outputs and split
sampling.

## Architecture

| Field | Value (MiniCPM-V 4) |
|-------|-------|
| Layers | 32 |
| Hidden size | 2560 |
| Intermediate size | 10240 (SwiGLU, `silu`) |
| Attention | GQA, 32 Q heads, 2 KV heads, head_dim 128, full attention |
| Bias | None (`attention_bias` and `mlp_bias` false) |
| RoPE | LongRoPE, theta 10,000, `factor` 1.0, `original_max_position_embeddings` 32786, equal short and long factors |
| Context | `max_position_embeddings` 32768 |
| Vocabulary | 73448, separate `llm.lm_head.weight` (not tied) |
| Dtype | BF16 |

The HF `MiniCPMVConfig` of MiniCPM-V 4 (`version` 4.0) is a `LlamaConfig`
subclass, so the text decoder fields are at the top level of `config.json`,
next to `vision_config`, `slice_config` and the resampler fields. The
checkpoint holds the whole model: `llm.*` (the text decoder and
`llm.lm_head.weight`), `vpm.*` (SigLIP) and `resampler.*`. The weight
mappings read the 291 `llm.*` tensors and nothing else. Because the config
has a `vision_config`, the plugin fills in a default `encoder_neuron_config`
and the model runner passes it to the factory, which does not use it: the
model builds no encoder.

For a text-only prompt, the HF model embeds the tokens with
`llm.model.embed_tokens` and runs its `LlamaForCausalLM` on them, with no
embedding scale. This module computes the same decoder.

Other MiniCPM-V checkpoints share the `MiniCPMV` architecture string with
other text decoders (version 2.6 has a Qwen2 decoder, version 4.5 a Qwen3
decoder). `MiniCPMVTextConfig` refuses every `version` other than 4.0.

## RoPE

The HF LongRoPE divides the default frequencies by `short_factor` for a
sequence of at most `original_max_position_embeddings` tokens and by
`long_factor` for a longer one, and scales cos and sin by an attention factor.
This model always uses `short_factor`. MiniCPM-V 4 has equal short and long
factors and `factor` 1.0, so its tables equal the HF tables at every
position and its attention factor is 1.0. For a config with different
factors, the factory refuses a `max_model_len` above
`original_max_position_embeddings`. The frequencies are computed once on the
CPU at construction and kept as a non-persistent buffer, which the forward
pass moves to the device.

## Kernel paths

- Prefill: all-gather from sequence parallelism, the fused QKV + RoPE kernel
  (`NF.qkv_proj`), the KV cache write, attention, the O projection kernel
  (`NF.o_proj`) and a reduce-scatter. With segmented prefill on
  (`kv_segment_size` in the metadata), the QKV kernel also writes the KV cache
  and attention is `NF.segmented_attention` over the cached context of the
  earlier chunks and the current chunk. Otherwise it is `NF.flash_attention`
  over the current step, which is the whole prompt (see Limits).
- Decode: the fused attention block kernel (`NF.attention_decode`) with QKV,
  RoPE, the in-place KV cache write and the O projection, then an
  all-reduce. The decode mask is built once per step on layer 0 and reused by
  the other layers.
- MLP: `NF.mlp` (2,560 intermediate columns per rank at TP 4), with an
  all-gather and a reduce-scatter on prefill and an all-reduce on decode.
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
  must divide the KV heads or be a multiple of them. For MiniCPM-V 4 that
  leaves TP 1, 2, 4 and 8.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject a MiniCPM-V
version other than 4.0, tied embeddings, `attention_bias` or `mlp_bias`, a
`hidden_act` other than `silu`, a RoPE type other than `default` and
`longrope`, LongRoPE factor lists that do not have `head_dim / 2` entries, a
non-BF16 or quantized checkpoint, a KV cache dtype other than BF16,
data-parallel `neuron_config` sizes above 1, decode context parallelism, and a
TP degree that does not fit the heads (see Parallelism). Without segmented
prefill, the prefill attention sees only the tokens of the current step, so
the factory rejects `max_num_batched_tokens` smaller than `max_model_len` in
that case.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Device: `test/integration/test_model.py` (TP 4, LNC 1, vLLM Neuron 0.32.0.1.3.0) and the serve smoke; CPU: `test/unit/test_tiny_model_cpu.py` |
| One-step prefill (segmented prefill off) | Device: the integration test (prompts of 25 and 12 tokens) and the long-prompt serve smoke (1,453 tokens in one step, no logit check); CPU: `test/unit/test_tiny_model_cpu.py` |
| Segmented prefill | Implemented; CPU only (`test/unit/test_tiny_model_cpu.py`) |
| Batch decode | Device: the batch-4 integration case (the same prompt in every row) and the batch-4 server; CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| LongRoPE tables | CPU: `test/unit/test_config.py` against the transformers Llama rotary embedding, positions 0 to 4,095 and 32,640 to 32,767 |
| Contexts longer than the two test prompts | Logits untested; the long-prompt serve smoke reaches 1,965 of the 2,048 positions without a logit check |
| Model length beyond 2048 tokens (up to 32768) | Untested |
| The vLLM `LLM(...)` engine path | Device: the integration test at TP 4 with the checkpoint's `MiniCPMVConfig`; CPU: TP 1 with a `LlamaConfig` (`test/unit/test_vllm_engine_cpu.py`) |
| On-device greedy sampling | Used by the integration test |
| Non-greedy on-device sampling | Untested |
| Image or video input | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
