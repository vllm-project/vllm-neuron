# Step3-VL text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of Step3-VL: the dense Qwen3 text decoder and the `lm_head`. It is
registered for the architecture `StepVLForConditionalGeneration`. The target
checkpoint is `stepfun-ai/Step3-VL-10B` at revision
`5026053b0c2f5dfaa08fc2d149384162c3c8bca1`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `StepVLForConditionalGeneration`, the registered class: config checks, then the build of the model |
| `config.py` | `StepVLTextConfig`, read from `text_config` |
| `model.py` | The decoder, the `lm_head`, the KV cache wiring and the weight loading |

The decoder classes in `model.py` and the config dataclass in `config.py` are
adapted from the Qwen3-ASR text decoder of vLLM Neuron 0.32.0.1.3.0
(`vllm_neuron/model/qwen3_asr/model_bf16.py` and `config.py`), the same dense
Qwen3 stack, without the audio embedding merge.

## Architecture

| Field | Value (Step3-VL-10B) |
|-------|-------|
| Layers | 36 |
| Hidden size | 4096 |
| Intermediate size | 12288 (SwiGLU, `silu`) |
| Attention | GQA, 32 Q heads, 8 KV heads, head_dim 128, full attention |
| QK norm | Per-head RMSNorm on Q and K, before RoPE |
| Bias | None on Q, K, V, O and the MLP |
| RoPE | 1D, theta 1.0e6, no scaling |
| Vocabulary | 151936, separate `lm_head.weight` (not tied) |
| Dtype | BF16 |

The checkpoint holds the whole Step3-VL model in 1,066 tensors: the text
decoder under `model.*` and `lm_head.weight` (399 tensors), the
Perception-Encoder vision encoder under `vision_model.*` (666 tensors) and the
projector `vit_large_projector.weight`. The weight mappings read the 399
tensors of the text decoder and its `lm_head` and nothing else. The tie flag
comes from `text_config` (`tie_word_embeddings: false`), as in vLLM's own
class, which builds the text decoder from `text_config`.

## Kernel paths

- Prefill: all-gather from sequence parallelism, the fused input RMSNorm +
  QKV + QK norm + RoPE kernel (`NF.qkv_proj`), the KV cache write, attention,
  the O projection kernel (`NF.o_proj`) and a reduce-scatter. With segmented
  prefill on (`kv_segment_size` in the metadata), attention is
  `NF.segmented_attention` over the cached context of the earlier chunks and
  the current chunk. Otherwise it is `NF.flash_attention` over the current
  step, which is the whole prompt (see Limits).
- Decode: the fused attention block kernel (`NF.attention_decode`) with the
  input RMSNorm, QKV, the QK norm before RoPE, RoPE, the in-place KV cache
  write and the O projection, then an all-reduce. The model gives the kernel
  the bound 4D cache, the 2D block table and the `[B, S]` write slots.
- MLP: `NF.mlp`. Prefill normalizes on the sequence-parallel shard before the
  gather; decode folds the post-attention RMSNorm and the attention residual
  add into the kernel.
- KV cache writes of the model (prefill) map the write slots through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot (-1)
  writes the null block. The decode kernel skips a padding slot.
- The embedding, the final norm, the `lm_head` and the sampler use the
  shared `vllm_neuron.nn` modules.

## Parallelism

- Tensor parallelism over the Q and KV heads, the MLP intermediate dimension
  and the vocabulary (embedding and `lm_head`).
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- With fewer KV heads than ranks, a group of ranks shares one KV head. The TP
  degree must divide the Q heads, the intermediate size and the vocabulary, and
  must divide the KV heads or be a multiple of them. TP 8 (4 Q heads and 1 KV
  head per rank) is the degree under test.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject a text model
type other than `qwen3`, tied embeddings, `use_sliding_window=True`, a
`layer_types` entry other than `full_attention`, `attention_bias=True`, a
`hidden_act` other than `silu`, a RoPE type other than `default`, a text
config without `rope_theta`, a quantization other than BF16, and a TP
degree that does not fit the heads (see Parallelism). Without segmented
prefill, the prefill attention sees only the tokens of the current step, so
the factory rejects `max_num_batched_tokens` smaller than `max_model_len` in
that case.

The plugin's platform adds an `encoder_neuron_config` to every engine whose
HF config has a `vision_config`, and Model Runner V1 passes it to
`from_configs`. The factory builds the text decoder and does not use it.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Implemented; integration test at TP 8 and LNC 1 on Trn2 (device results pending) |
| One-step prefill (segmented prefill off) | Implemented; integration test (device results pending) and CPU unit tests |
| Segmented prefill | Implemented; CPU unit tests only, untested on a device |
| Batch decode | Implemented; batch-4 integration case (device results pending); CPU: batch 2 |
| Neuron Model Runner V2 (the default for this text model) | Used by the integration test (device results pending); CPU unit test (tiny model, TP 2) |
| Neuron Model Runner V1 | CPU unit test only (tiny model, TP 2, `enforce_eager=True` in CPU mode) |
| Logit accuracy for longer contexts; model length beyond 2048 tokens (up to 65536) | Untested |
| On-device greedy sampling | Used by the integration test (`all_greedy`) |
| Non-greedy on-device sampling | Untested |
| Image input | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
