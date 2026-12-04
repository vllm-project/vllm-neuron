# MOSS-Audio text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of MOSS-Audio: the dense Qwen3 text decoder and its `lm_head`. It is
registered for the architecture `MossAudioModel`. The target checkpoint is
`OpenMOSS-Team/MOSS-Audio-4B-Instruct` at revision
`3d06de33e750be89cf13630274d90fcee81d128f`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `MossAudioModel`, the registered class: config and engine checks, then the build of the model |
| `config.py` | `MossAudioTextConfig`, read from the `language_config` of the nested `config.json`, with `tie_word_embeddings` and the dtype from the top level (the `audio_config` is not read) |
| `model.py` | The decoder, the `lm_head`, the KV cache wiring and the weight loading |

The decoder classes in `model.py` and the config dataclass in `config.py` are
adapted from the Qwen3-ASR text decoder of vLLM Neuron 0.32.0.1.3.0
(`vllm_neuron/model/qwen3_asr/model_bf16.py` and `config.py`), the same dense
Qwen3 stack, without the audio embedding merge. Everything else comes from the
shared building blocks of the plugin (`vllm_neuron.functional`,
`vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils`, `vllm_neuron.model.neuron_config` and the
weight-loading helpers).

## Architecture

| Field | Value (MOSS-Audio-4B-Instruct) |
|-------|-------|
| Layers | 36 |
| Hidden size | 2560 |
| Intermediate size | 9728 (SwiGLU, `silu`) |
| Attention | GQA, 32 Q heads, 8 KV heads, head_dim 128, full attention |
| QK norm | Per-head RMSNorm on Q and K, before RoPE |
| Bias | None on Q, K, V, O and the MLP |
| RoPE | 1D, theta 1.0e6, no scaling |
| Vocabulary | 151936, separate `lm_head` (the top-level `tie_word_embeddings` is false) |
| Dtype | BF16 (the top-level `dtype`) |

The checkpoint holds the whole MOSS-Audio model in three safetensors files:
`language_model.*` (the text decoder), `lm_head.weight`, `audio_encoder.*`
(the Whisper-style audio encoder), `audio_adapter.*` and
`deepstack_audio_merger_list.*` (the DeepStack mergers, whose output the full
model adds to the hidden states after the first 3 decoder layers at the audio
positions). The weight mappings read the 399 tensors of the text decoder and
the `lm_head`. The audio tensors are not read. For a text prompt the
DeepStack levels are zero, so the full model and this decoder compute the same
logits.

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
  writes the null block. On decode, the model gives the write slots of the
  step to `NF.attention_decode`, which writes the cache in place.
- The embedding, the final norm, the `lm_head` and the sampler use the
  shared `vllm_neuron.nn` modules.
- Compiler arguments: `compiler_args_for` compiles the decode graph at `-O3`
  when the caller sets no optimization level, as the Qwen3-ASR decoder of
  vLLM Neuron does. The other graphs keep the base arguments.

## Parallelism

- Tensor parallelism over the Q and KV heads, the MLP intermediate dimension
  and the vocabulary (embedding and `lm_head`).
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- With fewer KV heads than ranks, a group of ranks shares one KV head. The TP
  degree must divide the Q heads, the intermediate size and the vocabulary, and
  must divide the KV heads or be a multiple of them. TP 8 (4 Q heads and 1 KV
  head per rank) is the tested degree.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject a config
without `language_config`, a text model type other than `qwen3`,
`use_sliding_window=True`, `attention_bias=True`, a `hidden_act` other than
`silu`, a RoPE type other than `default`, a quantization other than BF16, an
FP8 KV cache (the model has no KV cache scales), an `encoder_neuron_config`,
and a TP degree that does not fit the heads (see Parallelism). Without
segmented prefill, the prefill attention sees only the tokens of the current
step, so the factory rejects `max_num_batched_tokens` smaller than
`max_model_len` in that case.

The audio path (the audio encoder, the adapter, the audio placeholder merge
and the DeepStack injection) is not implemented. vLLM Neuron 0.32.0.1.3.0
sizes each row of its on-device encoder cache from `vision_config` or, for a
model without one, as the text hidden size (`create_encoder_cache_blocks` in
`vllm_neuron/vllm/worker/encoder_cache_blocks.py`). A MOSS-Audio row holds the
adapter output and the 3 DeepStack levels (4 × 2560 values), and a contrib
folder cannot change that width. The plugin also reads the encoder budget of
a multimodal model from its own model list
(`vllm_neuron.model.registry.get_models()`, through
`vllm_neuron/utils/mm_utils.py`).

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Implemented; `test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` passed at TP 8, LNC 1 on a `trn2.48xlarge` with vLLM Neuron 0.32.0.1.3.0 |
| One-step prefill (segmented prefill off) | Implemented; integration test (prompts of 6 and 11 tokens) and the long-prompt serve smoke (1,447 tokens, no reference check); CPU: `test/unit/test_tiny_model_cpu.py`, `test/unit/test_tiny_e2e.py` |
| Segmented prefill | Implemented; CPU only (`test/unit/test_tiny_model_cpu.py`), untested on a device |
| Batch decode | Implemented; batch-4 integration case `test_model_accuracy[4-2048]` passed; CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Contexts beyond the two short test prompts (27 positions) | Logit accuracy untested; the long-prompt serve smoke reaches 1,959 of the 2,048 positions with no reference check |
| Model length beyond 2048 tokens (up to 40960) | Untested |
| On-device greedy sampling | Integration test (`all_greedy`), both cases passed |
| Non-greedy on-device sampling | Untested |
| Audio input | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
