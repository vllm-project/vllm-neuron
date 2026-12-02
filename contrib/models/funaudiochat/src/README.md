# Fun-Audio-Chat text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of Fun-Audio-Chat: the dense Qwen3 text decoder and its `lm_head`.
It is registered for the architecture `FunAudioChatForConditionalGeneration`.
The target checkpoint is `FunAudioLLM/Fun-Audio-Chat-8B` at revision
`7bf72dc7c705493f817178a0859efff91e9cf73c`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `FunAudioChatForConditionalGeneration`, the registered class: config and engine checks, then the build of the model |
| `config.py` | `FunAudioChatTextConfig`, read from the `text_config` of the nested `config.json` (the `audio_config` is not read) |
| `model.py` | The decoder, the `lm_head`, the KV cache wiring and the weight loading |
| `prefill_attention.py` | `causal_flash_attention`, the prefill attention call with the softmax scale in the kernel (see Numerics) |

The decoder classes in `model.py` and the config dataclass in `config.py` are
adapted from the Qwen3-ASR text decoder of vLLM Neuron 0.32.0.1.3.0
(`vllm_neuron/model/qwen3_asr/model_bf16.py` and `config.py`), which is the
same dense Qwen3 stack. A contrib folder does not import another model's
package, so the folder has its own copy without the audio embedding merge.
`prefill_attention.py` is adapted from `flash_attention` in
`vllm_neuron/functional/attention/attention_cte.py` of the same release, and
covers only the call that this model makes (see Numerics). The folder
otherwise uses the shared building blocks of the plugin
(`vllm_neuron.functional`, `vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils`, `vllm_neuron.model.neuron_config` and the
weight-loading helpers).

## Architecture

| Field | Value (Fun-Audio-Chat-8B) |
|-------|-------|
| Layers | 36 |
| Hidden size | 4096 |
| Intermediate size | 12288 (SwiGLU, `silu`) |
| Attention | GQA, 32 Q heads, 8 KV heads, head_dim 128, full attention |
| QK norm | Per-head RMSNorm on Q and K, before RoPE |
| Bias | None on Q, K, V, O and the MLP |
| RoPE | 1D, theta 5.0e6, no scaling |
| Vocabulary | 151936, separate `lm_head` (`tie_word_embeddings` is not set in `text_config`, so it is False) |
| Dtype | BF16 |

The checkpoint holds the whole Fun-Audio-Chat model in four safetensors
files: `language_model.model.*` (the text decoder),
`language_model.lm_head.weight`, `continuous_audio_tower.*` (the audio
encoder), `audio_tower.*` and `audio_invert_tower.*` (the speech output
path). The weight mappings read the 398 tensors of the text decoder and the
`lm_head`. The audio tensors are not read.

## Kernel paths

- Prefill: all-gather from sequence parallelism, the fused input RMSNorm +
  QKV + QK norm + RoPE kernel (`NF.qkv_proj`), the KV cache write, attention,
  the O projection kernel (`NF.o_proj`) and a reduce-scatter. With segmented
  prefill on (`kv_segment_size` in the metadata), attention is
  `NF.segmented_attention` over the cached context of the earlier chunks and
  the current chunk. Otherwise it is `causal_flash_attention` of
  `prefill_attention.py` (the `attention_cte` kernel) over the current step,
  which is the whole prompt (see Limits).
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

## Numerics

Two steps differ from the Qwen3-ASR decoder that the code is adapted from.
Both keep the BF16 weights, activations and KV cache.

- TP reductions in FP32 (`_tp_reduce` in `model.py`). The O projection and
  the MLP down projection give one BF16 partial sum per rank. The model casts
  the partials to FP32, all-reduces (decode) or reduce-scatters (prefill)
  them, and casts the sum back to BF16 once. A BF16 collective would round
  the running sum at every step, and the HF reference has no such step.
- The softmax scale in the prefill attention kernel
  (`prefill_attention.py`). `NF.flash_attention` multiplies Q by the scale
  (`head_dim ** -0.5`, not a power of two) in BF16 and calls the
  `attention_cte` kernel with scale 1.0, because the kernel needs scale 1.0
  for a sliding window, prefix caching or context parallelism. This model's
  prefill uses none of them, so `causal_flash_attention` gives the scale to
  the kernel, which applies it to the FP32 scores. A copy is needed because
  `NF.flash_attention` has no argument for it; the copy has only the kernel
  call that this model makes, and calls `NF.flash_attention` for the torch
  fallback.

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
without `text_config`, a text model type other than `qwen3`,
`use_sliding_window=True`, `attention_bias=True`, a `hidden_act` other than
`silu`, a RoPE type other than `default`, a quantization other than BF16, an
FP8 KV cache (the model has no KV cache scales), an `encoder_neuron_config`,
and a TP degree that does not fit the heads (see Parallelism). Without
segmented prefill, the prefill attention sees only the tokens of the current
step, so the factory rejects `max_num_batched_tokens` smaller than
`max_model_len` in that case.

The audio path (the audio encoder, the audio placeholder merge and the speech
output path) is not implemented. vLLM Neuron 0.32.0.1.3.0 reads the encoder
budget and the encoder-cache layout of a multimodal model from its own model
list (`vllm_neuron.model.registry.get_models()`, through
`vllm_neuron/utils/mm_utils.py`), which a contrib folder does not change.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Supported; covered by the integration test on vLLM Neuron 0.32.0.1.3.0 (TP 8, LNC 1, `trn2.48xlarge`), both cases PASSED, and by the `vllm serve` smoke |
| One-step prefill (segmented prefill off) | Supported; used by the integration test and the `vllm serve` smokes on the device, up to the 1,447-token long-prompt smoke (token counts only); CPU: `test/unit/test_tiny_model_cpu.py`, `test/unit/test_tiny_e2e.py` |
| Prefill attention with the scale in the kernel | Supported; used by the integration test on the device; CPU: `test/unit/test_prefill_attention.py` and `test/unit/test_tiny_e2e.py` in the NKI simulator |
| Segmented prefill | Supported; CPU only (`test/unit/test_tiny_model_cpu.py`), untested on a device |
| Batch decode | Supported; covered by the batch-4 integration case on the device (`test_model_accuracy[4-2048]`); CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Two short prompts (6 and 11 tokens), model length 2048 | Covered by the integration test on the device |
| Contexts longer than the test prompts; model length beyond 2048 tokens (up to 262144) | Logits untested. The long-prompt serve smoke (1,447 prompt tokens and 512 completion tokens, 1,959 of the 2,048 positions) checks the token counts only. Model lengths beyond 2048 tokens are untested |
| On-device greedy sampling | Used by the integration test and the `vllm serve` smokes (`temperature` 0) |
| Non-greedy on-device sampling | Untested |
| Audio input, speech output | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
