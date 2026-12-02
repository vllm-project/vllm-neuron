# Fun-ASR-Nano text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of Fun-ASR-Nano: the dense Qwen3 text decoder and its `lm_head`,
which is tied to the token embedding. It is registered for the architecture
`FunASRForConditionalGeneration`. The target checkpoint is
`allendou/Fun-ASR-Nano-2512-vllm` at revision
`e718b36e2578203ec893e9b488239225f8d668e2`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `FunASRForConditionalGeneration`, the registered class: config checks, then the build of the model |
| `config.py` | `FunASRTextConfig`, read from the flat `config.json` (the `audio_encoder_conf` entry is not read) |
| `model.py` | The decoder, the `lm_head`, the KV cache wiring and the weight loading |

The decoder classes in `model.py` and the config dataclass in `config.py` are
adapted from the Qwen3-ASR text decoder of vLLM Neuron 0.32.0.1.3.0
(`vllm_neuron/model/qwen3_asr/model_bf16.py` and `config.py`), which is the
same dense Qwen3 stack. A contrib folder does not import another model's
package, so the folder has its own copy without the audio embedding merge.
The folder uses only the shared building blocks of the plugin
(`vllm_neuron.functional`, `vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils`, `vllm_neuron.model.neuron_config` and the
weight-loading helpers), and copies no plugin helper.

## Architecture

| Field | Value (Fun-ASR-Nano-2512) |
|-------|-------|
| Layers | 28 |
| Hidden size | 1024 |
| Intermediate size | 3072 (SwiGLU, `silu`) |
| Attention | GQA, 16 Q heads, 8 KV heads, head_dim 128, full attention. The Q width (2048) is larger than the hidden size, and the O projection maps 2048 to 1024. |
| QK norm | Per-head RMSNorm on Q and K, before RoPE |
| Bias | None on Q, K, V, O and the MLP |
| RoPE | 1D, theta 1.0e6, no scaling |
| Vocabulary | 151936, `lm_head` tied to the embedding (`tie_word_embeddings` true) |
| Dtype | BF16 |

The checkpoint holds the whole Fun-ASR-Nano model in one `model.safetensors`
file: `llm.model.*` (the text decoder), `llm.lm_head.weight`,
`audio_encoder.*` (the SenseVoice SANM encoder) and `audio_adaptor.*`. The
weight mappings read the 310 tensors of the text decoder. The `lm_head`
reads `llm.model.embed_tokens.weight`, as HuggingFace transformers does for a
tied head; at the pinned revision `llm.lm_head.weight` holds the same values.
The audio tensors are not read.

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

## Parallelism

- Tensor parallelism over the Q and KV heads, the MLP intermediate dimension
  and the vocabulary (embedding and `lm_head`).
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- With fewer KV heads than ranks, a group of ranks shares one KV head. The TP
  degree must divide the Q heads, the intermediate size and the vocabulary, and
  must divide the KV heads or be a multiple of them. TP 8 (2 Q heads and 1 KV
  head per rank) is the tested degree.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject a model type
other than `qwen3`, `use_sliding_window=True`, `attention_bias=True`, a
`hidden_act` other than `silu`, a RoPE type other than `default`, a
quantization other than BF16, an `encoder_neuron_config`, and a TP degree that
does not fit the heads (see Parallelism). Without segmented prefill, the
prefill attention sees only the tokens of the current step, so the factory
rejects `max_num_batched_tokens` smaller than `max_model_len` in that case.

The audio path (the SenseVoice encoder, the adaptor and the audio placeholder
merge) is not implemented. vLLM Neuron 0.32.0.1.3.0 reads the encoder budget
and the encoder-cache layout of a model through its own model list
(`vllm_neuron/model/registry.py`), which a contrib folder does not change.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Supported; device results pending (TP 8, LNC 1) |
| One-step prefill (segmented prefill off) | Supported; used by the integration test, device results pending; CPU: `test/unit/test_tiny_model_cpu.py` |
| Segmented prefill | Supported; CPU only (`test/unit/test_tiny_model_cpu.py`), untested on a device |
| Batch decode | Supported; covered by the batch-4 integration case, device results pending; CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Two short prompts, model length 2048 | Covered by the integration test, device results pending |
| Contexts longer than the test prompts; model length beyond 2048 tokens (up to 40960) | Untested |
| On-device greedy sampling | Used by the integration test |
| Non-greedy on-device sampling | Untested |
| Audio input, `/v1/audio/transcriptions` | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
