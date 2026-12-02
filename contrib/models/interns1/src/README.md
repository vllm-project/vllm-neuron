# Intern-S1 text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of Intern-S1: the dense Qwen3 text decoder and the `lm_head`. It is
registered for the architecture `InternS1ForConditionalGeneration`. The target
checkpoint is `internlm/Intern-S1-mini` at revision
`0f25c8f60f4190a18dd6620c94bdccedbebc208d`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `InternS1ForConditionalGeneration`, the registered class: config checks, then the build of the model |
| `config.py` | `InternS1TextConfig`, read from `text_config` |
| `model.py` | The decoder, the `lm_head`, the KV cache wiring and the weight loading |

The decoder classes in `model.py` and the config dataclass in `config.py` are
adapted from the Qwen3-ASR text decoder of vLLM Neuron 0.32.0.1.3.0
(`vllm_neuron/model/qwen3_asr/model_bf16.py` and `config.py`), which is the
same dense Qwen3 stack. A contrib folder does not import another model's
package, so the folder has its own copy without the audio embedding merge.

## Architecture

| Field | Value (Intern-S1-mini) |
|-------|-------|
| Layers | 36 |
| Hidden size | 4096 |
| Intermediate size | 12288 (SwiGLU, `silu`) |
| Attention | GQA, 32 Q heads, 8 KV heads, head_dim 128, full attention |
| QK norm | Per-head RMSNorm on Q and K, before RoPE |
| Bias | None on Q, K, V, O and the MLP |
| RoPE | 1D, theta 1.0e6, no scaling |
| Vocabulary | 153216, separate `lm_head.weight` (not tied) |
| Dtype | BF16 |

The checkpoint holds the whole Intern-S1 model: `model.language_model.*` (the
text decoder), `lm_head.weight`, `model.vision_tower.*` (InternViT-300M) and
`model.multi_modal_projector.*`. The weight mappings read the 399 tensors of
the text decoder and its `lm_head` and nothing else.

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
  head per rank) is the tested degree.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject a text model
type other than `qwen3`, tied embeddings, `use_sliding_window=True`,
`attention_bias=True`, a `hidden_act` other than `silu`, a RoPE type other
than `default`, a quantization other than BF16, an `encoder_neuron_config`,
and a TP degree that does not fit the heads (see Parallelism). Without
segmented prefill, the prefill attention sees only the tokens of the current
step, so the factory rejects `max_num_batched_tokens` smaller than
`max_model_len` in that case.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Supported; the integration test passed on Trn2 at TP 8 and LNC 1 with vLLM Neuron 0.32.0.1.3.0 |
| One-step prefill (segmented prefill off) | Supported; used by the integration test and the serve smoke (one 2,048-token prefill bucket); CPU: `test/unit/test_tiny_model_cpu.py` |
| Segmented prefill | Supported; CPU only (`test/unit/test_tiny_model_cpu.py`), untested on a device |
| Batch decode | Supported; covered by the batch-4 integration case (decode bucket of 4 sequences); the server compiled the same bucket; CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Two short prompts (6 and 11 tokens) with 16 generated tokens, model length 2048 | Covered by the integration test (logit validation) |
| One 1,447-token prompt with 512 generated tokens | Serve smoke only: checks the prompt length, the completion length and the finish reason, not the logits |
| Logit accuracy for longer contexts; model length beyond 2048 tokens (up to 65536) | Untested |
| On-device greedy sampling | Used by the integration test (`all_greedy`) |
| Non-greedy on-device sampling | Untested |
| Image and video input | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
