# Isaac text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of Isaac: the dense Qwen3 text decoder and the `lm_head`. It is
registered for the architecture `IsaacForConditionalGeneration`. The target
checkpoint is `PerceptronAI/Isaac-0.2-2B-Preview` at revision
`938e8b6db01f37fe4c13ff240e14151085923ca0`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `IsaacForConditionalGeneration`, the registered class: config and engine checks, then the build of the model |
| `config.py` | `IsaacTextConfig`, read from `text_config` |
| `model.py` | The decoder, the `lm_head`, the KV cache wiring and the weight loading |

The decoder classes in `model.py` are adapted from the Qwen3-VL text decoder
of vLLM Neuron 0.32.0.1.3.0 (`vllm_neuron/model/qwen3_vl/model_bf16.py` and
`vllm_neuron/model/qwen3_vl/model_common.py`), which is the same dense Qwen3
stack. A contrib folder does not import another model's package, so the
folder has its own copy without the vision tower, the multimodal embedding
merge and the M-RoPE frequency interleave.

## Architecture

| Field | Value (Isaac-0.2-2B-Preview) |
|-------|-------|
| Layers | 28 |
| Hidden size | 2048 |
| Intermediate size | 6144 (SwiGLU, `silu`) |
| Attention | GQA, 16 Q heads, 8 KV heads, head_dim 128, full attention |
| QK norm | Per-head RMSNorm on Q and K, before RoPE |
| Bias | None on Q, K, V, O and the MLP |
| RoPE | M-RoPE in the checkpoint, theta 1.0e6, no scaling; 1D RoPE for text input (see below) |
| Vocabulary | 151936, separate `lm_head.weight` (not tied) |
| Checkpoint dtype | FP32 |
| Compute dtype | BF16 (the load casts the FP32 tensors) |

Isaac places each token with an M-RoPE position (temporal, height, width). A
text token has the same position on the three axes, so for text input the
M-RoPE angles are the 1D RoPE angles of the sequence position, and the model
computes them from `positions`. The checkpoint config has no M-RoPE section,
so vLLM serves the model with 1D positions.

The checkpoint holds the whole Isaac model: `model.text_model.*` (the text
decoder), `lm_head.weight`, `model.vision_embedding.0.*` (the SigLIP2 vision
tower) and `model.vision_embedding.1` and `.3` (the projector). The weight
mappings read the 311 tensors of the text decoder and its `lm_head` and
nothing else.

## Kernel paths

- Prefill: all-gather from sequence parallelism, the fused QKV + QK norm +
  RoPE kernel (`NF.qkv_proj`), the KV cache write, attention, the O
  projection kernel (`NF.o_proj`) and a reduce-scatter. With segmented
  prefill on (`kv_segment_size` in the metadata), attention is
  `NF.segmented_attention` over the cached context of the earlier chunks and
  the current chunk. Otherwise it is `NF.flash_attention` over the current
  step, which is the whole prompt (see Limits).
- Decode: the fused attention block kernel (`NF.attention_decode`) with QKV,
  the QK norm before RoPE, RoPE, the in-place KV cache write and the O
  projection, then an all-reduce. The model gives the kernel the bound 4D
  cache, the 2D block table and the `[B, S]` write slots.
- MLP: `NF.mlp`, with an all-gather and a reduce-scatter in prefill and an
  all-reduce in decode.
- The input and post-attention RMSNorms run in the decoder layer.
- KV cache writes of the model (prefill) map the write slots through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot (-1)
  writes the null block.
- The embedding, the `lm_head` and the sampler use the shared
  `vllm_neuron.nn` modules.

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
rather than loading it and producing wrong output. They reject a text model
type other than `qwen3`, tied embeddings, a sliding window,
`attention_bias=True`, a `hidden_act` other than `silu`, a RoPE type other
than `default` or RoPE scaling, a quantization other than BF16, an engine
dtype other than BF16, and a TP degree that does not fit the heads (see
Parallelism). Without segmented prefill, the prefill attention sees only the
tokens of the current step, so the factory rejects `max_num_batched_tokens`
smaller than `max_model_len` in that case.

The Neuron platform makes an `encoder_neuron_config` for every checkpoint
config with a `vision_config`, and Isaac's has one. The factory does not use
it: the model builds no vision tower.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Supported; logit validation on Trn2 at TP 8, LNC 1 (`test_model_accuracy[1-2048]` and `[4-2048]`, vLLM Neuron 0.32.0.1.3.0); `vllm serve` with three short prompts and one 1,447-token prompt |
| One-step prefill (segmented prefill off) | Supported; covered by the integration test on Trn2 (prompts of 6 and 11 tokens); the serve smoke prefills prompts of up to 1,447 tokens in one step; CPU: `test/unit/test_tiny_model_cpu.py`, `test/unit/test_tiny_engine_cpu.py` |
| Segmented prefill | Supported; CPU only (`test/unit/test_tiny_model_cpu.py`), untested on a device |
| Batch decode | Supported; covered by `test_model_accuracy[4-2048]` on Trn2 (batch 4); CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Two short prompts, model length 2048 | Covered by the integration test on Trn2 (TP 8, LNC 1) |
| Contexts longer than the test prompts; model length beyond 2048 tokens (up to 40960) | Untested by the logit test; the serve long-prompt smoke runs one 1,447-token prompt and checks only the token counts |
| On-device greedy sampling | Used by the integration test |
| Non-greedy on-device sampling | Untested |
| Image input | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
