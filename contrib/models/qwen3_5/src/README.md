# Qwen3.5 (dense) on vLLM Neuron

This directory holds the Model Runner V2 implementation of the dense Qwen3.5
checkpoints (`Qwen3_5ForConditionalGeneration`, `model_type: qwen3_5`). The
model is served text only.

## Architecture

| Field | Qwen3.5-2B |
|-------|-------|
| Layers | 24: `[linear, linear, linear, full] x 6` |
| Hidden size | 2048, dense SwiGLU MLP 6144 |
| Full attention | GQA, 8 Q heads, 2 KV heads, head_dim 256, sigmoid-gated output, QK norm |
| RoPE | Partial (64 of 256 dims), interleaved mRoPE |
| Linear attention | Gated DeltaNet, 16 key / 16 value heads of 128, conv kernel 4 |
| Norms | Zero-centred RMSNorm (`x * (1 + w)`); gated RMSNorm in DeltaNet |
| Vocabulary | 248320, tied LM head |

## Caches

The factory declares vLLM's hybrid interface, so vLLM plans a hybrid KV cache
and the platform serves the model on Model Runner V2.

- Full-attention layers: paged `(k_cache, v_cache)`, `LayerSpec`.
- DeltaNet layers: `RecurrentLayerSpec` with two states per sequence, the conv
  window `[conv_dim, kernel - 1]` (BF16) and the delta-rule memory
  `[value_heads, head_k_dim, head_v_dim]` (FP32). The layer reads and writes
  them with `vllm_neuron.functional.recurrent_state` from the recurrent
  metadata of each step.

## Kernels

`deltanet.py` uses the GDN kernels of `vllm_neuron.functional.gated_delta_net`:
`gdn_conv1d` (conv + SiLU), `gdn_prefill` (chunked delta rule) and
`gdn_decode` (one step, fused gated norm). The torch references in the same
module run when a kernel rejects the shape (for example on CPU). The 6
attention layers run in torch, because head_dim 256 is above the
flash-attention kernel limit.

## Parallelism

- TP over heads. KV heads are replicated when TP exceeds 2.
- Prefill uses sequence parallelism (all-gather in, reduce-scatter out).

## Feature status

| Feature | Status |
|---------|--------|
| Text generation, greedy and sampled | Supported |
| Chunked prefill (segmented, `kv_segment_size_buckets`) | Supported |
| Batched decode | Supported |
| Prefix caching | Not supported (vLLM disables it for this model) |
| Speculative decoding (MTP) | Not supported; `mtp.*` weights are not loaded |
| Vision input | Not supported |
| MoE checkpoints (`qwen3_5_moe`) | Not supported |
