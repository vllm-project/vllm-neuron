# EmbeddingGemma implementation

| Item | Value |
| --- | --- |
| Registry name | `Gemma3TextModel`; checkpoints without `use_bidirectional_attention` are rejected |
| Attention | Bidirectional GQA, 3 query heads, 1 KV head, head dimension 256, QK-norm |
| Layer types | Five sliding layers, then one full layer; one RoPE theta per type |
| Sliding window | 256 tokens on each side, inclusive |
| Pooling | Mean, two Dense layers, optional truncation, L2 norm (vLLM's pooler, on the host) |
| Dtype | BF16 |
| Tensor parallelism | 1 only |
| Prefix caching, chunked prefill, FP8 KV cache, quantization | Rejected |

## Notes

- **Attention kernel.** `NF.flash_attention` uses its NKI kernel for head
  dimensions up to 128. This model has 256, so attention runs on the PyTorch path.
- **Projection weights.** The runner builds the model on the `meta` device, but
  vLLM loads the Dense weights during construction. `build_pooler` creates them on
  the CPU, where the runner calls the pooler. vLLM only logs a failed projection
  load, so `build_pooler` raises instead.
