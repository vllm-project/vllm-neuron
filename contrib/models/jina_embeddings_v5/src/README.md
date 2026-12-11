# Jina Embeddings v5 Text Nano (EuroBERT encoder) on vLLM Neuron

This directory holds the `JinaEmbeddingsV5Model` implementation for the pooling
runner. The target checkpoint is `jinaai/jina-embeddings-v5-text-nano`
(revision `8a7f00aac812071b69403df470f1038ec85f8925`), base encoder weights
only: the task LoRA adapters of the checkpoint are not applied.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 12, pre-norm encoder layers |
| Hidden size | 768 |
| Intermediate size | 3072 (SiLU gated MLP) |
| Attention | Bidirectional MHA, 12 Q heads, 12 KV heads, head_dim 64, no bias |
| RoPE | Default rotate-half, theta 1,000,000, no scaling |
| Normalization | RMSNorm, eps 1e-5 |
| Vocabulary | 128256, no LM head |
| Pooling | Last token, then L2 normalization |
| Compute dtype | BF16 (`config.json` states float32, the weights are BF16) |

## Files

- `factory.py`: `JinaEmbeddingsV5Model`, the registered class. It validates the
  HF config, requires the pooling runner, and builds the implementation.
- `config.py`: `JinaEmbeddingsV5Config` and `jina_v5_config_from_hf`, which map
  the EuroBERT config fields and reject RoPE scaling.
- `model.py`: the encoder and the pooling model.
- `plugin.py`: the `vllm.general_plugins` entry point that `pyproject.toml`
  installs.

`model.py` adapts the TP-only parts of the RMSNorm, the default RoPE, the
attention constructor and weight loaders, and the SiLU MLP of
`vllm_neuron/model/llama3/model.py`, so that the folder imports no other
model's package.

## Forward path

vLLM Neuron serves a pooling model prefill-only, one prompt per step, padded
to a prefill bucket. The encoder runs:

- the token embedding with sequence parallelism (each rank holds `T/TP`
  tokens);
- for each layer: an all-gather, the fused QKV projection with RoPE
  (`NF.qkv_proj`), the `attention_cte` kernel (`NF.flash_attention`) with
  `causal_mask=False` and key bounds `[0, real_len)` that remove the bucket
  pad tokens, the O projection (`NF.o_proj`) and a reduce-scatter; then the
  MLP (`NF.mlp`) with the same all-gather and reduce-scatter;
- the final norm, and an all-gather of the `[T, H]` hidden states for the
  pooler.

The runner gives each pad token the last real position, so the real length
of the prompt is `max(positions) + 1`. A 1-token input runs the same path
with one real key. The model rejects a step that the runner classifies as
decode, because the encoder has no decode phase.

The encoder never reads or writes the KV cache. The model still reports a KV
spec, because the runner allocates and binds a cache for every model.

## Parallelism

Tensor parallelism shards the heads, the MLP intermediate dimension and the
vocabulary of the embedding. The code requires the head count and the
intermediate size to divide by the TP degree. The tested degree is TP 2 (6 Q
heads, 6 KV heads and 1536 MLP channels per rank). Attention, MLP and
embedding data parallelism and decode context parallelism are rejected.

## Feature status

| Feature | Status |
|---|---|
| Prefill in a padded bucket, inputs of 1 to 12 tokens | Covered by the integration test (1,024-token bucket, TP 2) and the tiny CPU tests (256-token bucket, inputs up to 200 tokens) |
| Longer inputs on device | Untested |
| GQA (fewer KV heads than Q heads) | Covered by the tiny CPU tests only; the checkpoint is MHA |
| Task LoRA adapters | Not applied |

## Unsupported configurations

The factory and the model reject: the generate runner, prefix caching,
chunked prefill with `max_num_batched_tokens < max_model_len`, an FP8 KV
cache, a quantized checkpoint, `is_decoder=True`, attention or MLP bias, an
activation other than SiLU, a RoPE scaling that changes the default
frequencies, and a decode-classified step.
