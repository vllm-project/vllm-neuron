# GLM-5.x on vLLM Neuron

This directory holds the native-route implementation of `GlmMoeDsaForCausalLM`
for the converted `zai-org/GLM-5.3` checkpoint (`convert_checkpoint.py`). The
model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 78: 0-2 dense SwiGLU (12288), 75 MoE; the MTP layer is not loaded |
| MoE | 256 routed experts of 2048, top-8, sigmoid + correction-bias routing, x2.5, 1 shared expert |
| Attention | MLA, 64 heads, q_lora 2048, kv_lora 512, qk 192 + 64, v 256 |
| Sparse attention | DSA, top-2048 keys; 21 `"full"` layers run the indexer, the others reuse its selection |
| RoPE | Interleaved, theta 8e6, no scaling (the indexer rotates its first 64 dims) |
| Vocabulary / hidden | 154880 / 6144 |

`model.py` holds the attention (absorbed MLA, the DSA indexer and its top-k,
chunked prefill, the key-only paged cache), the decoder and the LM head;
`moe.py` the routing and the fp8 experts; `config.py` the HF config parsing.

## Parallelism

- Plain TP over the query heads and every MLP's intermediate dim; the MLA
  down-projections and the indexer are replicated.
- The routed experts are TP-sharded on their intermediate dim (no EP): one
  prefill and one decode graph, at the cost of evaluating every expert.
- The prefill DSA selection is split by query across ranks and all-gathered.
- The latent cache is replicated on every rank.

Validated at TP64 (LNC 2) on `trn2.48xlarge`.

## Limits

The factory refuses a checkpoint without `neuron_quantization.format =
fp8_row_experts`, grouped expert routing, a non-sigmoid router, a RoPE type
other than `default`, and non-interleaved RoPE.

## Feature status

| Feature | Status |
|---|---|
| Text generation, fp8 routed experts + bf16 rest | Supported |
| Chunked prefill up to 32K context | Supported |
| On-device greedy sampling | Supported |
| Prefix caching, mixed prefill/decode batches | Not supported |
| MTP / speculative decoding | Not supported |
| Expert parallelism | Not supported |
| Multimodal input | Not applicable |
