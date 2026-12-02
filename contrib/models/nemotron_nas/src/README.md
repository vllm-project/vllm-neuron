# Nemotron-NAS (`DeciLMForCausalLM`) on vLLM Neuron

This directory holds the `DeciLMForCausalLM` implementation for the native
route (`neuron_native`, the default route of vLLM Neuron 0.32.0.1.3.0). The
target checkpoint is `nvidia/Llama-3_3-Nemotron-Super-49B-v1`
(`model_type: nemotron-nas`), a BF16 text decoder derived from
Llama-3.3-70B-Instruct. A neural architecture search gives each layer its own
attention and MLP geometry. The model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 80 |
| Hidden size | 8192 |
| Attention layers | 49: GQA with 64 Q heads and 8 KV heads (`n_heads_in_group` 8), head_dim 128 |
| No-op attention layers | 31: layers 6, 7, 11, 42-51 and 53-70 have no attention block and no `input_layernorm` |
| MLP | SwiGLU on every layer, width per layer: 2816, 5632, 7168, 14336, 17920 or 28672 |
| Bias | None |
| RoPE | theta 500000, Llama-3 scaling (factor 8, low/high frequency factors 1 and 4, original length 8192) |
| Normalization | RMSNorm, eps 1e-5, variance in FP32 |
| Vocabulary | 128256 ids, untied `lm_head` |
| Max position embeddings | 131072 |
| Compute dtype | BF16 (the checkpoint stores BF16) |

The per-layer geometry comes from `block_configs` in `config.json`. The
top-level `num_key_value_heads` and `intermediate_size` are `None`.
`config.py` derives the KV head count of a layer as `num_attention_heads //
n_heads_in_group` and the MLP width with the formula of the checkpoint's
modeling code: `int(2 * ffn_mult * hidden_size / 3)`, rounded up to a
multiple of 256.

Nemotron-NAS differs from Llama-3 in three places, and all three are handled
in this folder:

- **No-op attention layers.** A layer with `attention.no_op` computes
  `x + MLP(RMSNorm(x))` only. It has no `self_attn` and no
  `input_layernorm`, the checkpoint has no tensors for them, and the load
  stops if it finds one.
- **KV cache for attention layers only.** `get_kv_spec` declares one cache for
  each of the 49 attention layers. A no-op layer has no cache.
- **Per-layer MLP width.** Each layer shards its own MLP width across the
  tensor parallel ranks.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory `DeciLMForCausalLM` and `NemotronNasConfig`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |
| `factory.py` | The class registered with vLLM. Validates the HF config and the engine settings, then builds `model.NemotronNasForCausalLM`. |
| `config.py` | `NemotronNasConfig` dataclass parsed from the HF config, with the per-layer geometry of `block_configs`. It reads the RoPE settings of transformers 4 and 5 configs through `hoist_rope_parameters` from `vllm_neuron.model.config_utils`. |
| `model.py` | RMSNorm, RoPE, attention, MLP, decoder layer, backbone, LM head, KV spec and weight loading. |

The code in `src/` imports only the shared building blocks of vLLM Neuron
(`vllm_neuron.functional`, `vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils`, `vllm_neuron.model.neuron_config`, and the
checkpoint and weight-loader utilities) and vLLM's public APIs. It copies no
plugin module. `model.py` follows the structure of the BF16 Llama model in
`vllm_neuron/model/llama3/model.py` and does not import it.

## Parallelism

Tensor parallelism shards the query heads, the MLP width of each layer and the
vocabulary.

- Every rank holds one KV head of each attention layer, so the TP size must be
  a multiple of 8, the KV head count. At TP 8 each rank has 8 query heads and
  one KV head. At TP 16, 32 or 64 each KV head is replicated on 2, 4 or 8
  ranks.
- The model stops the build when the TP size does not split the query heads,
  the KV heads, the MLP width of a layer or the vocabulary as above. For this
  checkpoint it accepts TP 8, 16, 32 and 64.
- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens
  between the blocks, and the attention and the MLP all-gather and
  reduce-scatter around them. The prefill MLP sums its TP partial results in
  FP32 and rounds the sum to BF16 once, as one unsharded BF16 matmul does; the
  weights, the activations and the result stay BF16.
- Without a KV segment size (`max_num_batched_tokens >= max_model_len`, the
  tested setup), prefill attention is `NF.flash_attention` over the tokens of
  the step. The factory refuses `max_num_batched_tokens < max_model_len`
  unless `kv_segment_size_buckets` is set, because a prompt would then prefill
  in more than one step and a later step would not see the earlier ones.
- With a KV segment size (segmented prefill), prefill attention is
  `NF.segmented_attention` over the paged cache, so every chunk after the first
  attends to the K/V of the earlier chunks.
- Prefill writes K/V into the paged cache itself. Pad tokens have the slot -1,
  and `paged_slot_indices` from `vllm_neuron.model.kv_cache` sends them to the
  null block.
- Decode uses the fused `NF.attention_decode` kernel with the in-kernel KV
  cache update (`kv_cache_update_idx` as `uint32`), then a TP all-reduce.
- The embedding and the LM head are sharded on the vocabulary dimension.

## Feature status

The rows below say which runs cover each path. "Passed" means the run passed
on vLLM Neuron 0.32.0.1.3.0 on one `trn2.48xlarge` at TP 8 and LNC 2; the
validation report in the folder's `README.md` has the numbers.

| Feature | Status |
|---|---|
| BF16 checkpoint and compute | Passed the integration test (`[1-2048]`, `[4-2048]`) and the serve smoke at TP 8, LNC 2 |
| TP 8 | Passed the integration test and the serve smoke (single node, LNC 2). The workers log 11.61 GiB of weights per rank in 24 GiB of HBM per logical NeuronCore. |
| Other TP sizes (16, 32, 64) | Implemented, not run on device. CPU mode builds them on the meta device and runs a tiny random-weight model at TP 2 and TP 4. |
| No-op attention layers, per-layer MLP width | Passed the integration test and the serve smoke (the checkpoint has both) |
| Flash-attention prefill in one step, 2048-token bucket | Passed the integration test (prompts of 7 and 12 tokens). The serve smoke prefilled its prompts of 5 to 15 tokens and one 1,454-token prompt in one step, with no logit check. |
| Short prompts at a 2048-token model length | Passed the integration test (two short prompts plus 16 generated tokens each) |
| Llama-3 RoPE scaling | Passed the integration test (the scaled frequencies apply at every position; the logit test covers prompts of 7 and 12 tokens plus 16 generated tokens). The CPU RoPE test checks the scaled tables against the reference formula. |
| Longer prompts, model lengths above 2048 (up to 131072) | Logit accuracy untested. The serve smoke ran one 1,454-token prompt with 512 generated tokens (to position 1,966 of 2,048) and checked only the token counts and the finish reason. Model lengths above 2048 are untested. |
| Segmented (chunked) prefill | Implemented, not run on device. CPU mode runs it on a tiny random-weight model at TP 2. |
| Fused decode attention kernel | Passed the integration test at batch 1 and batch 4; ran in the serve smoke |
| On-device greedy sampling | Passed the integration test (`all_greedy`). The serve smoke sent `temperature` 0 requests. Other sampling settings are untested. |
| Batch 4 decode | Passed the integration test (`[4-2048]`, the same prompt in all 4 rows). The serve smoke sent one request with 3 different prompts, with no reference check. Batches of different prompts are untested for accuracy. |
| Prefix caching | Not tested (every test disables it) |
| `inputs_embeds` | Not supported, pass `input_ids` |
| `rope_type` other than `default` and `llama3` | Rejected by the factory |
| Activations other than SiLU, attention or MLP bias | Rejected by the config |
| Linear-replacement attention or MLP, no-op MLP, sliding window, sink tokens, sparsity | Rejected by the config |
| Quantized checkpoints, non-BF16 checkpoints, FP8 KV cache | Rejected by the factory (BF16 only) |
| Speculative decoding | Code path present (`rejection_sampler`), not tested |
| LoRA, pipeline parallelism, multimodal input, pooling | Not implemented |
| Trn3 | Not tested |

## Tests

The tests are in the folder above this one:

- `test/unit/test_loading.py`: CPU-mode registration contract, the
  `pyproject.toml` entry point, config parse, factory and TP size checks, the
  meta-device build at TP 8 to 64, the weight mapping against the checkpoint
  index, and a tiny-checkpoint load at TP 2 and TP 4.
- `test/unit/test_components.py`: RoPE against the reference formula, the
  padded-prefill KV write, and a tiny random-weight model at TP 2 and TP 4
  (single-step and segmented prefill, then decode) compared three-way with
  the torch reference in `test/decilm_reference.py`.
- `test/integration/test_model.py`: serves the model through vLLM on Neuron at
  TP 8 and LNC 2 and compares the raw logits with the golden reference.

All of them reach this directory through `test/_local_src.py`, which loads it
by file location under the module name `contrib_nemotron_nas_src`.
