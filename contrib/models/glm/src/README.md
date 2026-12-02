# GLM-4 (glm-4-9b-chat-hf) on vLLM Neuron

This directory holds the `GlmForCausalLM` implementation for the native
route (`neuron_native`, the default route of vLLM Neuron 0.32.0.1.3.0). The
target checkpoint is `zai-org/glm-4-9b-chat-hf`, the transformers-format
release of GLM-4-9B-Chat (`model_type: glm`). The model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 40 |
| Hidden size | 4096 |
| Intermediate size | 13696 (SwiGLU) |
| Attention | GQA, 32 Q heads, 2 KV heads, head_dim 128 |
| Attention bias | Q, K and V have a bias; the output projection has none |
| RoPE | Partial: the first 64 of 128 head dims, interleaved pairs, theta 10000, no scaling |
| Normalization | RMSNorm, eps 1.5625e-7, variance in FP32 |
| Vocabulary | 151552 model ids (the tokenizer has 151343), untied `lm_head` |
| Max position embeddings | 131072 |
| Compute dtype | BF16 (the checkpoint stores BF16) |

GLM differs from Llama in three places, and all three are handled in this
folder:

- **QKV bias.** The checkpoint stores separate `q_proj`, `k_proj` and `v_proj`
  weights and biases. `weight_loaders.glm_fused_qkv_loader` fuses them into one
  `qkv_proj_weight` (`[hidden, q + 2 * kv]`) and one `qkv_proj_bias`
  (`[1, q + 2 * kv]`) per rank. Prefill passes the bias to `NF.qkv_proj` and
  decode passes it to `NF.attention_decode` (`bias_qkv`), so both add it before
  RoPE, as HF GLM does.
- **Partial interleaved RoPE.** HF GLM rotates the pairs `(2i, 2i+1)` of the
  first `head_dim * partial_rotary_factor` dims of each head and passes the
  rest through. The Neuron kernels use the contiguous ("rotate half") layout
  over the full head. The loader permutes the rows of each Q and K head (weight
  and bias) at load time, so that source dim `2i` lands at `i` and `2i+1` at
  `i + head_dim / 2`; the pass-through dims fill the remaining positions.
  `GlmRotaryEmbedding` gives those positions a zero frequency (cos 1, sin 0).
  The same permutation applies to Q and K, so every Q.K product is unchanged.
  The KV cache holds K in the permuted layout.
- **Fused gate/up.** The checkpoint stores `mlp.gate_up_proj.weight` as one
  `[2 * intermediate, hidden]` tensor (gate rows first). The loaders split it
  into the separate gate and up parameters of `NF.mlp`.

`GlmRotaryEmbedding` computes cos/sin inside the compiled graph with
out-of-place operations only, and `test_glm_rotary_graph_has_no_in_place_write`
keeps in-place writes out of that graph.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory `GlmForCausalLM` and `GlmConfig`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |
| `factory.py` | The class registered with vLLM. Validates the config, then builds `model.GlmForCausalLM`. |
| `config.py` | `GlmConfig` dataclass parsed from the HF config. It reads `rope_parameters` and `dtype` of transformers 5 through `hoist_rope_parameters` from `vllm_neuron.model.config_utils`. |
| `model.py` | RMSNorm, RoPE, attention, MLP, decoder layer, backbone, LM head, KV spec, weight loading, and the tensor parallel size check. |
| `weight_loaders.py` | The RoPE row permutation, the fused QKV loader and the gate/up loader. |

The code in `src/` imports only the shared building blocks of vLLM Neuron
(`vllm_neuron.functional`, `vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils`, `vllm_neuron.model.neuron_config`, and the
checkpoint and weight-loader utilities) and vLLM's public APIs. It copies no
plugin module.

## Parallelism

Tensor parallelism shards the query heads, the MLP intermediate dimension and
the vocabulary.

- With TP >= 2 every rank holds one KV head. At TP 8 each rank has 4 query
  heads, and each of the 2 KV heads is replicated on 4 ranks.
- `model.check_tensor_parallel_size` stops the build when the TP size does not
  split the query heads, the KV heads, the MLP size or the vocabulary evenly.
  For this checkpoint it accepts TP 1, 2, 4, 8, 16 and 32.
- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens,
  so the prefill bucket must be larger than TP and divisible by it. The model
  raises a clear error otherwise.
- Prefill attention is `NF.segmented_attention` over the paged cache when the
  runner gives a KV segment size (segmented prefill: `max_num_batched_tokens`
  is a supported segment size below `max_model_len`). Every chunk after the
  first then attends to the K/V of the earlier chunks. Unused block columns
  (-1) of the block table point at the row's first block, so the kernel never
  reads a stale tile.
- Without a KV segment size (`max_num_batched_tokens >= max_model_len`),
  prefill attention is `NF.flash_attention` over the tokens of the step only.
  The default (V2) model runner of vLLM Neuron 0.32.0.1.3.0 raises a
  `RuntimeError` for a prefill step that has cached tokens and no KV segment
  size, so this path never drops cached context silently.
- Prefill writes K/V into the paged cache itself. Pad tokens have the slot -1,
  and `paged_slot_indices` from `vllm_neuron.model.kv_cache` sends them to the
  null block.
- Decode uses the fused `NF.attention_decode` kernel with the in-kernel KV
  cache update (`kv_cache_update_idx` as `uint32`), then a TP all-reduce.
- The embedding and the LM head are sharded on the vocabulary dimension.

## Feature status

The rows below say which test covers each path. Every row that names the
integration test or the serve smoke ran and passed on vLLM Neuron
0.32.0.1.3.0, on one trn2.48xlarge at TP 8 and LNC 1; the validation report in
the folder's `README.md` has the numbers.

| Feature | Status |
|---|---|
| BF16 checkpoint and compute | Integration test (TP 8, LNC 1): passed |
| TP 8 | Integration test (single node, LNC 1): passed |
| Other TP sizes | Implemented, not run on device. CPU mode runs a tiny random-weight model at TP 4, and the TP size check accepts 1, 2, 4, 8, 16 and 32. |
| Segmented (chunked) prefill, 1024-token chunks | Integration test: each prompt prefills in one chunk (passed). A prefill of more than one chunk ran only in the long-prompt serve smoke of the validation report: a 1,457-token prompt in two chunks, 512 completion tokens; the request completed, with no logit check |
| Short prompts at a 2048-token model length | Integration test (prompts of 8 and 13 tokens plus 16 generated tokens): passed |
| Longer prompts, model lengths above 2048 (up to 131072) | Implemented. Logits untested beyond the short prompts; no device run goes past 1,969 positions (the long-prompt serve smoke) |
| Flash-attention prefill (`max_num_batched_tokens >= max_model_len`) | Implemented, not run on device |
| Fused decode attention kernel with QKV bias | Integration test: passed |
| On-device greedy sampling | Integration test: passed |
| Batch 4 decode | Integration test (`[4-2048]`): passed |
| Prefix caching | Not tested (every test disables it) |
| `inputs_embeds` | Not supported, pass `input_ids` |
| `rope_scaling` other than default | Rejected by the factory |
| Activations other than SiLU | Rejected by the factory |
| Quantized checkpoints, FP32 checkpoints | Rejected by the factory (BF16 only) |
| Speculative decoding | Code path present (`rejection_sampler`), not tested |
| LoRA, multimodal input, pooling | Not implemented |
| Trn3 | Not tested |

## Tests

The tests are in the folder above this one:

- `test/unit/test_glm_cpu.py`: CPU-mode registration contract, the
  `pyproject.toml` entry point, config parse, factory and TP size checks,
  RoPE / RMSNorm against HF, the TP 8 loaders, the weight mapping against the
  checkpoint index, the padded-prefill KV paths, and (with the full
  checkpoint) a 40-layer TP 8 CPU load with prefill logits compared three-way
  against HF.
- `test/unit/test_tiny_glm_e2e.py`: the whole vLLM pipeline in CPU mode at
  TP 4 on a random-weight tiny GLM, against HF.
- `test/integration/test_model.py`: serves the model through vLLM on Neuron at
  TP 8 and compares the raw logits with a HuggingFace golden reference.

All of them reach this directory through `test/_local_src.py`, which loads it
by file location under the module name `contrib_glm_src`.
