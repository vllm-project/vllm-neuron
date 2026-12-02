# MiMo (MiMo-7B-RL) on vLLM Neuron

This directory holds the `MiMoForCausalLM` implementation for the native
route (`neuron_native`, the default route of vLLM Neuron 0.32.0.1.3.0). The
target checkpoint is `XiaomiMiMo/MiMo-7B-RL` (`model_type: mimo`). The model
is text only.

## Architecture

MiMo-7B is a Qwen2 decoder stack. The checkpoint's remote `MiMoForCausalLM`
subclasses transformers' `Qwen2ForCausalLM` and adds one multi-token
prediction (MTP) layer under `model.mtp_layers.0`, which its forward does not
call.

| Field | Value |
|-------|-------|
| Layers | 36 |
| Hidden size | 4096 |
| Intermediate size | 11008 (SwiGLU) |
| Attention | GQA, 32 Q heads, 8 KV heads, head_dim 128, full causal attention on every layer (`use_sliding_window` is false) |
| Attention bias | Q, K and V have a bias; the output projection and the MLP have none |
| RoPE | Default RoPE over the full head, theta 640000, no scaling |
| Normalization | RMSNorm (Qwen2 semantics), eps 1e-5, variance in FP32 |
| Vocabulary | 151680 model ids (the tokenizer has 151643 base tokens, 151665 with the added tokens), untied `lm_head` |
| Max position embeddings | 32768 |
| Compute dtype | BF16 (the checkpoint stores BF16) |
| MTP layers | 1 (`num_nextn_predict_layers`), not loaded |

What this folder does for MiMo:

- **QKV bias.** The checkpoint stores separate `q_proj`, `k_proj` and `v_proj`
  weights and biases. `fused_qkv_weight_loader` (from
  `vllm_neuron.utils.weight_loader`) fuses the weights, and
  `model.fused_qkv_bias_loader` fuses the biases into one per-rank
  `[q | k | v]` vector. Prefill passes the bias to `NF.qkv_proj` and decode
  passes it to `NF.attention_decode` (`bias_qkv`), so both add it before RoPE,
  as HF Qwen2 does.
- **MTP layers.** `checkpoint_mappings` maps no `model.mtp_layers.*` tensor,
  so the load skips them. Speculative decoding with the MTP layer is not
  implemented.
- **FP32 residual stream.** The hidden states between the layers stay in
  FP32, and the TP all-reduce and reduce-scatter of each attention and MLP
  output add the BF16 partial sums of the ranks in FP32
  (`_TP_REDUCE_DTYPE`). The norms give BF16 to the kernels, so every matmul
  and attention kernel keeps its BF16 inputs and weights.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory `MiMoForCausalLM` and `MiMoConfig`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |
| `factory.py` | The class registered with vLLM. Validates the config and the engine settings, then builds `model.MiMoForCausalLM`. |
| `config.py` | `MiMoConfig` dataclass parsed from the HF config. It reads `rope_parameters` and `dtype` of transformers 5 through `hoist_rope_parameters` from `vllm_neuron.model.config_utils`. |
| `model.py` | RMSNorm, RoPE, attention, MLP, decoder layer, backbone, LM head, KV spec, the fused QKV bias loader and weight loading. |

The code in `src/` imports only the shared building blocks of vLLM Neuron
(`vllm_neuron.functional`, `vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils`, `vllm_neuron.model.neuron_config`, and the
checkpoint and weight-loader utilities) and vLLM's public APIs. It copies no
plugin module.

## Parallelism

Tensor parallelism shards the query heads, the MLP intermediate dimension and
the vocabulary.

- Every rank holds exactly one KV head, so the TP size must be a multiple of
  the 8 KV heads and must divide the 32 query heads. At TP 8 each rank has 4
  query heads and one KV head. TP 16 and TP 32 keep 2 and 4 copies of each KV
  head. The model raises a `ValueError` for any other TP size, and for a TP
  size that does not split the MLP size or the vocabulary evenly.
- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens,
  so the prefill bucket must be larger than the TP size and divisible by it.
  The model raises a clear error otherwise.
- Without a KV segment size (`max_num_batched_tokens >= max_model_len`, the
  setup of the integration test), prefill attention is `NF.flash_attention`
  over the tokens of the step.
- With a KV segment size (segmented prefill), prefill attention is
  `NF.segmented_attention` over the paged cache, so every chunk after the
  first attends to the K/V of the earlier chunks. The factory refuses a
  `max_num_batched_tokens` below `max_model_len` when segmented prefill is
  off, because such a prefill would ignore the earlier chunks.
- Prefill writes K/V into the paged cache itself. Pad tokens have the slot
  -1, and `paged_slot_indices` from `vllm_neuron.model.kv_cache` sends them to
  the null block.
- Decode uses the fused `NF.attention_decode` kernel with the in-kernel KV
  cache update (`kv_cache_update_idx` as `uint32`), then a TP all-reduce.
- The embedding and the LM head are sharded on the vocabulary dimension.

## Feature status

The rows below say which test covers each path. "Passed" means that the test
passed on vLLM Neuron 0.32.0.1.3.0 on one trn2.48xlarge at TP 8 and LNC 1, in
the run of the validation report in the folder's `README.md`.

| Feature | Status |
|---|---|
| BF16 checkpoint and compute | Passed: integration test (TP 8, LNC 1) and serve smokes |
| TP 8 | Passed: integration test and serve smokes (single node, LNC 1) |
| TP 16, TP 32 | Implemented, not run on device. CPU mode builds the model at these sizes and runs a tiny random-weight model at TP 4 with 2 copies of each KV head. |
| Short prompts at a 2048-token model length | Passed: integration test (prompts of 6 and 11 tokens plus 16 generated tokens, logits against HF) |
| Longer prompts | Logit accuracy untested. One 1,447-token prompt with 512 generated tokens (1,959 positions) completes in the serve long-prompt smoke, which checks the token counts and the finish reason only |
| Model lengths above 2048 (up to 32768) | Implemented, untested |
| Flash-attention prefill (`max_num_batched_tokens >= max_model_len`) | Passed: integration test and serve smokes |
| Segmented (chunked) prefill | Implemented, not run on device. CPU unit tests only (NKI simulator and torch fallbacks) |
| Fused decode attention kernel with QKV bias | Passed: integration test |
| On-device greedy sampling | Passed: integration test (`all_greedy`) |
| Batch 4 decode | Passed: integration test (`[4-2048]`). The serve smoke also sent one request with 3 prompts |
| Prefix caching | Not tested (every run disables it) |
| MTP layers, speculative decoding | Not implemented (the MTP tensors are not loaded) |
| `inputs_embeds` | Not supported, pass `input_ids` |
| `rope_scaling` other than default, sliding window | Rejected by the factory |
| Activations other than SiLU | Rejected by the factory |
| Quantized checkpoints, non-BF16 checkpoints, FP8 KV cache | Rejected by the factory (BF16 only) |
| LoRA, multimodal input, pooling | Not implemented |
| Trn3 | Not tested |

## Tests

The tests are in the folder above this one:

- `test/unit/test_loading.py`: CPU-mode registration contract, config parse,
  factory and engine-setting checks, TP size checks, the weight mapping
  against the checkpoint's tensor names, the fused QKV bias loader, and a
  TP 2 and TP 4 load of a tiny random-weight checkpoint.
- `test/unit/test_components.py`: RoPE and RMSNorm against HF, and the MLP
  and the attention (flash prefill, segmented prefill and decode, at TP 2 and
  TP 4) three-way against HF Qwen2 modules on a tiny random-weight
  checkpoint, plus the padded-prefill KV write (slot -1).
- `test/unit/test_tiny_e2e.py`: the whole vLLM pipeline in CPU mode at TP 2
  on a random-weight tiny MiMo, against HF.
- `test/integration/test_model.py`: serves the model through vLLM on Neuron at
  TP 8 and compares the raw logits with a HuggingFace golden reference. It
  asserts `result.passed` and then the per-prompt FP32 checks
  `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt.

All of them reach this directory through `test/_local_src.py`, which loads it
by file location under the module name `contrib_mimo_src`.
