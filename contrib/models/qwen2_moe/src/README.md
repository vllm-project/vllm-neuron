# Qwen2-MoE (Qwen1.5-MoE-A2.7B) on vLLM Neuron

This directory holds the `Qwen2MoeForCausalLM` implementation for the native
route (`neuron_native`, the default route of vLLM Neuron 0.32.0.1.3.0). The
target checkpoint is `Qwen/Qwen1.5-MoE-A2.7B` (`model_type: qwen2_moe`). The
model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 24, each with attention and a sparse MoE block |
| Hidden size | 2048 |
| Attention | MHA, 16 Q heads, 16 KV heads, head_dim 128 |
| Attention bias | Q, K and V have a bias; the output projection has none |
| RoPE | Full head, theta 1,000,000, no scaling |
| Routed experts | 60 SwiGLU experts, intermediate size 1408 |
| Router | Softmax over all 60 experts, then top-4; the top-4 weights are not renormalized (`norm_topk_prob: false`) |
| Shared expert | One SwiGLU expert, intermediate size 5632, scaled by `sigmoid(shared_expert_gate(x))` |
| Normalization | RMSNorm, eps 1e-6 |
| Vocabulary | 151936 model ids (the tokenizer has 151643 base tokens), untied `lm_head` |
| Max position embeddings | 8192 |
| Sliding window | Off (`use_sliding_window: false`) |
| Compute dtype | BF16 (the checkpoint stores BF16) |

The output of each MoE block is

```text
sum_k(p_k * expert_k(x)) + sigmoid(shared_expert_gate(x)) * shared_expert(x)
```

where `p_k` are the top-4 softmax probabilities, as in HF
`Qwen2MoeSparseMoeBlock`.

## Kernel paths (TP 8 on Trn2)

- **Prefill.** `NF.qkv_proj` (QKV bias and RoPE), then `NF.flash_attention`
  over the tokens of the step, or `NF.segmented_attention` over the paged
  cache when the runner gives a KV segment size, then `NF.o_proj`. The MoE
  block runs the router and the shared-expert gate of `router.py` on the
  sequence-parallel shard, `NF.build_blockwise_mapping` and `NF.moe_cte` for
  the routed experts, and `NF.mlp` for the shared expert.
- **Decode.** `NF.attention_decode` (QKV bias, RoPE, attention and output
  projection in one kernel), then `NF.moe_block_tkg` (the norm, the router and
  the routed experts in one kernel) plus the shared expert (`NF.mlp`) with the
  gate of `router.py`. At a decode batch of `T` tokens the block loads only
  the selected experts while `T * 4 / 60 < 1`, which holds for every decode
  batch of the tested setup (1 and 4).

The BF16 kernels of `NF.moe_cte` and `NF.moe_block_tkg` need two cores, so
the tested setup runs at LNC 2. At LNC 1 the plugin runs a PyTorch fallback
for both (it logs an `[lnc1-fallback]` warning); that setup is untested.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory `Qwen2MoeForCausalLM` and `Qwen2MoeConfig`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |
| `factory.py` | The class registered with vLLM. Validates the config, the tensor parallel size and the prefill chunking, then builds `model.Qwen2MoeForCausalLM`. |
| `config.py` | `Qwen2MoeConfig` dataclass parsed from the HF config. It reads `rope_parameters` and `dtype` of transformers 5 through `hoist_rope_parameters` from `vllm_neuron.model.config_utils`. |
| `model.py` | RMSNorm, RoPE, attention, the sparse MoE block, decoder layer, backbone, LM head, KV spec and weight loading. |
| `router.py` | The activation-first router (linear, activation over all experts, top-k, optional L1 renormalization, scatter), adapted from `vllm_neuron/functional/moe/router.py` of vLLM Neuron 0.32.0.1.3.0. |
| `weight_loaders.py` | The fused QKV-bias loader, adapted from `vllm_neuron/model/gpt_oss/weight_loaders_bf16.py` of vLLM Neuron 0.32.0.1.3.0, and the loaders that stack the per-expert tensors. |

`router.py` copies part of a shared module, for this reason: at 0.32.0.1.3.0,
`NF.router` always renormalizes the top-k values of the activation-first
order, and its `router_topk` kernel path is turned off for every order.
Qwen1.5-MoE-A2.7B must not renormalize. The copy keeps only the
activation-first order, adds a `normalize_topk` switch, and calls the
`router_topk` NKI kernel with `router_pre_norm=True` and
`norm_topk_prob=normalize_topk` where the kernel limits allow, with a PyTorch
path of the same math otherwise (CPU mode, Trn3, or shapes outside the kernel
limits). The kernel needs at least 8 experts on this path; the shared-expert
gate (one expert, top-1, sigmoid, no renormalization) pads the weight with
zero columns to 8 experts, which cannot change the result, and drops the
padded columns.

Apart from those two adapted pieces, the code in `src/` imports only the
shared building blocks of vLLM Neuron (`vllm_neuron.functional`,
`vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils`, `vllm_neuron.model.neuron_config`, and the
checkpoint, weight-loader, hardware-config and kernel utilities), the NKI
library and vLLM's public APIs. It imports no other model package.

## Parallelism

Tensor parallelism shards the attention heads, the intermediate dimension of
every routed expert and of the shared expert, and the vocabulary. Every rank
holds all 60 experts; expert parallelism is not implemented.

- At TP 8 each rank has 2 query heads and 2 KV heads, an expert intermediate
  slice of 176 (1408 / 8) and a shared-expert slice of 704 (5632 / 8).
- The factory stops the build when the TP size does not give an even number
  of attention heads per rank (a decode-kernel requirement), or does not
  divide the KV heads, the two intermediate sizes or the vocabulary. For this
  checkpoint it accepts TP 1, 2, 4 and 8.
- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens,
  so the prefill bucket must be larger than TP and divisible by it. The model
  raises a clear error otherwise.
- Without a KV segment size (`max_num_batched_tokens >= max_model_len`),
  prefill attention reads only the tokens of the step. The factory therefore
  refuses `max_num_batched_tokens < max_model_len` unless
  `kv_segment_size_buckets` turns on segmented prefill, where every chunk
  after the first attends to the K/V of the earlier chunks.
- Prefill writes K/V into the paged cache itself. Pad tokens have the slot -1,
  and `paged_slot_indices` from `vllm_neuron.model.kv_cache` sends them to the
  null block.
- Decode uses the fused `NF.attention_decode` kernel and writes the new K/V
  with `scatter_new_kv` and `build_per_head_block_table` from
  `vllm_neuron.model.kv_cache`, then a TP all-reduce. The routed and
  shared-expert partial sums of the MoE block share one collective: a
  reduce-scatter back to the sequence-parallel shard in prefill, and an
  all-reduce in decode.
- The embedding and the LM head are sharded on the vocabulary dimension.

## Feature status

Every row that names the integration test or a serve smoke ran on vLLM
Neuron 0.32.0.1.3.0 on one trn2.48xlarge at TP 8 and LNC 2, and passed: both
integration cases (`[1-2048]` and `[4-2048]`), the serve smoke and the
long-prompt serve smoke. The validation report in the folder's `README.md`
has the numbers. "Not run on device" means that only the CPU unit tests reach
the path.

| Feature | Status |
|---|---|
| BF16 checkpoint and compute | Integration test, passed (TP 8, LNC 2) |
| TP 8 | Integration test and serve smokes, passed (single node, LNC 2) |
| Other TP sizes | Implemented, not run on device. The CPU unit tests run the MoE block at TP 1 against HF. |
| LNC 1 (PyTorch fallback of the MoE kernels) | Implemented in the plugin, untested |
| Short prompts at a 2048-token model length, prefill in one step (flash attention) | Integration test, passed (prompts of 6 and 11 tokens, 16 generated tokens each) |
| A 1,447-token prompt at a 2048-token model length, prefill in one step | Long-prompt serve smoke: the request completes with 512 generated tokens (1,959 of the 2,048 positions). Its output is not compared with a reference, so logit accuracy at longer prompts is untested |
| Model lengths above 2048 (up to 8192) | Implemented, untested |
| Segmented (chunked) prefill (`kv_segment_size_buckets`) | Implemented, not run on device |
| MoE prefill kernel (`moe_cte`) and MoE decode kernel (`moe_block_tkg`, selective expert loading) | Integration test, passed |
| `router_topk` kernel without renormalization (`router.py`) | Integration test, passed (prefill router and shared-expert gate) |
| Fused decode attention kernel with QKV bias | Integration test, passed |
| On-device greedy sampling | Integration test, passed |
| Batch 4 decode | Integration test (`[4-2048]`), passed |
| Prefix caching | Not tested (every test disables it) |
| FP8 KV cache | Code path present, not tested |
| `inputs_embeds` | Not supported, pass `input_ids` |
| Speculative decoding | Rejected by the model |
| Sliding-window attention | Rejected by the factory |
| `rope_scaling` other than default | Rejected by the factory |
| Activations other than SiLU | Rejected by the factory |
| Quantized checkpoints, FP32 checkpoints | Rejected by the factory (BF16 only) |
| Expert parallelism, LoRA, pipeline parallelism | Not implemented |
| Trn3 | Not tested (the `router_topk` kernel is not used there) |

## Tests

The tests are in the folder above this one:

- `test/unit/test_qwen2_moe_cpu.py`: CPU-mode registration contract, the
  `pyproject.toml` entry point, the check that vLLM's front end accepts the
  factory as a text generation model, config parse and factory checks, the full
  model on the meta device for ranks 0 and 7 of TP 8 against the checkpoint
  tensor list, the expert and QKV-bias loaders at TP 8, the padded-prefill KV
  write, the router and shared-expert gate against HF, and the MoE block
  against HF `Qwen2MoeSparseMoeBlock`.
- `test/integration/test_model.py`: serves the model through vLLM on Neuron at
  TP 8 and LNC 2 and compares the raw logits with a HuggingFace golden
  reference.

All of them reach this directory through `test/_local_src.py`, which loads it
by file location under the module name `contrib_qwen2_moe_src`.
