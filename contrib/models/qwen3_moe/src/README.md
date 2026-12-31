# Qwen3-MoE (Qwen3-30B-A3B) on vLLM Neuron

This directory holds the `Qwen3MoeForCausalLM` implementation for the native
route (`neuron_native`, the default route of vLLM Neuron 0.32.0.1.3.0). The
target checkpoint is `Qwen/Qwen3-30B-A3B` (`model_type: qwen3_moe`, BF16). The
model is text only.

## Architecture

| Field | Qwen3-30B-A3B |
|---|---|
| Layers | 48, each with attention and a sparse MoE block |
| Hidden size | 2048 |
| Attention | GQA, 32 Q heads, 4 KV heads, head_dim 128, per-head Q/K RMSNorm before the RoPE, no bias |
| RoPE | Default (rotate_half), theta 1,000,000, no scaling |
| Routed experts | 128 SiLU-gated experts, intermediate size 768 |
| Router | Softmax over all 128 experts, top-8, then renormalization of the 8 weights (`norm_topk_prob: true`); no router bias |
| Shared expert | None |
| Normalization | RMSNorm, eps 1e-6 |
| Vocabulary | 151936 model ids (the tokenizer has 151669 tokens), untied `lm_head` |
| Max position embeddings | 40960 |
| Sliding window | Off (`use_sliding_window: false`) |
| Compute dtype | BF16 (the checkpoint stores BF16) |

The output of each MoE block is `sum_k(p_k * down_k(silu(gate_k(x)) * up_k(x)))`
over the top-8 experts, where `p_k` are the renormalized softmax probabilities,
as in HF `Qwen3MoeSparseMoeBlock`.

## Kernel paths (Trn2: TP 16 with EP 16, and TP 4 without EP)

| Phase | Operation | Path |
|---|---|---|
| Prefill | QKV, Q/K norm, RoPE | `NF.qkv_proj` |
| Prefill | Attention | `NF.flash_attention` over the tokens of the step, or `NF.segmented_attention` over the paged cache when the runner gives a KV segment size |
| Prefill | Output projection | `NF.o_proj` |
| Prefill | Router | `softmax_topk_renorm_router` of `router.py`: the `router_topk` NKI kernel on Trn2, a PyTorch path of the same math otherwise |
| Prefill | Experts | `NF.build_blockwise_mapping` and `NF.moe_cte` (`shard_on_block`, block size 256) |
| Decode | Attention | `NF.attention_decode` (QKV, Q/K norm, RoPE, attention and output projection in one kernel) |
| Decode | RMSNorm, router, experts | `NF.moe_block_tkg`, BF16 router matmul: all-expert mode with EP, or while a step routes at least as many expert slots as there are local experts; otherwise selective mode (only the routed experts) |

In prefill the router runs on the sequence-parallel shard. The block then
all-gathers the hidden states and the routing weights, keeps the weights of
the local experts (with EP), builds the blockwise token-to-expert mapping and
runs the experts, and reduce-scatters the result back to the shard. Bucket
padding tokens get no expert work: the runner pads a prefill at the last real
position, so the first maximum of the positions marks the last real token.
Decode runs the fused RMSNorm + router + experts kernel on the full batch on
each rank and all-reduces the partial sums of the local experts. Without EP,
when `tokens × top_k < local experts` (batch × 8 < 128 for this model), the
kernel runs in selective mode: it reads the weight shards of the routed experts
only, instead of all 128 and a zero weight for the unrouted ones. This is the
switch of the GPT-OSS model in `vllm_neuron/model/gpt_oss/`. With EP, decode
keeps the all-expert mode, which masks the experts of other ranks with
`rank_id`.

The BF16 kernels of `NF.moe_cte` and `NF.moe_block_tkg` need two cores, so the
tested setup runs at LNC 2. At LNC 1 the plugin runs a PyTorch fallback for
both (it logs an `[lnc1-fallback]` warning); that setup is untested.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory `Qwen3MoeForCausalLM` and `Qwen3MoeConfig`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |
| `factory.py` | The class registered with vLLM. Validates the config, the tensor parallel size and the prefill chunking, then builds `model.Qwen3MoeForCausalLM`. |
| `config.py` | `Qwen3MoeConfig` dataclass parsed from the HF config. It reads `rope_parameters` of transformers 5 through `hoist_rope_parameters` from `vllm_neuron.model.config_utils`, and `num_experts` through its `attribute_map` alias. |
| `model.py` | RMSNorm, RoPE, attention, the sparse MoE block and its expert loaders, decoder layer, backbone, LM head, KV spec, checkpoint mappings and weight loading. |
| `router.py` | The prefill router (linear, softmax over all experts, top-k, L1 renormalization, scatter), adapted from `vllm_neuron/functional/moe/router.py` of vLLM Neuron 0.32.0.1.3.0. |

Two pieces of `src/` are adapted from public modules of vLLM Neuron
0.32.0.1.3.0:

- The RMSNorm, the RoPE and the attention of `model.py` (sections 1 to 3) are
  adapted from the Qwen3 dense model, `vllm_neuron/model/qwen3/model.py`,
  which has the same attention. `model.py` keeps its own copy instead of
  importing another model package. It writes the KV cache through
  `paged_slot_indices` and `scatter_new_kv` from `vllm_neuron.model.kv_cache`,
  as the original does. One change: for more than one KV head per rank, the
  PyTorch fallback of `NF.attention_decode` returns the new K with the batch
  and head axes merged, and the copy reshapes it to the layout that
  `scatter_new_kv` takes.
- `router.py` is adapted from the shared router because, at 0.32.0.1.3.0, the
  `router_topk` kernel path of `NF.router` is off for every caller (a compile
  issue on Trn3). The copy keeps only the order that Qwen3-MoE uses and calls
  the `router_topk` NKI kernel with `router_pre_norm=True` and
  `norm_topk_prob=True` on Trn2 within the kernel limits (`top_k <= 8`, at
  most 512 experts, a hidden size that divides by 128, and at most 128 tokens
  or a multiple of 128 up to 2048 tokens). Otherwise (CPU mode, other
  platforms, other shapes) it runs a PyTorch path of the same math. The kernel
  accumulates the BF16 products in FP32 and computes the softmax, the top-k
  and the renormalization in FP32. At TP 16 with a 2048-token prefill bucket,
  each rank routes 128 tokens.

Otherwise `src/` imports only the shared building blocks of vLLM Neuron, the
NKI library and vLLM's public APIs, and no other model package.

## Parallelism

- Use `--tensor-parallel-size 16 --enable-expert-parallel`, or TP 4 without
  EP. TP 16 with EP gives EP 16 over the TP group, and each rank holds 8
  complete experts. With EP the
  expert-parallel degree must equal the TP size; the model refuses another
  `ep_degree`.
- Attention: TP head sharding. At TP 16 each rank holds 2 query heads and 1
  KV head; each KV head is replicated on 4 ranks.
- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens,
  so the prefill bucket must be larger than TP and divisible by it. The model
  raises a clear error otherwise.
- Without a KV segment size, prefill attention reads only the tokens of the
  step. The factory therefore refuses `max_num_batched_tokens <
  max_model_len` unless the model runner uses segmented prefill for the same
  settings (`segmented_prefill_enabled` of `vllm_neuron.utils.bucket_utils`),
  where every chunk after the first attends to the K/V of the earlier chunks.
- Prefill and decode write K/V into the paged cache themselves. Padding tokens
  have the slot -1, and `paged_slot_indices` from `vllm_neuron.model.kv_cache`
  sends them to the null block.
- Without EP, each rank holds all experts with a TP shard of the expert
  intermediate dim. At TP 16 this gives 48 columns per rank. This shard is
  smaller than the minimum of the prefill MoE kernel (128), so prefill then
  uses the PyTorch MoE path, and the model logs a warning; use EP at TP 16.
  At TP 4 the shard is 192 columns and prefill uses the kernel.
- The embedding and the LM head are sharded on the vocabulary dimension.
- Data parallelism is not supported; the model refuses `--data-parallel-size`
  other than 1.

## Feature status

Each row names the test that covers the path. The validation report in the
folder's `README.md` has the results (vLLM Neuron 0.32.0.1.3.0 and
0.32.0.1.4.0, one trn2.48xlarge, LNC 2).

| Feature | Status |
|---|---|
| BF16 checkpoint and compute | Integration test and serve smokes (TP 16 with EP 16, LNC 2); CPU unit tests |
| TP 16 with EP 16, one node, LNC 2 | Integration test and serve smokes |
| TP 4 without EP, LNC 2 (selective-expert decode) | Integration test, serve smoke and benchmark (0.32.0.1.4.0) |
| TP 2 with EP 2 and without EP | CPU unit tests (tiny checkpoints), including selective-expert decode |
| Other TP sizes, TP 16 without EP | Implemented, not run on device |
| LNC 1 (PyTorch fallback of the MoE kernels) | Implemented in the plugin, untested |
| Short prompts at a 2048-token model length, prefill in one step (flash attention) | Integration test (prompts of 6 and 11 tokens plus 16 generated tokens) |
| A 1,447-token prompt at a 2048-token model length, prefill in one step | Long-prompt serve smoke only; the output is not compared with a reference |
| Logit accuracy for prompts longer than 11 tokens; model lengths above 2048 (up to 40960) | Implemented, untested |
| Segmented (chunked) prefill | Implemented; CPU tiny-model test only, not run on device |
| `router_topk` kernel in the prefill router (`router.py`) | Integration test and serve smokes; the CPU tests check its gate and call arguments only |
| MoE prefill kernel (`moe_cte`) and MoE decode kernel (`moe_block_tkg`) | Integration test |
| Fused decode attention kernel | Integration test |
| Padding slots (-1) in the KV writes | CPU unit tests (prefill and decode) |
| On-device greedy sampling | Integration test |
| Batch 4 decode | Integration test (`[4-2048]`) |
| `vllm serve` through the `pyproject.toml` entry point | Serve smokes (3 short prompts and one 1,447-token prompt) |
| Prefix caching | Not tested (every test disables it) |
| FP8 KV cache | Code path present, not tested |
| `inputs_embeds` | Not supported, pass `input_ids` |
| Speculative decoding | Rejected by the model |
| Data parallelism | Rejected by the model |
| TP sizes that do not split the query heads, the KV heads or the vocabulary | Rejected by the factory |
| An expert count or expert intermediate size that the EP or expert TP degree does not divide | Rejected by the model |
| Quantized checkpoints, non-BF16 checkpoints | Rejected by the factory |
| Dense MLP layers (`mlp_only_layers`, `decoder_sparse_step` > 1) | Rejected by the factory |
| `norm_topk_prob: false` | Rejected by the factory |
| Sliding-window attention, attention bias, tied LM head, `rope_scaling` other than default, activations other than SiLU | Rejected by the factory |
| LoRA, pipeline parallelism | Not implemented |
| Trn3 | Not tested (the `router_topk` kernel is not used there) |

## Tests

The tests are in the folder above this one:

- `test/unit/test_loading.py`, `test/unit/test_components.py`,
  `test/unit/test_moe_block.py` and `test/unit/test_tiny_model.py`: CPU-mode
  registration contract, config parse and factory checks, the full model on
  the meta device at TP 16 with EP 16, the checkpoint mappings and loaders, the
  router, the padding-slot KV writes, the MoE block and a tiny full model
  against HF.
- `test/integration/test_model.py`: serves the model through vLLM on Neuron at
  TP 16 with EP 16 and at TP 4 without EP, LNC 2, and compares the raw logits with a HuggingFace
  golden reference, with a top-5 bound of 0.04 (see the validation report in
  the folder's `README.md`).

All of them reach this directory through `test/_local_src.py`, which loads it
by file location under the module name `contrib_qwen3_moe_src`.
