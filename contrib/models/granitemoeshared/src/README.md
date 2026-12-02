# GraniteMoeShared (moe-7b-1b-active-shared-experts) on vLLM Neuron

This directory holds the `GraniteMoeSharedForCausalLM` implementation for the
native route (`neuron_native`, the default route of vLLM Neuron
0.32.0.1.3.0). The target checkpoint is
`ibm-research/moe-7b-1b-active-shared-experts` (`model_type`
`granitemoeshared`). The model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 40, full attention in every layer |
| Hidden size | 1536 |
| Attention | GQA, 12 Q heads, 4 KV heads, head_dim 128, no bias |
| Softmax scale | `attention_multiplier` = 0.0078125 (`1 / head_dim`, not `head_dim ** -0.5`) |
| RoPE | Standard, theta 10000, no scaling |
| Routed experts | 62 per layer, top-6, gated SiLU MLP of size 512 |
| Router | Linear, top-k on the logits, softmax over the top-k values, no bias, no norm |
| Shared expert | One per layer, gated SiLU MLP of size 1024, on the same input as the routed experts |
| Normalization | RMSNorm, eps 1e-5, two per layer |
| Multipliers | Embedding x12, residual branches x0.22, logits / 6 |
| Vocabulary | 50257, LM head tied to the embedding (the tokenizer has 49152 tokens) |
| Positions | 4096 (`max_position_embeddings`) |
| Checkpoint dtype | FP32 (no `torch_dtype` in `config.json`); served in BF16 |

The attention and the backbone follow the structure of the plugin's BF16
Qwen3 model (`vllm_neuron/model/qwen3/model.py`), and the routed experts
follow the plugin's BF16 GPT-OSS model (`vllm_neuron/model/gpt_oss/`). What
differs:

- The token embeddings are multiplied by `embedding_multiplier` (12).
- The attention softmax scale is `attention_multiplier`.
- Each residual branch (attention and feed-forward) is multiplied by
  `residual_multiplier` (0.22) before the residual add.
- The feed-forward block is the sum of the routed MoE and the dense shared
  expert. Both read the output of the post-attention RMSNorm.
- The router takes the top-k of the logits first and applies the softmax to
  the top-k values only (the HF GraniteMoeShared order), in FP32.
- The logits are divided by `logits_scaling` (6).
- The LM head is a vocabulary-sharded parameter that the weight load fills
  from `model.embed_tokens.weight`. The 50257-entry vocabulary does not divide
  by 2 or 4, so each rank holds `ceil(50257 / TP)` rows, and the padded rows
  get the minimum logit.
- The weight load casts each FP32 checkpoint tensor to the served dtype. The
  checkpoint stores the routed experts as fused `input_linear` (gate and up)
  and `output_linear` (down) tensors per layer, and the shared expert the same
  way; the loaders split, shard and transpose them.

The KV cache helpers come from the plugin's shared `vllm_neuron.model.kv_cache`
module: `paged_slot_indices` for every KV write that this folder does (a
padding slot of -1 goes to the null block), and `scatter_new_kv` for the
decode KV write with more than one KV head per rank.

## Files

| File | Content |
|------|---------|
| `plugin.py` | The `vllm.general_plugins` entry point: `register()` with the lazy `"module:Class"` form |
| `factory.py` | The registered class. Validates the HF config, the `neuron_config` and the engine settings, then builds the model |
| `config.py` | The `GraniteMoeSharedConfig` dataclass and `from_configs` |
| `model.py` | Attention, MoE, decoder layer, backbone, LM head, `get_kv_spec`, `bind_kv_cache` and `load_weights` |
| `router.py` | The prefill router, adapted from `vllm_neuron/functional/moe/router.py` (see below) |

`router.py` is the one piece adapted from a shared plugin module. At vLLM
Neuron 0.32.0.1.3.0 the kernel gate of the shared router
(`vllm_neuron.functional.moe.router._can_use_kernel`) returns False for every
input, because of an open compile issue on Trn3, so `NF.router` always runs
its PyTorch path. `router.py` keeps the constraints of that gate without the
early return (top-k at most 8, at most 512 experts, a hidden size that divides
by 128, and at most 128 tokens or a multiple of 128 up to 2048 tokens), also
refuses Trn3, and then calls the plugin's `router_topk` kernel wrapper
(`_nki_router_impl`). Otherwise it calls `NF.router`, which runs the PyTorch
path with the same math. Both paths compute the logits in FP32.

## Parallelism

Tensor parallelism shards the heads, the routed and shared expert
intermediate dimensions and the vocabulary. Every rank holds all 62 experts
(no expert parallelism). With 4 KV heads, TP 4 gives each rank one KV head,
TP 2 two and TP 1 four. The model rejects a TP degree that does not divide the
12 query heads or the intermediate sizes, or that neither divides nor is a
multiple of the 4 KV heads.

- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens.
  The router runs on that shard; the routed experts (`NF.moe_cte`) and the
  shared expert run on the all-gathered sequence, and a reduce-scatter
  returns the sum to the sequence-parallel layout.
- Decode uses the fused attention block kernel, the fused MoE block kernel
  (`NF.moe_block_tkg`, which also applies the post-attention RMSNorm and the
  router) and the shared expert, then an all-reduce. With one KV head per rank
  (TP 4) the cache is passed as a 3D cache with a 2D block table. With more
  than one KV head per rank (TP 1, 2) the cache stays 4D, the decode attention
  function builds the per-head block table of the kernel from vLLM's 2D
  table, and `scatter_new_kv` writes the new K/V.
- The embedding and the LM head are sharded on the vocabulary dimension.

The tested setup is TP 4 at LNC 2: 4 of the 64 logical NeuronCores of a
`trn2.48xlarge` (8 physical cores), with 24 GiB of HBM per rank. In the
validation run the workers log 3.01 GiB of BF16 model weights per rank, and
no `[lnc1-fallback]` warning. vLLM Neuron 0.32.0.1.3.0 defaults to
LNC 1, where the BF16 `moe_cte` and `moe_block_tkg` kernels take their
PyTorch fallbacks, because they need 2 physical cores for each logical core.

## Kernel paths

| Phase | Component | NF API | Kernel |
|-------|-----------|--------|--------|
| prefill | QKV projection with RoPE | `NF.qkv_proj` | qkv |
| prefill | Attention | `NF.flash_attention` (full prefill) or `NF.segmented_attention` | attention_cte, segmented attention |
| prefill | Output projection | `NF.o_proj` | output_projection_cte |
| prefill | Router | `router.py` | router_topk (see above) |
| prefill | Routed experts | `NF.moe_cte` | moe_cte (shard_on_block, block size 256) |
| prefill | Shared expert | `NF.mlp` | mlp |
| decode | Attention block | `NF.attention_decode` | attention_block_tkg |
| decode | Routed experts with fused norm and router | `NF.moe_block_tkg` | moe_block_tkg |
| decode | Shared expert | `NF.mlp` | mlp |

Each NF call takes its kernel when the inputs meet the kernel's constraints,
and its PyTorch path otherwise. CPU mode runs the PyTorch path of every call.

## Prefill attention

`GraniteMoeSharedAttention.forward_prefill` has two attention branches. The
plugin picks one per prefill step through the `kv_segment_size` it puts in the
attention metadata:

- **Full prefill** (`kv_segment_size` 0): `NF.flash_attention` over the new
  tokens of the step. The plugin uses it when segmented prefill is off: when
  `kv_segment_size_buckets` is not set and `max_num_batched_tokens` is at
  least `max_model_len`. The tested configuration (`max_model_len` and
  `max_num_batched_tokens` both 2048) uses it for every prefill step.
- **Segmented prefill** (`kv_segment_size` > 0): the step writes its K/V to
  the paged cache first, then `NF.segmented_attention` reads the prior and
  the new K/V back through the block table. The plugin uses it when
  `kv_segment_size_buckets` is set, or by default for some token budgets
  below `max_model_len` (`segmented_prefill_enabled` in
  `vllm_neuron/utils/bucket_utils.py`). No test in this folder runs it.

The full-prefill branch reads no prior K/V. So the factory rejects a
configuration in which a prompt can prefill in more than one step while
segmented prefill is off: `max_num_batched_tokens` below `max_model_len`
without segmented prefill.

## Feature status

"Exercised" means that the device integration test
(`test/integration/test_model.py`: vLLM Neuron 0.32.0.1.3.0, `trn2.48xlarge`,
TP 4, LNC 2, batch 1 and 4, a 2048-token model length, two one-sentence
prompts of 6 and 11 tokens) ran the path, and with it the `vllm serve` smokes
of the same run; the validation report of the model folder's `README.md` has
their results. "CPU-tested" means that a CPU-mode test in `test/unit/` covers
it. "Implemented, not covered" means that the code path is here but no test
covers it. "Not supported" means that the factory or the code refuses it.

| Feature | Status |
|---|---|
| BF16 served dtype (FP32 checkpoint) | Exercised (integration test and serve smokes); the CPU tests serve a BF16 tiny checkpoint in BF16 |
| TP 4, single node, LNC 2 | Exercised (integration test at batch 1 and 4, serve smokes); CPU-tested with a tiny model |
| TP 1 and TP 2 | CPU-tested with a tiny model (the tiny end-to-end test); not run on device |
| One KV head per rank (the TP 4 decode branch) | Exercised; CPU-tested |
| More than one KV head per rank (the TP 1 and 2 decode branch) | CPU-tested; not run on device |
| Context length | Exercised at a 2048-token model length with two one-sentence prompts (6 and 11 tokens) and the logits of their first 16 generated tokens. The long-prompt serve smoke ran one 1,448-token prompt with 512 generated tokens (1,960 of the 2,048 positions) and checks only the lengths and the finish reason. Logit accuracy at longer prompts, and model lengths above 2048 (up to the checkpoint's 4096 positions), are untested |
| Full prefill (`NF.flash_attention`), one step per prompt | Exercised (integration test, serve smokes including the 1,448-token prompt); CPU-tested |
| Padding slots (`-1`) in the prefill KV write | CPU-tested (the attention component test) |
| Segmented prefill (a token budget below the model length) | Implemented, not covered |
| Chunked prefill without segmented prefill | Not supported (the factory rejects it) |
| Router kernel (`router_topk`) | Exercised (the 2048-token prefill bucket gives 512-token shards at TP 4, which the gate admits); the gate is CPU-tested, and CPU mode runs the PyTorch path |
| Routed and shared experts | Exercised (the prefill log of the run shows `moe_cte` with `shard_on_block`); CPU-tested three-way against HF (prefill and decode) |
| Prefix caching | Not covered: every test disables prefix caching |
| On-device greedy sampling | Exercised (integration test and serve smokes); CPU-tested |
| Structured outputs, prompt embeddings | Not supported |
| Speculative decoding | Not supported |
| FP8 KV cache, quantized weights | Not supported (the factory rejects them) |
| RoPE scaling, attention bias, activations other than SiLU | Not supported (the factory rejects them) |
| Attention or MLP data parallelism | Not supported (the factory rejects them) |
| Trn3 | Not tested |
