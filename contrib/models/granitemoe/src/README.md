# GraniteMoe (granite-3.0-1b-a400m-base) on vLLM Neuron

This directory holds the `GraniteMoeForCausalLM` implementation for the
native route (`neuron_native`, the default route of vLLM Neuron
0.32.0.1.3.0). The target checkpoint is
`ibm-granite/granite-3.0-1b-a400m-base` (`model_type` `granitemoe`). The model
is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 24, full attention in every layer |
| Hidden size | 1024 |
| Attention | GQA, 16 Q heads, 8 KV heads, head_dim 64, no bias |
| Softmax scale | `attention_multiplier` = 0.015625 (`1 / head_dim`, not `head_dim ** -0.5`) |
| RoPE | Standard, theta 10000, no scaling |
| Experts | 32 per layer, top-8, gated SiLU MLP of size 512, no shared expert |
| Router | Linear, top-k on the logits, softmax over the top-k values, no bias, no norm |
| Normalization | RMSNorm, eps 1e-6, two per layer |
| Multipliers | Embedding x12, residual branches x0.22, logits / 6 |
| Vocabulary | 49152, LM head tied to the embedding |
| Positions | 4096 (`max_position_embeddings`) |
| Checkpoint dtype | FP32 (no `torch_dtype` in `config.json`); served in BF16 |

The attention and the backbone follow the structure of the plugin's BF16
Llama model (`vllm_neuron/model/llama3/model.py`), and the experts follow the
plugin's BF16 GPT-OSS model (`vllm_neuron/model/gpt_oss/`). What differs:

- The token embeddings are multiplied by `embedding_multiplier` (12).
- The attention softmax scale is `attention_multiplier`.
- Each residual branch (attention and MoE) is multiplied by
  `residual_multiplier` (0.22) before the residual add.
- The router takes the top-k of the logits first and applies the softmax to
  the top-k values only (the HF GraniteMoe order), in FP32. The router weight
  stays FP32 (the checkpoint dtype): the top-8 of 32 experts has close
  logits, and a BF16 weight can select a different expert.
- The logits are divided by `logits_scaling` (6).
- The LM head is a vocabulary-sharded parameter that the weight load fills
  from `model.embed_tokens.weight`. The checkpoint also stores
  `lm_head.weight`, which the tied model does not read (HF ties it the same
  way).
- The weight load casts each FP32 checkpoint tensor to the parameter dtype.
  The checkpoint stores the experts of a layer as fused `input_linear` (gate
  and up) and `output_linear` (down) tensors; `weight_loaders.py` splits,
  shards and transposes them.

The KV cache helpers come from the plugin's shared `vllm_neuron.model.kv_cache`
module: `paged_slot_indices` for the prefill KV write (a padding slot of -1
goes to the null block). In decode, `NF.attention_decode` writes the new K/V
into the cache itself.

## Files

| File | Content |
|------|---------|
| `plugin.py` | The `vllm.general_plugins` entry point: `register()` with the lazy `"module:Class"` form |
| `factory.py` | The registered class. Validates the HF config, the `neuron_config` and the engine settings, then builds the model |
| `config.py` | The `GraniteMoeConfig` dataclass and `from_configs` |
| `model.py` | Attention, MoE, decoder layer, backbone, LM head, `get_kv_spec`, `bind_kv_cache` and `load_weights` |
| `router.py` | The router, adapted from `vllm_neuron/functional/moe/router.py` (see below) |
| `weight_loaders.py` | The TP-sharding loaders of the fused expert tensors |

`router.py` is the one piece adapted from a shared plugin module. The decode
expert kernel (`NF.moe_tkg`) needs the top-k expert indices as well as the
dense affinities, and `NF.router` returns the affinities only. At vLLM Neuron
0.32.0.1.3.0 the kernel gate of the shared router
(`vllm_neuron.functional.moe.router._can_use_kernel`) also returns False for
every input, because of an open compile issue on Trn3, so `NF.router` always
runs its PyTorch path. `router.py` keeps two functions of the shared module:
the `router_topk` kernel call of `_nki_router_impl`, with the expert-index
store turned on, and the PyTorch path of the default computation order, which
also returns the indices. Its gate keeps the constraints of `_can_use_kernel`
without the early return (top-k at most 8, at most 512 experts, a hidden size
that divides by 128, and at most 128 tokens or a multiple of 128 up to 2048
tokens) and also refuses Trn3. Both paths compute the logits in FP32.

## Parallelism

Tensor parallelism shards the heads, the expert intermediate dimension and
the vocabulary. Every rank holds all 32 experts (no expert parallelism). With
8 KV heads, TP 8 gives each rank one KV head, TP 4 two, TP 2 four and TP 1
eight. The model rejects a TP degree that does not divide the 16 query heads,
the 512 expert channels or the vocabulary, or that neither divides nor is a
multiple of the 8 KV heads.

- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens.
  The router runs on that shard; the experts (`NF.moe_cte`) run on the
  all-gathered sequence, and a reduce-scatter returns the sum to the
  sequence-parallel layout.
- Decode uses the fused attention block kernel, then the post-attention
  RMSNorm, the router and the expert kernel (`NF.moe_tkg`), then an
  all-reduce. The KV cache stays 4D `[num_blocks, kv_heads, block_len,
  head_dim]`; `NF.attention_decode` builds the per-head block table and
  write slots of the kernel from vLLM's 2D table and slots when a rank holds
  more than one KV head. `NF.moe_tkg` runs the selected experts of each token,
  or every expert when the tokens times top-k reach the expert count (decode
  batch 4 and up).
- The embedding and the LM head are sharded on the vocabulary dimension.

The test setup is TP 4 at LNC 2: 4 of the 64 logical NeuronCores of a
`trn2.48xlarge` (8 physical cores), with 24 GiB of HBM per rank. vLLM Neuron
0.32.0.1.3.0 defaults to LNC 1, where the BF16 `moe_cte` kernel takes its
PyTorch fallback, because it needs 2 physical cores for each logical core.

## Kernel paths

| Phase | Component | NF API | Kernel |
|-------|-----------|--------|--------|
| prefill | QKV projection | `NF.qkv_proj` | qkv |
| prefill | Attention | `NF.flash_attention` (full prefill) or `NF.segmented_attention` | attention_cte, segmented attention |
| prefill | Output projection | `NF.o_proj` | output_projection_cte |
| prefill, decode | Router | `router.py` | router_topk (see above) |
| prefill | Experts | `NF.moe_cte` | moe_cte (shard_on_block, block size 256) |
| decode | Attention block | `NF.attention_decode` | attention_block_tkg |
| decode | Experts | `NF.moe_tkg` | moe_tkg |

Each NF call takes its kernel when the inputs meet the kernel's constraints,
and its PyTorch path otherwise. CPU mode runs the PyTorch path of every call.
`NF.moe_tkg` has no PyTorch path, so in CPU mode the model runs the decode
experts in PyTorch itself (`GraniteMoeMoE._experts_torch`).

## Prefill attention

`GraniteMoeAttention.forward_prefill` has two attention branches. The plugin
picks one per prefill step through the `kv_segment_size` it puts in the
attention metadata:

- **Full prefill** (`kv_segment_size` 0): `NF.flash_attention` over the new
  tokens of the step. The plugin uses it when segmented prefill is off: when
  `kv_segment_size_buckets` is not set and `max_num_batched_tokens` is at
  least `max_model_len`. The test configuration (`max_model_len` and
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

"Device test" means that the device integration test
(`test/integration/test_model.py`) and the `vllm serve` smokes run the path;
the validation report in the model folder's `README.md` records their results
(device results pending). "CPU-tested" means that a CPU-mode test in
`test/unit/` covers it. "Implemented, not covered" means that no test covers
the code path. "Not supported" means that the factory or the code refuses it.

| Feature | Status |
|---|---|
| BF16 served dtype (FP32 checkpoint) | Device test (pending); the CPU tests serve a BF16 tiny checkpoint in BF16 |
| TP 4, single node, LNC 2 | Device test at batch 1 and 4 (pending); CPU-tested with a tiny model |
| TP 1 and TP 2 | CPU-tested with a tiny model (the tiny end-to-end test); not run on device |
| TP 8 | CPU-tested for the shard shapes only; not run on device |
| Two KV heads per rank (the TP 4 decode) | Device test (pending); CPU-tested |
| One KV head per rank (TP 8) | CPU-tested (attention component test); not run on device |
| Context length | Device test at a 2048-token model length (pending): logits for two one-sentence prompts (6 and 11 tokens), and a serve smoke of about 1,470 tokens that checks only the lengths and the finish reason. Logit accuracy at longer prompts, and model lengths above 2048 (up to the checkpoint's 4096 positions), are untested |
| Full prefill (`NF.flash_attention`), one step per prompt | Device test (pending); CPU-tested |
| Padding slots (`-1`) in the prefill KV write | CPU-tested (the attention component test) |
| Segmented prefill (a token budget below the model length) | Implemented, not covered |
| Chunked prefill without segmented prefill | Not supported (the factory rejects it) |
| Router kernel (`router_topk`) | Device test (pending; at TP 4 the 2048-token prefill bucket gives 512-token shards, and decode has 1 or 4 tokens, which the gate admits); the gate is CPU-tested, and CPU mode runs the PyTorch path |
| Experts | Device test (pending; `moe_cte` with `shard_on_block` in prefill, `moe_tkg` in decode); CPU-tested three-way against HF (prefill and decode, with the PyTorch decode experts) |
| Prefix caching | Not covered: every test disables prefix caching |
| On-device greedy sampling | Device test (pending); CPU-tested |
| Structured outputs (logit mask), speculative decoding | Implemented, not covered |
| Prompt embeddings | Not supported |
| FP8 KV cache, quantized weights | Not supported (the factory rejects them) |
| RoPE scaling, attention bias, activations other than SiLU | Not supported (the factory rejects them) |
| Expert, data, attention-data or MLP-data parallelism | Not supported (the factory rejects them) |
| Trn3 | Not tested |
