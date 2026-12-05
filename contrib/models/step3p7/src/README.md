# Step-3.7-Flash: architecture and feature status

BF16 implementation of the text decoder of `stepfun-ai/Step-3.7-Flash`
(`Step3p7ForConditionalGeneration`) for the native route of vLLM Neuron
0.32.0.1.3.0. The model uses all 45 decoder layers and all 288 experts of the
checkpoint. It does not load the vision tower, the vision projector or the 3
multi-token prediction (MTP) layers, so it takes text in and gives text out.

| File | Content |
|------|---------|
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point |
| `factory.py` | The registered `Step3p7ForConditionalGeneration`: config checks, then the model |
| `config.py` | `Step3p7Config.from_configs` for the raw, the remote-code and the transformers config |
| `model.py` | Decoder, LM head, sampler, `get_kv_spec`, `bind_kv_cache`, `load_weights`, checkpoint key mappings |
| `attention.py` | Attention with the head-wise gate, prefill and decode |
| `moe.py` | Routed experts and the shared expert |
| `layers.py` | Parallel layout, zero-centered RMSNorm, RoPE, dense MLP, SwiGLU clamp, blockwise MoE helper |
| `router.py` | Sigmoid router with a selection-only bias on the nkilib `deepseek_v3_router` kernel |

`router.py` is the one piece of plugin-level code in this folder: vLLM Neuron
0.32.0.1.3.0 has no router op that applies a bias to the expert selection
only (`NF.router` adds the bias before the activation), so the folder wraps
the nkilib `deepseek_v3_router` kernel that the release installs, with its
torch reference for CPU mode. Everything else imports the shared building
blocks of the release (`vllm_neuron.functional`, `vllm_neuron.nn`,
`vllm_neuron.model.kv_cache`, `vllm_neuron.model.neuron_config`, the weight
loaders and the checkpoint reader).

## Architecture

| Parameter | Value |
|-----------|-------|
| hidden_size | 4096 |
| Decoder layers | 45 (the MTP layers 45-47 are not loaded) |
| Attention pattern | Full attention at layer `i % 4 == 0` (12 layers), sliding attention at the other 33 layers |
| Full attention | 64 query heads, RoPE theta 5e6, partial rotary factor 0.5 (64 of 128 dims), llama3 scaling (factor 2, original length 131072) |
| Sliding attention | 96 query heads, RoPE theta 1e4, full rotary, window 512 |
| KV heads, head_dim | 8, 128 |
| Attention scale | `head_dim ** -0.5` |
| QK norm | Zero-centered RMSNorm for each head, before RoPE |
| Output gate | `attn * sigmoid(g_proj(x))` for each head, before `o_proj` |
| Dense MLP | Layers 0-2, intermediate 11264 |
| MoE | Layers 3-44: 288 experts, top-8, intermediate 1280, one shared expert (1280) |
| Router | Sigmoid scores in fp32, selection-only bias, normalized weights, scale 3.0 |
| SwiGLU clamp | Routed experts of layers 43-44 (7), shared expert of layers 43-44 (16) |
| Normalization | Zero-centered RMSNorm `x * (1 + w)`, computed in fp32 |
| vocab_size | 128896, untied `lm_head` |

## Parallelism

The model runs on one TP group. The head counts (64, 96 and 8) do not divide
by 64, so the model splits the `tensor_parallel_size` ranks into `ep_degree`
replicas of a `tp_sub`-rank sub-group, `tp_sub = tensor_parallel_size /
ep_degree`. Attention, the dense MLP and the shared expert shard over the
`tp_sub` ranks of a replica, and each replica holds a copy of them. The routed
experts shard over the replicas and over the expert intermediate dimension.
Every all-reduce uses the full TP group: the copied layers scale their output
weight by `1 / ep_degree` at load, so that the reduction gives the correct
sum. `ep_degree` must be a power of 2, which makes that scale exact in bf16.
The hidden state is replicated on every rank; each decoder layer does one
all-reduce after attention and one after the MLP or MoE block.

Without `ep_degree` in `neuron_config`, the model uses `tp_sub` 4 (the plugin
accepts an `ep_degree` above 1 only with `--enable-expert-parallel`). The layout
of the integration test is TP 64 on one trn2.48xlarge at LNC 2: `tp_sub` 4 and
16 replicas, so each rank has 16 (full) or 24 (sliding) query heads and 2 KV
heads, each replica holds 18 experts, and the expert intermediate shard is
320. The 64 query heads of `num_attention_heads` divide by TP 64, so the vLLM
head check passes. The model builds the head shards itself, over `tp_sub`
ranks only. The serve command does not pass `--enable-expert-parallel`: the
model splits the experts itself.

The constraints are: `tp_sub` divides 64, 96 and 8 (so `tp_sub` is 1, 2, 4 or
8), `ep_degree` divides 288 and is a power of 2, and the TP degree divides the
vocabulary (128896).

## Partial RoPE in a permuted head layout

The full-attention layers rotate the first 64 of the 128 dims of each head,
with the HF rotate-half rule over those 64 dims. The loader permutes the dims
of each Q and K head, and of the `q_norm` and `k_norm` weights, with
`rope_head_permutation(128, 64)`: the first half of the new head holds rotary
dims 0-31 and pass-through dims 64-95, and the second half holds rotary dims
32-63 and pass-through dims 96-127. The RoPE tables put cos 1 and sin 0 on the
pass-through dims. The rotate-half rule over the full head then gives the HF
partial RoPE, and the pass-through dims do not change. Q and K get the same
permutation, so the attention scores do not change. The K cache holds K in
this order. The sliding layers use the identity permutation.

## Kernels and torch paths

- Prefill QKV: `NF.qkv_proj` with the fused QK norm and RoPE (`qkv_cte`), with
  the zero-centered norm weight as `1 + w` in bf16.
- Prefill attention: `NF.flash_attention` with the sliding window, or
  `NF.segmented_attention` when the runner passes a KV segment (segmented
  prefill, untested).
- Decode attention: `NF.attention_decode` (the `attention_block_tkg` kernel)
  without `W_out`. The kernel does the QKV projection, the QK norm (`1 + w` in
  fp32), the RoPE and the paged attention. `NF.gen_attention_decode_mask`
  makes the causal mask and a banded mask for the sliding layers, for the 2 KV
  heads of the cache on each rank. The block table is padded to a prior length
  that divides by `128 * LNC`, and its unused entries point at the first block
  of the row; the mask hides them. The model writes the new K and V with
  `scatter_new_kv`.
- Head gate and output projection: the gate logits come from `NF.qkv_proj` as
  a plain projection; `NF.o_proj` projects the gated heads in groups of at most
  17 heads (two groups of 12 for the 24 sliding heads per rank), and the fp32
  partials are added.
- Router: `selection_bias_router` (`router.py`) on the `deepseek_v3_router`
  kernel, in fp32, in blocks of 128 tokens. The checkpoint sets
  `need_fp32_gate`, and its modeling code computes the router logits in fp32.
- Prefill routed experts: `NF.build_blockwise_mapping` and `NF.moe_cte`
  (`shard_on_block`) with the gate clamp and the up clamp. The kernel clamps
  the gate before `silu`, so the model gives it `silu_inverse(limit)` as the
  gate upper limit. This equals the HF form `min(silu(g), limit)`, because
  `silu` increases above its minimum. At LNC 1 the plugin runs `moe_cte` in
  its torch fallback, so the tested setup uses LNC 2.
- Decode routed experts: `NF.moe_tkg` in all-expert mode with `POST_SCALE`
  affinities and the same clamps. Each rank runs its 18 local experts on all
  decode tokens; an expert that the router did not select has an affinity of
  0.
- Dense MLP and shared expert: `NF.mlp` (TKG for up to 96 tokens, CTE above).
  The CTE MLP kernel has no clamp, so the clamped shared expert of layers 43
  and 44 runs as one expert on `NF.moe_cte` in prefill. The dense layers
  reduce their partial sums in fp32.
- The torch paths of this folder run only when `can_run_kernel()` is false
  (CPU mode without the NKI simulator), or when a kernel predicate refuses the
  shape.

## Load-time conversions

The loaders change the layout only. The value changes are an exact scale and
an exact dtype widening.

- Each HF Linear weight `[out, in]` is transposed to `[in, out]`.
- `q`, `k` and `v` fuse into one `[H, q + 2 * kv]` tensor for each rank, in
  the permuted head layout of the full layers.
- The gate weight becomes `[H, G]`, with the head count padded to 128 by zero
  columns.
- The routed gate and up weights `[E, I, H]` fuse to `[E_local, H, 2, I_shard]`.
- The routed down weight `[E, H, I]` becomes `[E_local, I_shard, H]`.
- `o_proj`, the dense `down_proj` and the shared `down_proj` are multiplied
  by `1 / ep_degree`.
- The router weight, the router bias and the norm weights become fp32. The
  router rows and the bias are permuted so that the local experts of the rank
  come first.

## KV cache

Each layer has one KV cache with the KV heads of the rank (2 at `tp_sub` 4)
and head_dim 128. A sliding layer declares its 512-token window in
`get_kv_spec`, so the runner keeps the blocks of the window in a separate
KV-cache group and gives the layer a trimmed block table; the attention
counts the positions from the first block of that table. The KV write maps a
padding slot (-1) to the null block with `paged_slot_indices`.

A prefill without segmented prefill attends to the tokens of the current step
only, so the factory refuses a `max_num_batched_tokens` below `max_model_len`
unless `kv_segment_size_buckets` is set.

## Feature status

| Feature | Status |
|---------|--------|
| BF16 checkpoint, TP 64 at LNC 2, one trn2.48xlarge | Device results pending: `test/integration/test_model.py` |
| Batch 1 and batch 4 at a 2,048-token model length | Device results pending: `test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` |
| Sliding window crossed in prefill and decode | Device results pending: the 718-token prompt of `test/integration/test_model.py`; CPU: `test/unit/test_tiny_engine.py` (16-token window) |
| Partial RoPE with llama3 scaling, permuted head layout | CPU: `test/unit/test_components.py`, `test/unit/test_tiny_engine.py` |
| Router, SwiGLU clamps, dense MLP, MoE block, TP 64 expert shards | CPU: `test/unit/test_components.py` |
| Tensor and expert split, loaders, prefill and batched decode through vLLM | CPU: `test/unit/test_tiny_engine.py` (TP 8: 2 replicas of a 4-rank sub-group) |
| Prompts longer than 718 tokens, model lengths above 2,048 | Untested |
| Prefix caching, chunked or segmented prefill | Untested |
| Other TP degrees and `ep_degree` values, LNC 1, more than one node | Untested |
| Sampled (non-greedy) on-device sampling | Untested |
| Image input (vision tower, projector) | Not implemented |
| MTP layers, speculative decoding | Not supported (the model rejects speculative decoding) |
| FP8 or other quantized weights | Not supported (the factory rejects them) |
| LoRA, `inputs_embeds` | Not supported |
