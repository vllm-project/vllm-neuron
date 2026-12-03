# Laguna on Neuron: architecture and feature status

This package runs `poolside/Laguna-M.1` (revision
`2bf8a4ab6d2e8e1e0d92a41318532a0fee1640d6`) on the `neuron_native` backend of
vLLM Neuron 0.32.0.1.3.0. The model is text-only. The registered architecture
is `LagunaForCausalLM`. `factory.py` validates the configs and builds
`model.py`.

| File | Contents |
|------|----------|
| `config.py` | `LagunaConfig.from_configs`: maps the checkpoint `config.json` (raw or through the config class) to one dataclass, with the `full_attention` RoPE settings flattened |
| `hf_config.py` | `LagunaNeuronHFConfig`: the transformers `LagunaConfig` with a `sliding_window` that can be `None` (see below) |
| `factory.py` | The registered class; config and engine checks |
| `model.py` | RMSNorm, YaRN RoPE, the gated attention, the dense MLP, the MoE block, the decoder stack, the vocabulary-sharded embedding and LM head, `get_kv_spec`, `bind_kv_cache`, `load_weights` |
| `plugin.py` | The `vllm.general_plugins` entry point |

## Architecture

- 70 decoder layers, hidden size 4096, vocabulary 100,352, separate
  `lm_head` (not tied).
- Grouped-query attention with 64 Q heads, 8 KV heads and head_dim 128, no
  bias, a per-head RMSNorm of Q and K before the RoPE, and full attention in
  every layer (`sliding_window` is 0).
- YaRN RoPE over the full head dim: theta 500,000, factor 64 over an original
  4,096 positions, beta_fast 64, beta_slow 1. The attention factor
  1.4159 scales cos and sin, as in transformers.
- An output gate: `attn_output * softplus(g_proj(x))` before `o_proj`, one
  gate per element (`gating` `per-element`, `g_proj` gives 64 x 128 values).
- Layers 0 to 2 have a dense SiLU MLP (width 16,384). Layers 3 to 69 have a
  MoE block: 256 routed experts (width 1,024) with top-16 routing, and one
  shared expert (width 1,024) without a gate. The router takes the sigmoid of
  its logits, adds a correction bias for the selection only, and normalizes
  the 16 selected sigmoid scores to a sum of 1.

## The config class

Laguna-M.1 sets `"sliding_window": 0`. vLLM 0.32.0 resets a sliding window of
0 to `None` in `ModelConfig.__post_init__`, and the transformers 5.17
`LagunaConfig`, a strict dataclass with `sliding_window: int`, refuses that
assignment (`StrictDataclassFieldValidationError`). `LagunaNeuronHFConfig`
subclasses the transformers class and declares only that field as
`int | None`; every other field and every other validation stays the one of
transformers. `plugin.register()` registers it for the model type `laguna`
with `transformers.AutoConfig`, so vLLM parses the checkpoint config with it.
The tests check both the failure with the transformers class and the vLLM
model config with this class.

## Precision

The model computes in BF16, the dtype of the checkpoint, in the order of the
transformers model: the residual stream, the norm outputs, the projections,
the expert outputs, the TP sums and the logits are BF16. As in transformers,
the RMSNorm statistics are FP32, the softplus of the gate runs in FP32 on the
BF16 `g_proj` output and gives BF16, and the router takes the sigmoid, the
bias and the top-k in FP32 on the BF16 router logits and gives BF16 routing
weights. The NF attention ops compute the softmax in FP32.

## NF ops

On a Neuron device each NF op selects its NKI kernel when the kernel
predicate holds, and its PyTorch fallback otherwise. CPU mode runs the
fallbacks.

| Step | Prefill | Decode |
|------|---------|--------|
| QKV projection, QK-norm, RoPE | `NF.qkv_proj` | Inside `NF.attention_decode` |
| Attention | `NF.flash_attention` (one step) or `NF.segmented_attention` (segmented prefill) | `NF.attention_decode` without its output projection |
| Output gate and output projection | torch (BF16) | torch (BF16) |
| Dense MLP (layers 0-2) | `NF.mlp` | `NF.mlp` |
| Router | torch | torch |
| Routed experts | `NF.build_blockwise_mapping`, then `NF.moe_cte` (`shard_on_block`) | `NF.moe_tkg` (all experts); torch experts in CPU mode, where `NF.moe_tkg` has no fallback |
| Shared expert | torch (BF16), TP shard | torch (BF16), TP shard |

The router stays in torch because `NF.router` has no selection-only bias.
The model writes the K and V of the new tokens to the paged cache itself,
through `paged_slot_indices` of `vllm_neuron/model/kv_cache.py`, so a padding
slot of -1 goes to the null block.

## Parallelism

- TP on one node. Each rank holds `64 / TP` Q heads and the matching slice of
  `g_proj`. A rank holds a copy of its KV head when the KV head count is
  below the TP size.
- Routed experts: expert parallelism over the TP group
  (`--enable-expert-parallel`). Each rank holds `256 / TP` complete experts
  and computes them for all tokens of the step, scaled by their routing
  weights. Without EP, each rank holds a TP shard of the intermediate dim of
  every expert.
- The shared expert and the dense MLP are sharded over the TP ranks. The
  partial result of the shared expert adds to the partial result of the
  routed experts before the one TP sum of the MoE block.
- Prefill uses sequence parallelism between the layers: the tokens of a
  prefill step are split over the ranks, so the prefill bucket must be a
  multiple of the TP size.
- The embedding and the LM head are sharded over the vocabulary.
- The tested setup is TP 64 at LNC 2 on one trn2.48xlarge: 1 Q head, 1 KV
  head and 4 routed experts per rank, about 7.3 GB of BF16 weights per rank.

## Feature status

| Feature | Status |
|---------|--------|
| TP 64 with EP 64, LNC 2, one trn2.48xlarge, 2,048-token model length, batch 1 and 4, prompts of 7 and 12 tokens | Working on vLLM Neuron 0.32.0.1.3.0: `test_model_accuracy[1-2048]` and `[4-2048]` passed |
| `vllm serve` with a 1,467-token prompt and 512 completion tokens | Ran in the serve smoke; logits not validated |
| Logit accuracy for prompts above 12 tokens, model lengths above 2,048 (up to the 262,144 of the config) | Untested |
| Other TP sizes, TP without EP, LNC 1, more than one node | Untested on a device |
| TP 2 with EP 2 and without EP (tiny checkpoint, CPU) | Covered by `test_tiny_model_logits_vs_hf` and `test_full_model_load` |
| Batched decode of two sequences in their own blocks (tiny checkpoint, CPU) | Covered by `test_tiny_model_batched_decode_vs_hf` |
| Segmented prefill (`kv_segment_size_buckets`) | CPU only (`test_tiny_model_logits_vs_hf[segmented-ep2]`); untested on a device |
| Prefix caching, chunked prefill without segments | Untested; the factory rejects a chunked prefill without segments |
| Per-head gate (`gating` `per-head`) | CPU only (`test_attention_gate_matches_hf`); no checkpoint with it was run |
| Router logit softcapping | CPU only (`test_router_matches_hf`); Laguna-M.1 does not use it |
| FP8 KV cache, quantized checkpoints | Not supported; the factory rejects them |
| Sliding-window layers, per-layer head counts, partial RoPE | Not supported; the factory rejects them |
| Speculative decoding, LoRA, pipeline parallelism | Not supported |
| Sampled (non-greedy) on-device sampling | Untested |
