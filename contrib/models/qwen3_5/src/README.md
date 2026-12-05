# Qwen3.5 (dense) on vLLM Neuron

This directory holds the Model Runner V2 implementation of the Qwen3.5
checkpoints: dense (`Qwen3_5ForConditionalGeneration`, `model_type: qwen3_5`)
and MoE (`Qwen3_5MoeForConditionalGeneration`, `model_type: qwen3_5_moe`). The
model is served text only.

## Architecture

| Field | Qwen3.5-2B |
|-------|-------|
| Layers | 24: `[linear, linear, linear, full] x 6` |
| Hidden size | 2048, dense SwiGLU MLP 6144 |
| Full attention | GQA, 8 Q heads, 2 KV heads, head_dim 256, sigmoid-gated output, QK norm |
| RoPE | Partial (64 of 256 dims), interleaved mRoPE |
| Linear attention | Gated DeltaNet, 16 key / 16 value heads of 128, conv kernel 4 |
| Norms | Zero-centred RMSNorm (`x * (1 + w)`); gated RMSNorm in DeltaNet |
| Vocabulary | 248320, tied LM head |

The MoE checkpoints have the same decoder with a sparse MLP in every layer:
Qwen3.5-35B-A3B has 40 layers, 256 experts of width 512 (top-8) and a shared
expert of width 512 scaled by `sigmoid(shared_expert_gate(x))`.

## Caches

The factory declares vLLM's hybrid interface, so vLLM plans a hybrid KV cache
and the platform serves the model on Model Runner V2.

- Full-attention layers: paged `(k_cache, v_cache)`, `LayerSpec`.
- DeltaNet layers: `RecurrentLayerSpec` with two FP32 states per sequence, the
  delta-rule memory `[value_heads, head_k_dim, head_v_dim]` first and the conv
  window `[rows, conv_dim]` (`kernel - 1` rows, padded to a whole 8 KB state
  row) second. The layer reads and writes both in one call each with
  `vllm_neuron.functional.recurrent_state` from the recurrent metadata of each
  step. With prefix caching (vLLM's align mode) a prefill also saves the state
  after a 128-token-aligned offset in a second write column (the prompt's last
  block boundary), and a prefix hit resumes from the saved state.
  Pages move between the KV-cache groups, so the state words are written with
  bit 7 clear: a recycled page read back as BF16 K/V is always finite.

## Kernels

`deltanet.py` uses the GDN kernels of `vllm_neuron.functional.gated_delta_net`:
`gdn_conv1d` (conv + SiLU), `gdn_prefill` (chunked delta rule) and
`gdn_decode` (one step, fused gated norm). The torch references in the same
module run when a kernel rejects the shape (for example on CPU). A single-shot
prefill attends in torch, because head_dim 256 is above the flash-attention
kernel limit. A chunked prefill (`kv_segment_size_buckets`) runs nkilib's
`attention_segmented_cte` directly (the plugin's wrapper caps head_dim at 128):
the sequence's pages are gathered into a contiguous BF16 copy behind an identity
block table (blocks of gcd(block, 128) tokens; FP8 values cast unscaled, the
scales go on q and the output), and the kernel's loop over 2048-token prefix
segments stops at the cached length, so a chunk costs what its prefix holds
(`QWEN3_5_PREFILL_ATTN_KERNEL=0` keeps torch). Decode runs nkilib's `attention_block_tkg`
(`NF.attention_decode`: QKV, q/k norm, partial RoPE, paged attention) where it
applies (one KV head per rank, 512-aligned context, and past 8K a page that
divides its 8192-token flash-attention tile; `QWEN3_5_DECODE_ATTN_KERNEL=0`
keeps torch); the output gate and `o_proj` stay in torch.

`moe.py` runs the routed experts on the plugin's MoE functions:
`NF.router`, `NF.build_blockwise_mapping` and `NF.moe_cte` in prefill, the
fused `NF.moe_block_tkg` in decode, and `NF.moe_tkg` for top-k above 8. The
shared expert runs in torch, because the kernels have no sigmoid gate.
With FP8 experts (`convert_checkpoint.py`) decode batches up to 16 run the whole
block but the all-reduce in `kernels/moe_decode_fused.py`: post-attention
RMSNorm, router (top-k, renormalised softmax), the rank's routed experts that
any token selected, and the gated shared expert (`QWEN3_5_DECODE_FUSED=0`
falls back to the torch router and `kernels/moe_tkg_hits*.py`). On
397B-A17B-FP8 (TP 64, EP 8) this took the decode step at 16 requests from
38.5 to 24.7 ms and at 1 request from 16.5 to 12.9 ms.

## Parallelism

- TP over heads. KV heads are replicated when TP exceeds 2.
- Prefill uses sequence parallelism (all-gather in, reduce-scatter out).
- MoE: TP over the expert width, or EP (`enable_expert_parallel` and
  `neuron_config.ep_degree`) with the width sharded inside each EP partition.

## Feature status

| Feature | Status |
|---------|--------|
| Text generation, greedy and sampled | Supported |
| Chunked prefill (segmented, `kv_segment_size_buckets`) | Supported |
| Batched decode | Supported |
| Prefix caching (`--enable-prefix-caching`, align mode) | Supported |
| Speculative decoding (MTP) | Not supported; `mtp.*` weights are not loaded |
| Vision input | Not supported |
| MoE checkpoints (`qwen3_5_moe`), TP and EP | Supported |
