# Vendored NKI kernel: gated attention decode

`kernels/attn_gate_tkg.py` is a copy of nkilib's fused decode attention block, with Muse-Glimmer's sigmoid output gate added
inside the kernel.

| | |
|---|---|
| Source | [`aws-neuron/nki-library`](https://github.com/aws-neuron/nki-library), tag `2.34` (commit `a5b409a4225a`), `src/nkilib_src/nkilib/experimental/transformer/attention_block_tkg.py` |
| Called by | `gate_decode.py` (`gated_attention_decode`, wrapped with `wrap_nki`), from the decode path of `model_bf16.py` when `MUSE_GLIMMER_DECODE_FUSE=gate` (the default) and the decode batch is at least `MUSE_GLIMMER_DECODE_FUSE_GATE_MIN_BS` |
| Everything else | QKV, RoPE, masks, `attention_tkg`, the output projection and the allocator come from the installed `nkilib` |

## Changes from upstream (about 100 lines)

1. Relative imports (`from ...core...`, `from .attention_block_tkg_sharding ...`) are absolute (`from nkilib...`),
   because the copy lives outside the nkilib package.
2. Three keyword-only arguments: `W_gate` (`[H, q_heads * d_head]` in HBM), `W_gate_scale` (FP8 ROW scales, unused by
   the model) and `gate_dq` (a Python float folded into the gate). When `W_gate` is set, the kernel computes
   `sigmoid(X_norm @ W_gate)` with nkilib `qkv` before attention, so its weight DMA overlaps the KV reads. It then
   multiplies the attention output by it before `output_projection_tkg`:
   `out = (attn * sigmoid(X_norm @ W_gate) * gate_dq) @ W_out`.
   The gate path requires the in-kernel output projection, `B * S_tkg <= 128`, `d_head <= 128` and no KVDP / CP;
   it asserts otherwise.

Without `W_gate` the kernel is the upstream kernel.

The file is not reformatted (`ruff.toml` in this directory excludes it from `ruff format` and turns off the lint rules nkilib style trips), so `diff` against the upstream file shows only the changes
above. The plugin's `vllm_neuron.functional.attention_decode` binds the installed nkilib kernel and cannot reach this
copy, which is why `gate_decode.py` wraps it itself. Nothing in nkilib is patched at runtime.

To update it to a new nkilib release: copy the new upstream file, re-apply the two changes, and run the trn2
integration test (`test/integration/test_model_optimized.py`).
