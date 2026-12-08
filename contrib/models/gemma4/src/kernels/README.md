# Vendored NKI kernels (head_dim 256 decode)

## What is here

| File | What it is |
|---|---|
| `nkilib_d256/attention_block_tkg.py` | Patched copy of nkilib `experimental/transformer/attention_block_tkg.py` |
| `nkilib_d256/attention_tkg.py` | Patched copy of nkilib `core/attention/attention_tkg.py` |
| `decode.py` | Torch-facing wrapper (`wrap_nki`) around the vendored `attention_block_tkg`. **A sketch: the model does not call it yet.** |

The plugin's `NF.attention_decode` binds the installed nkilib kernel when it is imported. It cannot reach these copies, and it
must not be monkeypatched. That is why `decode.py` has its own `@nki.jit` entry point. Every helper the two files do not change
(QKV, RoPE, output projection, masks, allocator) comes from the installed `nkilib`.

## Provenance

- Base: [aws-neuron/nki-library](https://github.com/aws-neuron/nki-library) tag **2.34**, the version bundled with nki 0.8.0 / Neuron
  SDK 2.34. md5 of the unmodified 2.34 files (they equal the installed copies):
  - `core/attention/attention_tkg.py`: `ed3750d26448c5e7951b67d65ad459be`
  - `experimental/transformer/attention_block_tkg.py`: `4f2dd863dd190296caa48873cc315ca7`
- Patches: branch `gemma3-trn2-perf-2.34` of `github.com/jimburtoft/nki-library`, rebased from `gemma3-trn2-perf-2.33`. Its
  `GEMMA3_TRN2_PATCHES.md` describes them:
  1. `attention_block_tkg`: in-kernel output projection for `d_head = n * 128`. Marker: `SUPPORTS_D256_OUT_PROJ`.
  2. `attention_block_tkg`: in-kernel block-KV cache update for `d_head = n * 128` (bf16, non-transposed K cache), plus B > 128
     Q/K tiling on the d-tiled path. Marker: `SUPPORTS_D256_BLOCK_KV_UPDATE`.
  3. `attention_block_tkg`: multi-KV-head V extraction at `S_tkg == 1` with one DMA per batch tile.
     `NKILIB_ABT_V_EXTRACT_PER_HEAD=1` restores the per-head copy.
  4. `attention_tkg`: on the PE-transpose K path, the `d_head > 128` block-KV decode stitches the active-token K/V once per group
     of batches. Marker: `D_TILED_STITCH`. `NKILIB_ATTN_TKG_D_TILED_STITCH_BYTES=0` restores the per-batch stitch. 2.34 added
     `append_active_kv`, so the active KV gets its own tile. The group stitch overwrites the tail slot, so it is off whenever
     2.34 takes the append path.
- Vendoring edits (the only differences from the branch files):
  - a provenance header;
  - relative imports rewritten to absolute `nkilib.*`, except that `attention_block_tkg` imports `attention_tkg` from the
    vendored sibling.

  Callers with `d_head <= 128` take the stock code paths.
- Delete these copies once a released nkilib carries the changes. Check for the markers above in the installed module.

## Licence

nki-library is Apache-2.0. The two kernel files keep its copyright and licence header unchanged at the top. The contrib itself
is Apache-2.0 (`SPDX-License-Identifier` in each new file).

## Tests

`test/unit/test_d256_kernels_sim.py` runs on the NKI CPU simulator (`NKI_SIMULATOR=1`, target trn2) and skips otherwise. It needs
`nki` and `nkilib` but not vLLM (`pytest --noconftest`). Simulator results are development evidence only; correctness and
performance still have to be shown on trn2 hardware.
