# Vendored NKI kernels (head_dim 256 / 512 decode attention, MoE prefill)

## What is here

| File | What it is |
|---|---|
| `nkilib_d256/attention_block_tkg.py` | Patched copy of nkilib `experimental/transformer/attention_block_tkg.py` |
| `nkilib_d256/attention_tkg.py` | Patched copy of nkilib `core/attention/attention_tkg.py` |
| `nkilib_g4_d512/attention_tkg.py` | Patched copy of nkilib `models/gemma4/attention/attention_tkg.py` (head_dim 512 V-gather cap); only the d512 global path calls it |
| `nkilib_g4_kt/attention_tkg.py` | Patched copy of nkilib `models/gemma4/attention/attention_tkg.py` (partitioned K load by one indirect DMA transpose); the sliding-window path calls it with `GEMMA4_SWA_KT=1` (default) / `all` |
| `swa_decode.py` | Sliding-window decode attention on precomputed Q/K/V: an NKI kernel (d-tiled Q/K transpose, then an nkilib `attention_tkg` on the flat KV buffer) and its torch-side input/output layout. Called by `model.py` for the head_dim 256 layers (`GEMMA4_D256_DECODE`, on by default) and, with `GEMMA4_D512_DECODE=1`, for the head_dim 512 global layers. |
| `prefill_attention.py` | Prefill attention: `nki.jit` + `wrap_nki` call of the **installed** nki-library 2.34 `core/attention/attention_cte` (head_dim <= 512, native GQA, causal / sliding-window mask, prior K/V with a runtime length), as the plugin wrapper calls it but without its head_dim 128 cap. Armin Agha-Ebrahim's approach (see the top-level README, Attribution). The global-layer segmented path (`GEMMA4_PREFILL_GLOBAL_SEG`) calls `nkilib_segcte/` below. |
| `nkilib_swa_cte/attention_cte.py` | nki-library 2.34 `core/attention/attention_cte.py` with sliding-window prefill changes (see "Sliding-window prefill" below). Called for the sliding-window layers' prefill (`GEMMA4_SWA_PREFILL_KERNEL=vendored`, the default). |
| `nkilib_segcte/` | nki-library 2.34 `core/attention/attention_segmented_cte.py` and its two dependencies `fused_segmented_attention.py` / `attention_cte.py`, with the fix that runs every flash-attention section (see "Segmented global prefill" below). Only `prefill_attention_segmented` calls it. |
| `nkilib_mlp_cte_231/` | Unmodified copy of the nki-library **2.31** CTE MLP files (`core/mlp/mlp_cte/*`, `core/mlp/mlp_parameters.py`, nine `core/utils` helpers) from aws-neuron/nki-library tag `2.31` (see Provenance), directory layout kept so the relative imports resolve inside the copy. Only the prefill path uses it. |
| `mlp_cte_231.py` | `@nki.jit` entry point for that copy: the CTE branch of 2.31 `core/mlp/mlp.py` (TKG and MX dropped, `force_cte_mode`). `GEMMA4_MLP_CTE231` (default `auto` = per-rank MLP width <= 672, the 31B at TP=32). Using the 2.31 kernel here is Armin Agha-Ebrahim's choice (see the top-level README, Attribution); the TP=32 profile is in [src/README.md](../README.md#nki-prefill-attention). |
| `decode_torch.py` | The model's PyTorch decode attention (head_dim 512 layers by default, every layer with `GEMMA4_D256_DECODE=0`, the per-step fallback, and the reference of the kernel tests). |
| `decode.py` | Torch-facing wrapper (`wrap_nki`) around the vendored fused `attention_block_tkg`. **A sketch: not called** (no V-norm in that kernel). |
| `nkilib_moe_gelu/moe_cte_utils.py` | Patched copy of nkilib `core/moe/moe_cte/moe_cte_utils.py`: `compute_intermediate_states` gets a GELU / GELU-tanh gate |
| `nkilib_moe_gelu/bwmm_shard_on_block.py` | Patched copy of nkilib `core/moe/moe_cte/bwmm_shard_on_block.py`: absolute imports, so it calls the patched `compute_intermediate_states`, and an `output_dtype` argument (float32 running sum over a token's experts) |
| `moe_prefill.py` | `@nki.jit` entry point and `wrap_nki` call of the vendored `bwmm_shard_on_block` (Gemma 4 26B-A4B prefill experts, `moe.py`) |
| `moe_sel_decode.py` | Opt-in selective decode MoE kernel (Gemma 4 26B-A4B, `GEMMA4_MOE_DECODE=sel`): reads only the routed experts, each once per step, at every decode batch up to 128 tokens; its `emulate()` torch statement and helpers. Not a vendored copy (see Provenance). |

The plugin's `NF.attention_decode` binds the installed nkilib kernel when it is imported. It cannot reach these copies, and it
must not be monkeypatched. That is why `decode.py` has its own `@nki.jit` entry point. Every helper the two files do not change
(QKV, RoPE, output projection, masks, allocator) comes from the installed `nkilib`.

## Sliding-window decode (`GEMMA4_D256_DECODE`, on by default)

| Env | Default | Effect |
|---|---|---|
| `GEMMA4_D256_DECODE` | `1` | `1`: the sliding-window layers (head_dim 256; Gemma 3: every head_dim 256 layer) run decode attention through `swa_decode.py`. `0`: PyTorch path. Global layers (512): see `GEMMA4_D512_DECODE` below. |
| `GEMMA4_D256_KERNEL` | `gemma4` | `gemma4`: `nkilib.models.gemma4.attention.attention_tkg` from the installed nkilib 2.34. `vendored`: `nkilib_d256/attention_tkg.py`. |
| `GEMMA4_D256_PKV` | `auto` | Partitioned K load of the gemma4 kernel: `auto` follows `partitioned_kv_load_recommended` (on at >= 4 folded batches per core), `0`/`1` force it. |
| `GEMMA4_SWA_KT` | `1` | Sliding-window layers, gemma4 kernel: `1` (default) runs `nkilib_g4_kt/attention_tkg.py` wherever the partitioned K load is planned; it gathers each chunk of cache blocks with one indirect DMA transpose instead of one PE transpose and one PSUM copy per block position and d-tile (the 1152-token frame resizes the block to 1, so the stock path issues 64 transposes and 64 copies per folded batch per layer). `all` also requests the partitioned load in every bucket that allows it. `0`: the installed kernel. Same result bit for bit as the stock partitioned load in the simulator and in standalone runs on Trn2 (B = 13 / 24 / 32); inside the served decode graph the 32-sequence bucket rounds differently (see the top-level README, Accuracy). The cache layout, KV write and prefill gather are unchanged. |

- Only attention moves to the kernel. QKV projection, QK-norm, the scale-free V-norm and RoPE stay in torch, and the cache
  write stays `kv_write.write_kv` (the attention kernel does not write the cache). The fused `attention_block_tkg` is not
  used because it has no V-norm.
- Cache reads: the kernel takes the flat KV tensor of the shared buffer (the same object `write_kv` writes) and views it as
  the K and V block pools inside the kernel. The block table goes through the kernel OR-ed with `token & 0`, so the reads
  are ordered after the write. No torch op reads the cache.
- Mask: once, in the kernel, from frame coordinates (`pos - swa_kv_pos_offset`, window start `max(0, pos - W + 1)`).
- Frame: the runner's trimmed SWA table (36 blocks x 32 = 1152 tokens for Gemma 4 31B and 26B-A4B; 640 tokens for E2B / E4B,
  window 512, padded to 768 at LNC2 when the folded batch is odd). The gemma4 kernel gets
  `batch_shard_sprior_max`, so the folded batch (B x KV heads, always even) batch-shards on LNC2 and the frame is used as is.
  The vendored kernel splits the prior across the LNC2 cores for small batches, and needs a multiple of 256 tokens there:
  the table is padded with null blocks to 1280 (`plan_frame`). Both kernels put the active K/V in the last frame slot;
  the runner keeps that slot free of prior tokens.
- Eligibility: bf16 cache, B x S <= 128, S <= 7. Anything else (FP8 cache, larger buckets) takes the PyTorch path.

## Global-layer decode (`GEMMA4_D512_DECODE=1`, head_dim 512)

| Env | Default | Effect |
|---|---|---|
| `GEMMA4_D512_DECODE` | `0` | Opt-in (helps at long contexts only; see the top-level README). `1`: the Gemma 4 full-attention layers (head_dim 512, 1 KV head per rank at TP4) run decode attention through the same `swa_decode.py` kernel, with the gemma4 nkilib kernel. Independent of `GEMMA4_D256_DECODE`. |
| `GEMMA4_D512_SHARD` | `sprior` | LNC2 sharding. `sprior`: the kernel's stock rule (`batch_shard_sprior_max=0`): small folded batches split the table across the two cores (12288 -> 6144 per core, no flash tiling) and combine the softmax across cores. `batch`: `batch_shard_sprior_max` = 2x the table, so even batches batch-shard (each core flash-tiles 8192 + 4096); odd batches still split the table. |
| `GEMMA4_D512_MAX_TOKENS` | `16` | Steps with more decode tokens (B x S) stay on PyTorch. The kernel allocator's SBUF estimate at a 12288 table reaches ~204 KB of 213 KB per partition at 16 tokens (LNC1, simulator). |

- No window: `start_pos_ids` is not passed, so slot `j` is visible when `j < pos`. The table is the full (or
  context-bucketed) table from block 0; the active K/V overwrites the last slot, which `pos < frame` keeps free.
- Partitioned K load is forced off (one KV head per rank: nothing to amortize).
- V is a separate cache plane (V = v_norm(k_raw), K = RoPE(k_norm(k_raw))), so K=V needs nothing special.
- Q is passed unscaled (Gemma 4 scale 1.0).
- Kernel: `nkilib_g4_d512/attention_tkg.py`, the 2.34 gemma4 kernel with one change. The stock kernel batches V block rows
  into one indirect gather up to 128 rows; at d 512 that is 128 KiB per descriptor element, and neuronx-cc 2.29 rejects any
  element above 64 KiB (`NCC_IBVF083`). It happens whenever folds or batches are batched (LNC2 B >= 4 at an 8192 bucket,
  B >= 8 at 4096, LNC1 B >= 4, ...). The copy caps the batch at 64 KiB / (d x 2 B) rows (64 at d 512). d <= 256 is unchanged.
- DMA guard: `dma_elem_plan` / `dma_descriptors_fit` mirror the kernel's sharding, block resize, flash tiles, batch tiles and
  V-gather batching at trace time and compute the largest K and V gather element of each bucket. A config above 64 KiB
  logs one warning ("decode attention kernel refused, PyTorch fallback ...") and takes the PyTorch path
  (`Gemma4Attention._swa_decode_kernel_ok`); `swa_decode_inputs` raises if called with one. The simulator does not model
  DGE descriptor limits, so this is the only check before a compile. Verdicts were checked against neuronx-cc 2.29 compiles
  (`test/unit/test_dma_descriptor_guard.py`).

## MoE prefill (Gemma 4 26B-A4B)

nkilib 2.34 `moe_cte` has branches for SquaredReLU, SiLU and Swish only in `compute_intermediate_states`. With GELU or
GELU-tanh no branch runs, the intermediate tile is never written, and every bf16 `moe_cte` path returns **NaN with no error**
(shard_on_block, shard_on_I and their variants; mainline is not fixed either). The 26B-A4B experts use `gelu_pytorch_tanh`.

- The fix takes the gate op from the library's own `get_nl_act_fn_from_type` (the helper `moe_tkg` and `mlp` use), so SiLU,
  GELU, GELU-tanh, Swish and ReLU all work; SquaredReLU keeps its two-instruction branch, anything else hits the helper's
  `kernel_assert`. SiLU and Swish trace the same instructions as before (the SiLU output is bitwise equal to the stock kernel in
  the simulator). The kernel diff is `nkilib_moe_gelu/patches/moe_cte_utils.gelu.on-2.34.patch`.
- The plugin's `NF.moe_cte` binds the installed kernel (and its CPU fallback raises for GELU-tanh), so `moe_prefill.py` calls the
  vendored `bwmm_shard_on_block` directly through `wrap_nki`; nothing is monkeypatched. Only shard_on_block is vendored.
- Contract: LNC 2 (the kernel strides blocks over two cores and reduces both shards), bf16, `gate_up [E, H_p, 2, I_p]`,
  `down [E, I_p, H_p]` with `H_p % 512 == 0` (the kernel reads whole 512-column tiles; H 2816 unpadded is out of bounds in the
  simulator, so `moe.py` pads to 3072), `I_p >= 128` and `I_p % 16 == 0`, block size 128 (up to 1024 tokens) or 256. Output
  `[T, 2, H_p + E]`; shard 0 holds the sum.
- **Float32 sum over the routed experts** (second change, `bwmm_shard_on_block(output_dtype=...)`). With top-k > 1 the stock
  kernel keeps each token's running sum in the output buffer, allocated in the dtype of `hidden_states`: every expert block
  reads the sum back, adds its contribution and stores it, so a bf16 model rounds each token's sum to bf16 up to top-k times,
  plus once in the two-core reduction. `output_dtype=nl.float32` allocates the accumulating output, the zero tiles of
  `bwmm_output_initialization`, the loaded and zero-initialized `block_old` tiles and the block outputs of
  `compute_block_output` in float32, so the sum, the skipped-token (`skip_token`) loads and stores and the final two-shard
  reduction (`reduce_outputs`, whose staging tile and zero tile follow `output.dtype`) all stay in float32. Expert compute
  (matmuls, activation, the bf16 `compute_dtype` tiles) is unchanged. The default `None` keeps the stock behaviour; the
  non-accumulating output (top-1) is not affected. `moe_prefill.py` passes float32 by default (`GEMMA4_MOE_CTE_ACC=fp32`;
  `bf16` restores the stock rounding for comparison) and returns float32 `[T, H_p]`; `model.py` casts the experts' partial
  sum to the model dtype before the reduce-scatter / all-reduce that combines it with the dense MLP (one bf16 rounding per
  rank instead of one per expert). On the 26B-A4B this is what makes the strict accuracy gate pass (top-level README,
  Accuracy) at unchanged throughput. In the simulator at the 26B-A4B rank shape it lowers the relative L2 error against
  float32 from 4.3e-3 to 2.7e-3 (`test_moe_kernels_sim.py::test_prefill_fp32_accumulation`). The same change is proposed
  upstream.
- Decode uses the stock `moe_tkg` (`NF.moe_tkg`), which already maps GELU-tanh through `get_nl_act_fn_from_type`. Opt-in
  `GEMMA4_MOE_DECODE=sel` uses `moe_sel_decode.py` instead: an on-chip plan (routed flags, prefix count, slot matrix) picks the
  routed experts of the step, each slot's weights come by DMA at a runtime offset and an empty slot's DMA is skipped
  (`oob_mode=skip`), so only routed experts are read whatever the batch. Contract: bf16, `gate_up [E_L, H_p, 2, I_p]`,
  `down [E_L, I_p, H_p]`, `H_p % 256 == 0`, `I_p <= 2048`, `E_L <= 128`, T <= 128, and the shape within the SBUF budget
  (`sbuf_bytes() <= 192 KiB` per partition, an upper bound over all tiles: 88.6 KiB at the 26B-A4B TP 4 shape, 158.2 KiB at
  EP 4; `I_p` 2048 at `H_p` 3072 needs 370 KiB, so `supported()` is False and the layer falls back to the default path),
  bf16 affinities `[T, E]` (POST_SCALE, zero rows route to nothing; on the `sel` path `moe.py` zeroes decode padding rows),
  LNC 1 or 2. Design, NaN-safety argument and measured error in the module docstring.
- Hardware: compiled and ran unchanged on Trn2 (`trn2.3xlarge`) and Trn3 (`trn3-dev1.48xlarge`) with neuronx-cc 2.29, inside the
  26B-A4B model (accuracy and throughput in the top-level README). Standalone on Trn2 it is bitwise deterministic and within
  4.3e-3 relative L2 of an FP32 reference at the 26B-A4B rank shape.
- Padding rows of a prefill bucket must reach the kernel with zero routing weights; `moe.py` masks them (see
  [src/README.md](../README.md#gemma-4-26b-a4b-mixture-of-experts)).

## Sliding-window prefill (`nkilib_swa_cte/`, `GEMMA4_SWA_PREFILL_KERNEL`)

| Env | Default | Effect |
|---|---|---|
| `GEMMA4_SWA_PREFILL_KERNEL` | `vendored` | `vendored`: the sliding-window layers' prefill attention calls `nkilib_swa_cte/attention_cte.py`; `stock`: the installed nki-library kernel (also the fallback when the copy cannot be imported). Full-attention layers always use the installed kernel (or the segmented path). |

At head_dim 256 the installed 2.34 `attention_cte` splits a K range above 5120 keys into flash-attention sections of 4096 keys
(16 K tokens: 4 sections). It skips fully masked K tiles inside a section (causal and sliding window), but its per-section
decision for a Q group is causal only: every 128-query group runs its Q load, memsets, max and sum reductions, the output store
and the next section's output reload and flash merge in every section that lies before it, even when the 1024-token window puts
none of its keys there. Prior K/V tiles (a later chunk of a segmented prefill) are never skipped either, although only the first
`window - 1` queries of a chunk can see a prior key. Profiled on trn2 at the 31B TP4 16K shape, GpSimd was the busiest engine
(71 %, descriptor generation for those output stores and reloads), the tensor engine 42 %.

Changes in the copy (each behind a trace-time switch read from the environment; the defaults are the measured configuration):

| Switch | Default | Change |
|---|---|---|
| `G4_SWA_CTE_SKIP` | `1` | A Q group does per-section work only in sections where one of its K tiles has a visible key (the kernel's own tile test), and the flash merge uses the group's own first / last compute section instead of section 0 / the causal last one. Prior tiles are skipped at trace time for Q groups starting at or after `window - 1`, for any runtime `prior_used_len` (per PV matmul / K tile; a 2048-key PV tile that also holds active keys is never dropped as a whole, see below). The `mm2_sb` memset is dropped where PV accumulates in PSUM. |
| `G4_SWA_CTE_RSEL` | `1` | The window mask through the kernel's existing range_select path (one Vector instruction per tile, reading PSUM) at any window size; stock uses it only for windows <= 128 and copies + two affine_selects above. |
| `G4_SWA_CTE_DGE` | `loads` | Static Q / K / V loads with `dge_mode=none` (descriptors built before execution instead of by GpSimd). `none` also moves the output store and reload; `hwdge` / `mixed` / `default` are the other measured settings. The fp32 -> bf16 output store cannot use hardware DGE (`NCC_IBIR098`). |
| `G4_SWA_CTE_CAP` | `1` | On the causal-diagonal K tile, compute only up to the last causally visible key, as the stock kernel already does without a window. This drops masked keys from MM1 / exp / transpose, so it changes rounding (the only switch that does). |

**Window-512 fix.** The first version of the copy (md5 `0ab70562...`) also dropped a whole 2048-key PV tile for such a Q group
when the tile's first keys were prior keys. The prior is padded to 512 keys, so with a prior narrower than 1024 keys (window
512: the model's trailing prior is 17 blocks of 32 = 544 tokens -> 1024) PV tile 0 holds the prior **and** active keys 0..1023.
For Q groups 4..7 of every later chunk (queries 512..1023, which see no prior key but active keys in that tile) the tile was
the last one with PV work, so no tile evicted their PSUM sum: those 512 rows came back wrong in every sliding layer of every
chunk after the first. Window 1024 (prior 1040-1152 -> 1536) leaves only 512 active keys in tile 0, and every Q group past
`window - 1` has PV work in a later tile, so it was not affected. The fixed copy gates only the individual prior matmuls
(no work added: bit-identical to the first version at window 1024 and without a prior, simulator).
`test_prefill_swa_cte_sim.py::test_window512_chunk_with_trailing_prior_regression` fails on the first version.

These switches are read when the kernel is traced and are **not part of the compile-cache key** (neither is
`_SEG_MAX_QUERIES` in `prefill_attention.py`): a server started with a different setting reuses the NEFFs compiled under the
old one. After changing any of them, start from a fresh `VLLM_CACHE_ROOT` and check that the prefill NEFF md5 changed. The
resolved set is logged once at startup ("trace-time switches (not in the compile-cache key): ...", from
`prefill_attention.resolved_switches()`).

With `G4_SWA_CTE_CAP=0` the output equals the installed kernel's bit for bit in the simulator (every switch combination, 15
shapes); with the default it is within a few bf16 ulps of it and has the same error against an fp32 reference
(`test/unit/test_prefill_swa_cte_sim.py`).

Kernel time on trn2 (standalone, one rank of Gemma 4 31B, LNC2, neuron-explorer capture with real inputs, mean of 2 runs, us):

| Shape (q heads / kv heads per rank) | installed 2.34 | copy | change |
|---|---:|---:|---:|
| 8 / 4 (TP4), 16384 queries | 4312 | 2473 | -43 % |
| 8 / 4, 8192 | 1569 | 1185 | -24 % |
| 8 / 4, 4096 | 617 | 545 | -12 % |
| 8 / 4, 8192-query chunk + 1056-token windowed prior | 2513 | 1380 | -45 % |
| 8 / 4, 4096-query chunk + prior | 1106 | 746 | -33 % |
| 2 / 1 (TP16), 16384 | 1087 | 635 | -42 % |
| 2 / 1, 8192-query chunk + prior | 651 | 369 | -43 % |
| 1 / 1 (TP32), 16384 | 487 | 328 | -33 % |
| 1 / 1, 8192-query chunk + prior | 321 | 199 | -38 % |

Sliding-window attention is a small part of the time to first token, so in the model the gain is 1-6 % (top-level README,
Performance and Accuracy).

## Segmented global prefill (`nkilib_segcte/`)

- **Issue in the installed nki-library 2.34 `attention_segmented_cte`:** `attention_cte` splits a K range longer than
  `10240 // ceil(head_dim / 128)` keys into flash-attention sections of `8192 // ceil(head_dim / 128)` keys (2048 at head_dim
  512). The 2.34 segmented kernel runs only the first section of each K/V span it holds in SBUF (the chunk's own K/V, or one
  prior segment), and its SBUF-K/V `attention_cte` passes re-read the first section. There is no error. At head_dim 512 every
  chunk longer than 2560 tokens is wrong from row 2048 on (simulator, one call: T 3072 / 4096 / 8192 give 1020-6113 wrong rows,
  relative error 0.5-1.1).
- **Fix:** the copy runs sections 1.. after each fused `_run_groups` call, with their own SBUF K/V slice and fresh attention
  buffers, and gives each section of an SBUF-K/V `attention_cte` call its own slice. This is the same change as the nki-library
  mainline fix "Run every flash-attention section in segmented CTE", backported to tag 2.34. Fork branch:
  `github.com/jimburtoft/nki-library` `segmented-cte-long-query` (base tag `2.34`); the kernel diff is
  `nkilib_segcte/patches/segmented-cte-all-sections.on-2.34.patch`.
- **How the model calls it:** one call per chunk (`GEMMA4_PREFILL_SEG_KERNEL=vendored`, the default), up to the copy's SBUF
  limit. Its per-call buffers grow with the query count: at head_dim 512 a call holds at most 6144 queries (8192 when one
  folded head at LNC2 takes the kernel's sequence split, i.e. TP32), then the allocator runs past the 212,984 bytes per
  partition (simulator high-water 197-210 KB at 6144-8192 queries; on trn2 the TP16 long-tier chunk, 2 q heads x 8192 queries,
  fails to compile with `NCC_INLA001 Allocated memory out of bound scratch_sb (128x234720)`). Longer chunks go in equal query
  slices (`segmented_query_step`, slice `s` sees `cached + s` prior tokens): TP16 8192 -> 2 x 4096 (trn2 standalone at prior 55,296: compiles,
  same max error vs an fp32 reference as the stock kernel's 4 x 2048 slices, 1.3e-4). The limit table is `_SEG_MAX_QUERIES` in
  `prefill_attention.py`, pinned by `test_fixed_kernel_sbuf_limit`. With
  `GEMMA4_PREFILL_SEG_KERNEL=stock` the installed kernel is used instead, one call per 2048-query slice (slice `s` sees
  `cached + s` prior tokens), which keeps every span inside one section and gives the same result.
- **Simulator:** at the failing shapes (head_dim 512, chunk 3072 / 4096 / 8192, prior 0 to 55,296, LNC 1 and 2) the copy matches
  an fp32 reference to 0.0035-0.0037 relative error per row (the stock floor at one section); on 10 single-section shapes
  (head_dim 512 / 256 / 128) its output is bit-identical to the installed kernel. Tests: `test/unit/test_prefill_global_seg_sim.py`
  (the copy single-shot, the stock kernel sliced, the stock kernel single-shot as a negative control).
- **Delete** `nkilib_segcte/` and the slicing once a released nki-library runs every section (its
  `fused_segmented_attention.py` defines `_run_later_sections`); `test_installed_kernel_still_needs_the_copy` then fails.

## Provenance

- Base: [aws-neuron/nki-library](https://github.com/aws-neuron/nki-library) tag **2.34**, the version bundled with nki 0.8.0 / Neuron
  SDK 2.34. md5 of the unmodified 2.34 files (they equal the installed copies):
  - `core/attention/attention_tkg.py`: `ed3750d26448c5e7951b67d65ad459be`
  - `experimental/transformer/attention_block_tkg.py`: `4f2dd863dd190296caa48873cc315ca7`
  - `models/gemma4/attention/attention_tkg.py`: `22a334797d29ca161e7b2c561ad05cd0` (base of `nkilib_g4_d512/` and `nkilib_g4_kt/`)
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
  5. `nkilib_g4_d512/attention_tkg.py` (not on the branch; marker `gemma4 contrib patch`): `_compute_pv_matmul_and_store` caps
     `V_CAP` at `64 KiB / (d_head x dtype bytes)` rows.
  6. `nkilib_g4_kt/attention_tkg.py` (not on the branch; marker `gemma4 contrib patch`): with `partitioned_kv_load` on a 2-byte
     cache, `_load_k_prior_partitioned` issues one indirect `dma_transpose` per chunk of caller blocks (each block viewed as
     `block_len * n_d_tiles` rows of 128), then `n_d_tiles x resized_block_len` strided copies into the stock `k_sb` ordering.
     `_load_partitioned_k_blk_table` adds a uint32 index copy (-1 -> block 0, masked; rows padded to a multiple of 16).
- Vendoring edits (the only differences from the branch files):
  - a provenance header;
  - relative imports rewritten to absolute `nkilib.*`, except that `attention_block_tkg` imports `attention_tkg` from the
    vendored sibling.

  Callers with `d_head <= 128` take the stock code paths.
- Delete these copies once a released nkilib carries the changes. Check for the markers above in the installed module.
- `nkilib_moe_gelu/`: same base (tag 2.34). md5 of the unmodified 2.34 files (equal to the installed copies):
  `core/moe/moe_cte/moe_cte_utils.py` `5b261d4678c04b8b5241d270ba8ce075`, `core/moe/moe_cte/bwmm_shard_on_block.py`
  `0debadc6717a645fc84a26099afe096d`. After only the kernel patch, `moe_cte_utils.py` is `7a25ec594318404bce13390ea3c25833`.
  Vendored files (patch plus relative imports rewritten to absolute `nkilib.*`, and `bwmm_shard_on_block` importing
  `compute_intermediate_states` from the sibling): `moe_cte_utils.py` `4eefae66d7dde00b83a4e2ff06ce8a9f`,
  `bwmm_shard_on_block.py` `c675e2caa25769e7943a1c9beee2a45d` before the float32-sum change,
  `5984a03fba09e655160294dc6dc1cf78` after it (the `output_dtype` argument, its docstring, the output allocation and the
  three `block_old` tiles that now follow `output.dtype`). Delete the directory once an SDK ships an nkilib whose
  `compute_intermediate_states` calls `get_nl_act_fn_from_type` (`test_moe_kernels_sim.py::test_installed_kernel_has_no_gelu`
  then fails) and whose `bwmm_shard_on_block` can accumulate in float32; until the second change is released, keep at least
  the `bwmm_shard_on_block` copy.
- `moe_sel_decode.py` is not a copy of a library kernel. Its static slot loop with out-of-range-skipped expert DMAs follows the
  pattern of TrnRT ([RunanywhereAI/trnrt](https://github.com/RunanywhereAI/trnrt), Apache-2.0, commit `0633bf3`:
  `trnrt/kernels/moe_dedupe.py` `moe_tiles_pairs_v1` and `trnrt/kernels/shell.py` `dma_slot`, `kernel_rev`); the code is
  written for the Gemma 4 GeGLU experts. `kernel_rev()` (a CRC of the module source) is passed as a static kernel argument so
  that an edit of the file changes the compiled kernel's cache entry.

- `nkilib_segcte/`: base tag **2.34**. md5 of the unmodified 2.34 files (equal to the installed copies):
  `core/attention/attention_segmented_cte.py` `2373e15d4e23a8f436b355eefd4735fe`, `core/attention/fused_segmented_attention.py`
  `aa55ba14f3ff7617015351e7f913746c`, `core/attention/attention_cte.py` `febb82ac51f193ccbd5f11b41aa80dea`. After only the
  kernel patch (fork commit `60a9db5`): `fused_segmented_attention.py` `51b8d2abaef5474805283426626e4254`, `attention_cte.py` `620a5c289f43e0f10617ae7cc4938713`;
  `attention_segmented_cte.py` is not patched. Vendoring edits: a two-line provenance header and `..utils` imports rewritten to
  `nkilib.core.utils` (sibling imports stay relative). Vendored files: `attention_segmented_cte.py` `229f92c553f6c9c80be935298ce763a4`,
  `fused_segmented_attention.py` `7c365e498bade8c0c20bb5d624f50097`, `attention_cte.py` `729961b1b303ee4788409d393c57b875`.

- `nkilib_swa_cte/`: base tag **2.34**, `core/attention/attention_cte.py` `febb82ac51f193ccbd5f11b41aa80dea` (equal to the installed
  copy). Vendoring edits: a two-line provenance header and `..utils` imports rewritten to `nkilib.core.utils`; kernel changes are
  marked `gemma4 contrib` (helpers `_g4_*` at the end of the file). Vendored file md5: `5b6212d7366794e33d2cd4dd43eb9527` (before the window-512 fix below: `0ab705625b643cb2779b7ee5cb3798d4`). Delete the directory once a
  released nki-library skips sliding-window flash sections per Q group.

- `nkilib_mlp_cte_231/`: [aws-neuron/nki-library](https://github.com/aws-neuron/nki-library) tag **2.31** (a lightweight tag on
  commit `ee20d3f23edf62ff29781e778ffcc70d51873e44`, from `git ls-remote https://github.com/aws-neuron/nki-library.git
  refs/tags/2.31`), files under `src/nkilib_src/nkilib/` of the tag. The 21 kernel files are **unmodified**: each md5 below
  equals the file at the tag (compared with a checkout of the tag). The five `__init__.py` files are package markers of this
  copy (one docstring line or the SPDX line), not the tag's; the entry point is `mlp_cte_231.py` (the CTE branch of the tag's
  `core/mlp/mlp.py`, TKG and MX dropped). Re-check with `md5sum` against `git clone --branch 2.31
  https://github.com/aws-neuron/nki-library`:

  | File (under `nkilib_mlp_cte_231/` and `src/nkilib_src/nkilib/`) | md5 |
  |---|---|
  | `core/mlp/mlp_cte/mlp_cte.py` | `a9b745f9cac3f66eb6865cac30fc1a93` |
  | `core/mlp/mlp_cte/mlp_cte_allocation.py` | `997e466265f8ac1c1f82ce7599784648` |
  | `core/mlp/mlp_cte/mlp_cte_constants.py` | `19007cd66461e1738247104b76409e60` |
  | `core/mlp/mlp_cte/mlp_cte_norm.py` | `2b811cf2513e7fd5cc81b3f456e4cce2` |
  | `core/mlp/mlp_cte/mlp_cte_projection.py` | `8aa89658c4cf852c3441b73ac31c8ac1` |
  | `core/mlp/mlp_cte/mlp_cte_quantization.py` | `5db941842e4dedefae185caae05ff588` |
  | `core/mlp/mlp_cte/mlp_cte_sharding.py` | `4b38e94e550a3b96b37dab960d665013` |
  | `core/mlp/mlp_cte/mlp_cte_tensor_io.py` | `42dff651d9373fc857c725835c4b7ca0` |
  | `core/mlp/mlp_cte/mlp_cte_tile_info.py` | `3827a1c849f7d7e0e05af0e0a4b7a928` |
  | `core/mlp/mlp_cte/mlp_cte_transpose.py` | `8b537e125a67543a62e4495be910be1a` |
  | `core/mlp/mlp_cte/mlp_cte_utils.py` | `c51cde45779b5a57c8875ae52e170525` |
  | `core/mlp/mlp_parameters.py` | `7041bb331ebb4a365eecbae9f7f37510` |
  | `core/utils/allocator.py` | `0031d5f9bcaed5d4c2365bae272b1127` |
  | `core/utils/common_types.py` | `12cc7f4967e365438c84b4932922ec3c` |
  | `core/utils/kernel_assert.py` | `77ce261e208d2f710fe89e4d244554ba` |
  | `core/utils/kernel_helpers.py` | `c82cc307c7766abc9c275a9561d46f6b` |
  | `core/utils/logging.py` | `f2cce8ea7ec45e7e7c127d4113c4372c` |
  | `core/utils/tensor_view.py` | `a48ff8a2d8eff0f2f255c70b5d2dc90a` |
  | `core/utils/tile_info.py` | `0077358eb3a463e5516bc241fe857eb7` |
  | `core/utils/tiled_range.py` | `9769054290d8e3df5b5e3b237649b828` |
  | `core/utils/tree_logger.py` | `27ccce35c8cb7a69c2773b8aedc57c9e` |

## Licence

nki-library is Apache-2.0. The vendored kernel files keep its copyright and licence header unchanged at the top. The contrib itself
is Apache-2.0 (`SPDX-License-Identifier` in each new file).

## Tests

`test/unit/test_swa_decode_sim.py` checks `swa_decode.py` against `decode_torch.py` (the model's own decode math) on the
flat buffer, at LNC1/LNC2, batch 1/3/4, both kernels, trimmed frame with nonzero `swa_kv_pos_offset`.
`test/unit/test_e_variants_decode_sim.py` runs both decode attention paths at the E2B / E4B per-rank shapes (window 512 on a
640-token frame, 1 or 2 KV heads, head_dim 512 with V != K) and the DMA guard over their serving buckets.
`test/unit/test_moe_kernels_sim.py` runs the vendored MoE prefill kernel and the stock `moe_tkg` with GELU-tanh at the 26B-A4B
TP=4 rank shape (H 3072, 128 experts, top-8, I 176) against NumPy, and checks the SiLU output against the stock kernel.
`test/unit/test_prefill_swa_cte_sim.py` runs the vendored sliding-window `attention_cte` against the installed kernel and an fp32
reference at the 31B TP4 / TP16 / TP32 sliding-layer shapes (single-shot, multi-section, chunk with a windowed prior, LNC1 / LNC2).
`test/unit/test_d256_kernels_sim.py` runs on the NKI CPU simulator (`NKI_SIMULATOR=1`, target trn2) and skips otherwise. It needs
`nki` and `nkilib` but not vLLM (`pytest --noconftest`). Simulator results are development evidence only; correctness and
performance still have to be shown on trn2 hardware.
