# SPDX-License-Identifier: Apache-2.0
"""Prefill (context-encoding) attention for head_dim 128, 256 and 512 through nkilib ``attention_cte``.

The plugin's ``NF.flash_attention`` caps head_dim at 128 (``MAX_HEAD_DIM`` in
``vllm_neuron/functional/attention/attention_cte.py``) and sends Gemma's 256 / 512 to its PyTorch path. Gemma 3 27B
(head_dim 128) also uses this module rather than the wrapper, so every checkpoint has one prefill path with the same
segmented-prior and sliding-window handling (the Gemma 3 scale ``query_pre_attn_scalar ** -0.5`` is folded into Q). The nkilib 2.34
kernel itself takes head_dim up to 512 (d-tiled QK, flash sections of ``8192 // ceil(d / 128)`` keys), native GQA,
the causal and sliding-window masks, and a prior K/V with a runtime length (its prefix-caching inputs). This module
calls the installed kernel the way the plugin wrapper does (``nki.jit`` + ``wrap_nki``, scale folded into Q,
``softmax_dtype=float32``), without patching the plugin. The global-layer segmented path (``GEMMA4_PREFILL_GLOBAL_SEG``)
calls a vendored, fixed copy of ``attention_segmented_cte`` (``nkilib_segcte/``); the sliding-window layers call
``nkilib_swa_cte/`` (``GEMMA4_SWA_PREFILL_KERNEL``, default ``vendored``); everything else is the installed nkilib.

Three uses:

- first chunk / single-shot prefill: Q, K, V of the chunk only (``prior=None``);
- a later chunk (segmented prefill, ``kv_segment_size > 0``): this chunk's K/V as the active part, and the earlier
  tokens read from the paged cache as the prior. ``prior_used_len`` (a device tensor) masks the unused tail.
- packed prefill (plugins that pack several whole prompts into one step): the step's Q/K/V with per-token
  ``bound_min`` / ``bound_max`` (the kernel's sequence-packing inputs), so each token attends only its own prompt.

Sliding-window layers read only a trailing window of the prior (``trailing_window_blocks``): a static number of blocks
(``ceil(window / block) + 1``) starting at a runtime block offset, so a chunk at position 60K still reads ~1K tokens
per sliding layer instead of the whole table. The mask is shift-invariant: with the prior starting at token
``start * block``, ``prior_used_len = cached - start * block`` and the kernel's relative positions give the same
window as absolute ones. Full-attention layers read the whole table (static width = the block table's).

This prefill design (attention_cte at d 256 / 512 with a windowed prior for the sliding layers) is Armin
Agha-Ebrahim's approach (GitHub ``arminagha1234-aws``, used with permission), implemented here on this contrib's flat
paged cache.
"""

import os

import torch

__all__ = [
    "attention_cte_kernel",
    "attention_cte_swa_kernel",
    "attention_segmented_cte_kernel",
    "attention_segmented_cte_stock_kernel",
    "global_segmented_supported",
    "prefill_attention_segmented",
    "prefill_attention",
    "prefill_kernel_for",
    "prefill_kernel_supported",
    "segmented_query_step",
    "trailing_window_blocks",
    "prior_block_ids",
    "resolved_switches",
]

# Kernel limits we rely on (nkilib 2.34 core/attention/attention_cte.py: _MAX_HEAD_DIM = 512; batch here is the
# folded query-head count of one rank).
MAX_HEAD_DIM = 512
MAX_HEADS = 512

# K layout passed to the kernel: "0" (default) = [heads, d, S] like the plugin wrapper (K transposed in torch),
# "1" = [heads, S, d] (the kernel transposes on load).
_TP_K = os.environ.get("GEMMA4_PREFILL_TPK", "0").strip() == "1"

try:
    import nki
    from nkilib.core.attention.attention_cte import attention_cte as _attention_cte

    attention_cte_kernel = nki.jit()(_attention_cte)
except ImportError:  # pragma: no cover - no nki in this environment
    attention_cte_kernel = None

# Sliding-window layers: nkilib_swa_cte/ is the 2.34 attention_cte with sliding-window changes (see kernels/README.md,
# "Sliding-window prefill"): per (Q group, flash section) work only where the window has a key in the section, prior tiles
# skipped for queries past the window, one range_select for the window mask, static Q/K/V load descriptors and the
# causal-diagonal cap (the only change that rounds differently: a few bf16 ulps, simulator).
# GEMMA4_SWA_PREFILL_KERNEL: "vendored" (default) or "stock" (the installed kernel). Full-attention layers always use stock.
_SWA_KERNEL = os.environ.get("GEMMA4_SWA_PREFILL_KERNEL", "vendored").strip().lower()
if _SWA_KERNEL not in ("vendored", "stock"):
    raise ValueError(
        f"GEMMA4_SWA_PREFILL_KERNEL must be 'vendored' or 'stock', got {_SWA_KERNEL!r}"
    )
try:
    from .nkilib_swa_cte.attention_cte import attention_cte as _attention_cte_swa

    attention_cte_swa_kernel = nki.jit()(_attention_cte_swa)
except ImportError:  # pragma: no cover - no nki / nkilib
    attention_cte_swa_kernel = None


def prefill_kernel_for(sliding_window):
    """The attention_cte kernel a layer calls: the vendored sliding-window copy when selected, else the installed one."""
    if (
        sliding_window
        and _SWA_KERNEL == "vendored"
        and attention_cte_swa_kernel is not None
    ):
        return attention_cte_swa_kernel
    return attention_cte_kernel


# attention_segmented_cte: the installed nkilib 2.34 copy computes only the first flash-attention section of a K/V span
# that is longer than 10240 // ceil(d / 128) keys (sections of 8192 // ceil(d / 128): 2048 keys at d 512), with no assert;
# at d 512 that is any chunk longer than 2560 tokens (simulator: T 3072 / 4096 give wrong rows from row 2048 on).
# nkilib_segcte/ is the 2.34 kernel with the upstream fix (every section runs; see kernels/README.md), called single-shot.
# GEMMA4_PREFILL_SEG_KERNEL: "vendored" (default) or "stock" (installed kernel, called per 2048-query slice).
try:
    from nkilib.core.attention.attention_segmented_cte import (
        attention_segmented_cte as _attention_segmented_cte_stock,
    )

    attention_segmented_cte_stock_kernel = nki.jit()(_attention_segmented_cte_stock)
except ImportError:  # pragma: no cover - no nki / older nkilib
    attention_segmented_cte_stock_kernel = None
try:
    from .nkilib_segcte.attention_segmented_cte import (
        attention_segmented_cte as _attention_segmented_cte_fixed,
    )

    attention_segmented_cte_fixed_kernel = nki.jit()(_attention_segmented_cte_fixed)
except ImportError:  # pragma: no cover - no nki / nkilib
    attention_segmented_cte_fixed_kernel = None
_SEG_KERNEL = os.environ.get("GEMMA4_PREFILL_SEG_KERNEL", "vendored").strip().lower()
if _SEG_KERNEL not in ("vendored", "stock"):
    raise ValueError(
        f"GEMMA4_PREFILL_SEG_KERNEL must be 'vendored' or 'stock', got {_SEG_KERNEL!r}"
    )
_SEG_USE_FIXED = (
    _SEG_KERNEL == "vendored" and attention_segmented_cte_fixed_kernel is not None
)
attention_segmented_cte_kernel = (
    attention_segmented_cte_fixed_kernel
    if _SEG_USE_FIXED
    else attention_segmented_cte_stock_kernel
)

# Global-layer (full-attention) segmented chunks through nkilib attention_segmented_cte instead of attention_cte with the
# whole-table prior. attention_cte's work is set by the STATIC prior width (the block table's): every chunk of a long prompt
# pays for the whole table, the first one included. attention_segmented_cte walks the prior in segments with a runtime trip
# count (prior_used_len), so a chunk pays for the tokens cached so far. Measured standalone on trn2 (one global layer, one
# rank): TP4 4096-token chunk at a 63488-token table 33.6 ms with attention_cte at any cached length vs 3.6 ms (4K cached) with
# the segmented kernel; TP32 8192-token chunk at a 65536-token table, 24K cached: 10.4 vs 4.2 ms.
# GEMMA4_PREFILL_GLOBAL_SEG: "1" on (default), "0" off (attention_cte over the whole table on every chunk).
_GLOBAL_SEG = os.environ.get("GEMMA4_PREFILL_GLOBAL_SEG", "1").strip() == "1"
# The gathered sequence is handed to the kernel as pages of _SEG_BLOCK tokens with an identity block table (any cache
# page size works: chunk starts are multiples of 128); the kernel reads _SEG_SIZE prior tokens per iteration (2048 is its
# limit at head_dim > 256).
_SEG_BLOCK = 128
_SEG_SIZE = 2048
# SBUF budget of the fixed copy: its buffers grow with the queries of one call, and at head_dim 512 a call over 6144
# queries overflows the 212,984 bytes per partition (simulator allocator high-water, test_prefill_global_seg_sim.py; on
# trn2 the TP16 8192-query chunk fails to compile with NCC_INLA001 "Allocated memory out of bound scratch_sb"). One folded
# head at LNC2 (TP32) takes the kernel's sequence-split path, which fits 8192. Longer chunks are called in equal query
# slices (slice s sees cached + s prior tokens, as the stock path does), which gives the same causal attention.
# head_dim -> (max queries per call, the same for one folded head at LNC2).
_SEG_MAX_QUERIES = {128: (16384, 16384), 256: (8192, 16384), 512: (6144, 8192)}


def resolved_switches() -> str:
    """The trace-time prefill kernel switches as resolved in this process, for the startup log. ``G4_SWA_CTE_*`` and
    ``_SEG_MAX_QUERIES`` are read when the kernels are traced and are not part of the compile-cache key: after changing
    them, start from a fresh ``VLLM_CACHE_ROOT`` (kernels/README.md)."""
    swa = "unavailable"
    if attention_cte_swa_kernel is not None:
        from .nkilib_swa_cte import attention_cte as _m

        swa = f"SKIP={int(_m._G4_SWA_SKIP)} RSEL={int(_m._G4_SWA_RSEL)} DGE={_m._G4_SWA_DGE} CAP={int(_m._G4_SWA_CAP)}"
    return (
        f"swa_kernel={_SWA_KERNEL} G4_SWA_CTE[{swa}] seg_kernel={_SEG_KERNEL}"
        f"{'' if _SEG_USE_FIXED or _SEG_KERNEL == 'stock' else ' (vendored unavailable: stock)'}"
        f" global_seg={int(_GLOBAL_SEG)} seg_max_queries={_SEG_MAX_QUERIES}"
    )


def segmented_query_step(
    tokens: int, head_dim: int, num_q_heads: int, lnc: int, fixed: bool | None = None
) -> int:
    """Query-slice length of one ``attention_segmented_cte`` call (``tokens`` = one call per chunk)."""
    fixed = _SEG_USE_FIXED if fixed is None else fixed
    if not fixed:
        return _SEG_SIZE
    multi, single = _SEG_MAX_QUERIES[max(128, -(-head_dim // 128) * 128)]
    limit = single if (lnc == 2 and num_q_heads == 1) else multi
    if tokens <= limit:
        return tokens
    n = -(-tokens // limit)
    return -(-tokens // (n * _SEG_BLOCK)) * _SEG_BLOCK


def global_segmented_supported(head_dim: int, tokens: int, width: int) -> bool:
    """Static check for the segmented global-layer path (``GEMMA4_PREFILL_GLOBAL_SEG``); width = gathered tokens."""
    return (
        _GLOBAL_SEG
        and attention_segmented_cte_kernel is not None
        and head_dim <= MAX_HEAD_DIM
        and head_dim % 128 == 0
        and tokens % _SEG_BLOCK == 0
        and width % _SEG_BLOCK == 0
        and width >= tokens
    )


def prefill_attention_segmented(
    launch,
    q,
    k_all,
    v_all,
    prior_used_len,
    scale: float,
    slice_queries=None,
    lnc: int = 2,
):
    """Causal full attention of one chunk through ``attention_segmented_cte`` over a gathered, contiguous sequence.

    launch: ``wrap_nki(attention_segmented_cte_kernel)[lnc]`` (``nki.simulate(...)`` in tests).
    q: ``[Nh, T, d]`` (heads kv-major). k_all, v_all: ``[Nkv, P, d]``, the request's cache rows in sequence order, gathered
    after this step's cache write: the earlier tokens at ``[0, prior_used_len)``, this chunk's own rows at
    ``[prior_used_len, prior_used_len + T)``, anything after is never read unmasked. prior_used_len: ``[1]`` int32, a
    multiple of 128 (segmented-prefill chunk starts are). The kernel computes over the cached tokens only (runtime trip
    count over 2048-token prior segments) and reads the chunk's K/V from page ``prior_used_len // 128``. slice_queries:
    None = follow the selected kernel (one call per chunk for the vendored fixed kernel, 2048-query slices for the stock
    one); True / False force 2048-query slices / one call per chunk (tests). lnc: the launch's logical core count (the
    fixed kernel's per-call query limit depends on it, see ``segmented_query_step``). Returns ``[Nh, T, d]`` in q's dtype.
    """
    if scale != 1.0:
        q = q * scale
    nkv, width, d = k_all.shape
    nb = width // _SEG_BLOCK

    def pages(t):
        return t.reshape(nkv, nb, _SEG_BLOCK, d).transpose(0, 1).contiguous()

    table = torch.arange(nb, dtype=torch.int32, device=q.device).reshape(1, nb)
    kp, vp = pages(k_all), pages(v_all)
    base = prior_used_len.reshape(1, 1).to(torch.int32)
    tokens = q.shape[1]
    # Stock kernel: one call per _SEG_SIZE queries keeps every K/V span within one flash section (see the note at the
    # imports). Slice s sees the chunk's earlier slices as prior (prior_tokens = cached + s), so the result is the same
    # causal attention over [prior; chunk]. Fixed kernel: one call per chunk, or equal slices above its SBUF limit.
    if slice_queries is None:
        step = segmented_query_step(tokens, d, q.shape[0], lnc)
    else:
        step = _SEG_SIZE if slice_queries else tokens
    outs = []
    for s in range(0, tokens, step):
        outs.append(
            launch(
                q=q[:, s : s + step].contiguous(),
                k_cache=kp,
                v_cache=vp,
                block_tables=table,
                prior_tokens=base + s,
                block_size=_SEG_BLOCK,
                prior_seg_size=_SEG_SIZE,
                scale=1.0,
                tp_q=True,
                tp_out=False,
                sliding_window=None,
                num_q_heads=q.shape[
                    0
                ],  # query heads per batch item (head h reads kv head h * Nkv // Nh)
            )
        )
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)


def prefill_kernel_supported(
    head_dim: int, num_q_heads: int, num_kv_heads: int, cache_dtype
) -> bool:
    """Static (trace-time) shape check for the kernel path; anything else keeps the PyTorch prefill."""
    if attention_cte_kernel is None:
        return False
    if head_dim > MAX_HEAD_DIM or head_dim % 128:
        return False
    if num_q_heads > MAX_HEADS or num_q_heads % num_kv_heads:
        return False
    return cache_dtype in (None, torch.bfloat16)


def trailing_window_blocks(
    sliding_window: int, block_size: int, table_blocks: int
) -> int:
    """Static number of prior blocks a sliding layer reads: the window plus one block of slack, at most the table."""
    return min(-(-sliding_window // block_size) + 1, table_blocks)


def prior_block_ids(block_row, cached, block_size: int, sliding_window):
    """Block ids of the prior to gather (static count) and the valid prior length within them.

    block_row: ``[max_blocks]`` int block table of the one request (-1 = unallocated). cached: tensor, number of
    tokens already in the cache (a multiple of block_size for segmented prefill). Returns ``(ids [n] int64, used [1]
    int32)``: the prior is ``ids``' blocks laid end to end, of which the first ``used`` tokens are real.
    """
    table_blocks = block_row.shape[0]
    cached = cached.reshape(()).to(torch.int64)
    # Read only blocks this request owns. Unallocated columns (-1) and the null block (0) hold other requests' data
    # (decode padding rows write into the null block); vLLM also puts the null block in place of the sliding-window
    # blocks it freed because they fell out of the window. Those positions are masked, but
    # masked garbage is not harmless in the kernel (observed on trn2: a concurrency-dependent flip on 26B-A4B), so
    # point every such column at the block that holds the last cached token, which is always live.
    last = torch.clamp((cached - 1) // block_size, min=0, max=table_blocks - 1)
    # A row with no block at all (Model Runner V2's synthetic warmup prefill: every column is -1) has no live block
    # to point at; use the null block. Its prior length is 0 then, so the kernel masks every gathered row.
    live = torch.clamp(
        torch.index_select(block_row.to(torch.int64), 0, last.reshape(1)), min=0
    )
    row = torch.where(block_row > 0, block_row.to(torch.int64), live)
    if sliding_window is None:
        return row, cached.reshape(1).to(torch.int32)
    n = trailing_window_blocks(sliding_window, block_size, table_blocks)
    # First block with a token inside the window of the chunk's first query: every block before it may be freed.
    start = torch.clamp((cached - sliding_window + 1) // block_size, min=0)
    pos = torch.clamp(
        start + torch.arange(n, dtype=torch.int64, device=row.device),
        max=table_blocks - 1,
    )
    ids = torch.index_select(row, 0, pos)
    used = torch.clamp(cached - start * block_size, min=0)
    return ids, used.reshape(1).to(torch.int32)


def prefill_attention(
    launch,
    q,
    k,
    v,
    scale: float,
    sliding_window,
    k_prior=None,
    v_prior=None,
    prior_used_len=None,
    tp_k: bool | None = None,
    bound_min=None,
    bound_max=None,
):
    """Causal (optionally sliding-window) attention of one prompt chunk through ``launch``.

    launch: ``wrap_nki(attention_cte_kernel)[lnc]`` on device, ``nki.simulate(...)`` in tests.
    q: ``[Nh, T, d]``; k, v: ``[Nkv, T, d]`` (heads kv-major, ``Nh = Nkv * groups``).
    k_prior, v_prior: ``[Nkv, P, d]`` earlier tokens (or None); prior_used_len: ``[1]`` int32, valid prior length.
    bound_min, bound_max: ``[T]`` int (packed prefill, no prior): token i attends only keys j with
    ``bound_min[i] <= j < bound_max[i]``, its own prompt. They go to the kernel's sequence-packing inputs as
    ``[Nh, T, 1]`` int32.
    Returns ``[Nh, T, d]`` in q's dtype.
    """
    tp_k = _TP_K if tp_k is None else tp_k
    if scale != 1.0:
        q = (
            q * scale
        )  # the kernel's SWA / prefix paths need scale 1.0 (as in the plugin wrapper)

    def k_layout(t):
        return t if tp_k else t.transpose(1, 2)

    kwargs = dict(
        q=q,
        k=k_layout(k),
        v=v,
        scale=1.0,
        causal_mask=True,
        sliding_window=int(sliding_window or 0),
        tp_q=True,
        tp_k=tp_k,
        tp_out=False,
        cache_softmax=False,
        softmax_dtype=torch.float32,
    )
    if bound_min is not None:
        if k_prior is not None:
            raise ValueError(
                "packed prefill bounds do not combine with a prior (the kernel refuses both)"
            )
        nh, tokens = q.shape[0], q.shape[1]

        def per_head(b):
            return (
                b.reshape(1, tokens, 1)
                .to(torch.int32)
                .expand(nh, tokens, 1)
                .contiguous()
            )

        kwargs.update(bound_min=per_head(bound_min), bound_max=per_head(bound_max))
    if k_prior is not None:
        kwargs.update(
            k_prior=k_layout(k_prior),
            v_prior=v_prior,
            prior_used_len=prior_used_len,
        )
    return launch(**kwargs)
