# SPDX-License-Identifier: Apache-2.0
"""Paged decode attention on precomputed Q/K/V, with an NKI kernel: the head_dim 256 sliding-window layers and
(``GEMMA4_D512_DECODE=1``) the head_dim 512 full-attention layers of Gemma 4.

The model keeps the QKV projection, the Q/K/V norms (Gemma 4 has a scale-free V-norm that no nkilib kernel
applies) and RoPE in torch, and writes the new K/V rows with ``kv_write.write_kv``. This module then runs
attention only: one NKI kernel moves Q and K into the d-tiled SBUF layout and calls an nkilib ``attention_tkg``
on the paged cache.

Kernel (``GEMMA4_D256_KERNEL``):
- ``gemma4`` (default): ``nkilib.models.gemma4.attention.attention_tkg`` from the installed nkilib (2.34). It
  takes ``batch_shard_sprior_max``, so the folded batch (B * kv_heads, always even here) batch-shards on LNC2
  and the runner's 1152-token frame needs no padding, and ``partitioned_kv_load`` for the 32 -> 1 block resize
  of that frame. It takes the tail-overwrite path for the active token (see "Frame" below).
- ``vendored``: the patched copy in ``nkilib_d256/attention_tkg.py`` (grouped active-token stitch for d > 128).

K load (``GEMMA4_SWA_KT``, sliding-window layers with the gemma4 kernel only): ``0`` (default) keeps the installed kernel.
``1`` runs the patched copy in ``nkilib_g4_kt/attention_tkg.py`` wherever the partitioned K load is planned
(``GEMMA4_D256_PKV``): each chunk of cache blocks is gathered with one indirect DMA transpose instead of one PE transpose
and one PSUM copy per block position and d-tile. ``all`` also turns the partitioned load on for every bucket that allows it.
The cache layout does not change, so the KV write, the prefill prior gather and the other layers are unaffected.

Reads: the kernel gets the flat KV tensor of the shared buffer (read only, the same object ``write_kv`` writes)
and views it in-kernel as the K and V block pools ``[n_blocks * kv_heads, block_len, d]``. The per-head block
table is copied through the kernel OR-ed with ``after & 0``, where ``after`` is the token from ``write_kv``, so
every cache read is ordered after the write (as in ``kv_write.gather_kv``). No torch op reads the cache.

Mask: built once, in the kernel, from frame coordinates: ``pos_ids = position - swa_kv_pos_offset`` (the
number of prior frame slots) and ``start_pos_ids = max(0, pos_ids - window + 1)``. Prior slot ``j`` is visible
when ``start <= j < pos``; the active token is attended through the active mask.

Full attention (``window=None``): no ``start_pos_ids`` is passed, so prior slot ``j`` is visible when ``j < pos``
(``pos`` = the absolute position; no offset). The table is the whole (or context-bucketed) table from block 0. The
active K/V again overwrites the last slot, which never holds a prior token because ``pos < frame``.

Frame: the runner's trimmed decode table (``window // block + 1`` blocks rounded up to a 128-token multiple:
36 x 32 = 1152 for Gemma 4). Both kernels put the active K/V in the last frame slot(s). The runner rounds the
frame start so that those slots never hold a prior token (``active_tail`` in ``_compute_swa_decode_tensors``),
and ``pos_ids < frame`` masks them as prior. When the kernel would split the prior across the two LNC2 cores
and the frame is not a multiple of 256 tokens, the table is padded with null blocks (-1, DMA-skipped, masked)
to the next legal width (``plan_frame``). With the gemma4 kernel and an even folded batch this never happens.
"""

import contextlib
import functools
import io
import logging
import math
import os
from typing import Callable, NamedTuple, Optional

import torch

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.attention import attention_tkg_utils as _core_utils
from nkilib.core.utils.allocator import create_auto_alloc_manager
from nkilib.core.utils.logging import get_logger

from .decode_torch import grouped_decode_attention_torch
from .nkilib_d256.attention_tkg import attention_tkg as _vendored_attention_tkg

try:  # nkilib >= 2.34
    from nkilib.models.gemma4.attention import attention_tkg_utils as _g4_utils
    from nkilib.models.gemma4.attention.attention_tkg import (
        attention_tkg as _gemma4_attention_tkg,
    )

    # head_dim > 256 (Gemma 4 global layers): patched copy that keeps the batched V gather <= 64 KiB per element.
    from .nkilib_g4_d512.attention_tkg import (
        attention_tkg as _gemma4_d512_attention_tkg,
    )

    # head_dim <= 256 with GEMMA4_SWA_KT: patched copy whose partitioned K load uses one DMA transpose per chunk.
    from .nkilib_g4_kt.attention_tkg import (
        attention_tkg as _gemma4_kt_attention_tkg,
    )

    HAS_GEMMA4_KERNEL = True
except ImportError:  # pragma: no cover - older nkilib
    _g4_utils = None
    _gemma4_attention_tkg = None
    _gemma4_d512_attention_tkg = None
    _gemma4_kt_attention_tkg = None
    HAS_GEMMA4_KERNEL = False

__all__ = [
    "DGE_ELEM_MAX_BYTES",
    "HAS_GEMMA4_KERNEL",
    "DmaElemPlan",
    "FramePlan",
    "dma_descriptors_fit",
    "dma_elem_plan",
    "env_global_shard",
    "env_kernel_choice",
    "env_swa_kt",
    "grouped_decode_attention_torch",
    "plan_frame",
    "swa_decode_attention",
    "swa_decode_attention_kernel",
    "swa_decode_eligible",
    "swa_decode_finish",
    "swa_decode_inputs",
    "swa_decode_kernel_fits",
]

_log = logging.getLogger(__name__)

P_MAX = 128
MAX_S_ACTIVE = 7  # attention_tkg intended range


# ---------------------------------------------------------------------------------------------------------------
# Trace-time planning (python ints only)
# ---------------------------------------------------------------------------------------------------------------


class FramePlan(NamedTuple):
    blocks: int  # table width after padding
    sprior_sharded: bool
    batch_sharded: bool
    batch_shard_sprior_max: int  # 0 for the vendored kernel
    partitioned_kv_load: bool


def env_kernel_choice() -> str:
    choice = os.environ.get("GEMMA4_D256_KERNEL", "gemma4").strip().lower()
    if choice not in ("gemma4", "vendored"):
        raise ValueError(
            f"GEMMA4_D256_KERNEL must be 'gemma4' or 'vendored', got {choice!r}"
        )
    if choice == "gemma4" and not HAS_GEMMA4_KERNEL:
        return "vendored"
    return choice


def env_global_shard() -> str:
    """LNC2 sharding of the head_dim 512 full-attention layers (``GEMMA4_D512_SHARD``).

    ``sprior`` (default): the kernel's stock rule (``batch_shard_sprior_max = 0``). Small folded batches split the prior
    across the two cores and combine the softmax across cores; folded batches with ``B * G * S >= 128`` batch-shard.
    ``batch``: ``batch_shard_sprior_max`` = 2x the table, as the sliding layers use; even folded batches batch-shard
    (each core flash-tiles the whole table), odd ones still fall back to the s_prior split.
    """
    v = os.environ.get("GEMMA4_D512_SHARD", "sprior").strip().lower()
    if v not in ("sprior", "batch"):
        raise ValueError(f"GEMMA4_D512_SHARD must be sprior or batch, got {v!r}")
    return v


def _env_pkv() -> str:
    v = os.environ.get("GEMMA4_D256_PKV", "auto").strip().lower()
    if v not in ("auto", "0", "1"):
        raise ValueError(f"GEMMA4_D256_PKV must be auto, 0 or 1, got {v!r}")
    return v


def env_swa_kt() -> str:
    """DMA-transpose K load of the sliding-window kernel (``GEMMA4_SWA_KT``): ``0`` (default), ``1`` or ``all``."""
    v = os.environ.get("GEMMA4_SWA_KT", "0").strip().lower()
    if v not in ("0", "1", "all"):
        raise ValueError(f"GEMMA4_SWA_KT must be 0, 1 or all, got {v!r}")
    return v


def _kt_pkv(pkv: str, kt: str) -> str:
    """``GEMMA4_SWA_KT=all`` with ``GEMMA4_D256_PKV=auto``: request the partitioned load wherever it is legal."""
    return "1" if kt == "all" and pkv == "auto" else pkv


@functools.lru_cache(maxsize=None)
def _plan_frame_cached(
    blocks: int,
    block_len: int,
    folded_bs: int,
    q_per_kv: int,
    s_active: int,
    lnc: int,
    kernel: str,
    pkv: str,
    shard: str = "batch",
) -> "FramePlan":
    # The nkilib helpers print, which Dynamo cannot trace; run them eagerly.
    with contextlib.redirect_stdout(io.StringIO()):
        return _plan_frame_impl(
            blocks, block_len, folded_bs, q_per_kv, s_active, lnc, kernel, pkv, shard
        )


@torch._dynamo.assume_constant_result
def plan_frame(
    blocks: int,
    block_len: int,
    folded_bs: int,
    q_per_kv: int,
    s_active: int,
    lnc: int,
    kernel: str,
    pkv: str,
    shard: str = "batch",
) -> "FramePlan":
    """Trace-time constant: plain-int shape planning, evaluated outside the graph."""
    return _plan_frame_cached(
        blocks, block_len, folded_bs, q_per_kv, s_active, lnc, kernel, pkv, shard
    )


def _plan_frame_impl(
    blocks: int,
    block_len: int,
    folded_bs: int,
    q_per_kv: int,
    s_active: int,
    lnc: int,
    kernel: str,
    pkv: str,
    shard: str = "batch",
) -> FramePlan:
    """Table width and sharding for one decode bucket (cached; called at trace time).

    The prior must be a multiple of P_MAX, and of 2 * P_MAX when LNC2 splits it across the cores. The table is
    padded with null blocks up to the first width that satisfies the kernel's own sharding rule.

    ``shard`` (gemma4 kernel only): ``batch`` passes ``batch_shard_sprior_max`` = 2x the table, so every even folded
    batch batch-shards on LNC2; ``sprior`` passes 0 (the kernel's stock rule).
    """
    assert shard in ("batch", "sprior"), shard
    assert P_MAX % block_len == 0 or block_len % P_MAX == 0, block_len
    if kernel == "gemma4":
        utils = _g4_utils
        # batch: any frame up to 2x the runner's batch-shards on LNC2 when the folded batch is even.
        bssm = (
            int(math.ceil(blocks * block_len / P_MAX)) * P_MAX * 2
            if shard == "batch"
            else 0
        )

        def sharded(sp):
            return utils.is_s_prior_sharded(
                folded_bs, q_per_kv, s_active, sp, P_MAX, False, bssm
            )

        def bsharded(sp):
            return utils.is_batch_sharded(
                folded_bs, q_per_kv, s_active, sp, P_MAX, False, bssm
            )
    else:
        utils, bssm = _core_utils, 0

        def sharded(sp):
            return utils.is_s_prior_sharded(
                folded_bs, q_per_kv, s_active, sp, P_MAX, False
            )

        def bsharded(sp):
            return utils.is_batch_sharded(
                folded_bs, q_per_kv, s_active, sp, P_MAX, False
            )

    m = blocks
    while True:
        sp = m * block_len
        sp_shard = lnc > 1 and sharded(sp)
        if sp % (P_MAX * (lnc if sp_shard else 1)) == 0:
            break
        m += 1
    b_shard = lnc > 1 and bsharded(m * block_len)

    use_pkv = False
    if kernel == "gemma4" and not sp_shard and pkv != "0":
        if pkv == "1":
            use_pkv = True
        else:
            n_prgs = lnc if b_shard else 1
            resized, _ = utils.resize_cache_block_len_for_attention_tkg_kernel(
                m,
                block_len,
                n_prgs,
                P_MAX,
                folded_bs,
                q_per_kv,
                s_active,
                m * block_len,
                True,
                False,
                bssm,
            )
            use_pkv = utils.partitioned_kv_load_recommended(
                folded_bs // (lnc if b_shard else 1), m, block_len, resized, P_MAX
            )
    return FramePlan(m, sp_shard, b_shard, bssm, use_pkv)


# ---------------------------------------------------------------------------------------------------------------
# Static DMA-descriptor guard (python ints only)
# ---------------------------------------------------------------------------------------------------------------

DGE_ELEM_MAX_BYTES = (
    64 * 1024
)  # vector DGE innermost element limit of neuronx-cc 2.29 (NCC_IBVF083)
_V_CAP_ROWS = 128  # attention_tkg unswapped V-gather cap, in block rows (stock 2.34)
_V_CAP_ROWS_SWAPPED = 160  # QK-swap V-gather cap (d_head <= 128 only)


def _dma_batch(
    num_folds: int, bs: int, granularity: int, cap: int, batching_cap: int = 64
):
    """Mirror of attention_tkg ``_compute_dma_batch_params`` (auto-alloc): (folds, batches) per gather."""
    n = 1
    for k in range(num_folds, 0, -1):
        if num_folds % k == 0 and k <= batching_cap and k * granularity <= cap:
            n = k
            break
    m = 1
    if n == num_folds and bs > 1:
        for j in range(bs, 0, -1):
            if bs % j == 0 and n * j <= batching_cap and n * j * granularity <= cap:
                m = j
                break
    return n, m


class DmaElemPlan(NamedTuple):
    resized_block_len: int
    k_elem_bytes: int  # largest innermost element of one K-prior indirect gather
    v_elem_bytes: int  # largest innermost element of one V-prior indirect gather

    @property
    def fits(self) -> bool:
        return max(self.k_elem_bytes, self.v_elem_bytes) <= DGE_ELEM_MAX_BYTES


def _dma_elem_plan_impl(
    blocks,
    block_len,
    folded_bs,
    q_per_kv,
    s_active,
    lnc,
    kernel,
    pkv,
    shard,
    d_head,
    elem_bytes,
    stock_v_cap=False,
) -> DmaElemPlan:
    """``stock_v_cap``: model the unpatched installed kernel (V_CAP 128 rows at any d_head), for tests."""
    plan = _plan_frame_impl(
        blocks, block_len, folded_bs, q_per_kv, s_active, lnc, kernel, pkv, shard
    )
    gemma4 = kernel == "gemma4"
    utils = _g4_utils if gemma4 else _core_utils
    m, bssm = plan.blocks, plan.batch_shard_sprior_max
    s_prior_full = m * block_len
    extra = (bssm,) if gemma4 else ()
    resized, _ = utils.resize_cache_block_len_for_attention_tkg_kernel(
        m,
        block_len,
        lnc,
        P_MAX,
        folded_bs,
        q_per_kv,
        s_active,
        s_prior_full,
        True,
        False,
        *extra,
    )
    bs_per_nc = folded_bs // (lnc if plan.batch_sharded else 1)
    s_prior = s_prior_full // (lnc if plan.sprior_sharded else 1)
    _, fa = utils.uses_flash_attention(True, s_prior)
    if s_prior > fa:
        tiles = {fa} | ({s_prior % fa} if s_prior % fa else set())
    else:
        tiles = {s_prior}
    swapped = utils.is_qk_swapped(
        folded_bs,
        q_per_kv,
        d_head,
        s_active,
        s_prior_full,
        lnc,
        P_MAX,
        True,
        elem_bytes == 2,
        False,
        False,
        *((1, bssm) if gemma4 else ()),
    )
    n_prgs = lnc if (plan.batch_sharded or plan.sprior_sharded) else 1
    dma_t = (
        elem_bytes == 2
        and d_head <= P_MAX
        and not (
            resized < 8
            or (resized <= 16 and d_head <= 16 and bs_per_nc < 4 and n_prgs == 2)
        )
    )
    if dma_t:
        k_bytes = (
            d_head * (2 if d_head == 64 else 1) * elem_bytes
        )  # dma_transpose gathers d-wide rows
    else:
        k_bytes = (
            (block_len if plan.partitioned_kv_load else resized) * d_head * elem_bytes
        )
    if swapped:
        v_cap, v_bs = _V_CAP_ROWS_SWAPPED, [P_MAX // 32]
    else:
        v_cap = _V_CAP_ROWS
        if (
            gemma4 and d_head > 256 and not stock_v_cap
        ):  # the patched nkilib_g4_d512 copy
            v_cap = min(v_cap, DGE_ELEM_MAX_BYTES // (d_head * elem_bytes))
        v_bs = set()
        for t in tiles:
            _, tile_bs = utils.uses_batch_tiling(
                bs_per_nc, q_per_kv, s_active, t, True, elem_bytes, swapped
            )
            v_bs |= {tile_bs} | (
                {bs_per_nc % tile_bs} if bs_per_nc % tile_bs else set()
            )
    v_rows = 0
    for t in tiles:
        folds = t // (resized * P_MAX)
        for b in v_bs:
            n, mb = _dma_batch(folds, b, resized, v_cap)
            v_rows = max(v_rows, n * mb * resized)
    return DmaElemPlan(resized, k_bytes, v_rows * d_head * elem_bytes)


@functools.lru_cache(maxsize=None)
def dma_elem_plan(
    blocks: int,
    block_len: int,
    folded_bs: int,
    q_per_kv: int,
    s_active: int,
    lnc: int,
    kernel: str,
    pkv: str,
    shard: str,
    d_head: int,
    elem_bytes: int = 2,
) -> DmaElemPlan:
    """Innermost element size (bytes) of the K- and V-prior indirect gathers the kernel will emit for one bucket.

    Mirrors the kernel's own trace-time planning (sharding, block resize, flash tiles, batch tiles, V-gather
    batching) with the kernel ``swa_decode_attention_kernel`` will call. ``fits`` is False when any gather would
    exceed the 64 KiB vector-DGE element limit, which neuronx-cc rejects (NCC_IBVF083) and the simulator does not
    model.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        return _dma_elem_plan_impl(
            blocks,
            block_len,
            folded_bs,
            q_per_kv,
            s_active,
            lnc,
            kernel,
            pkv,
            shard,
            d_head,
            elem_bytes,
        )


_dma_guard_logged: set = set()


@torch._dynamo.assume_constant_result
def dma_descriptors_fit(
    blocks: int,
    block_len: int,
    folded_bs: int,
    q_per_kv: int,
    s_active: int,
    lnc: int,
    kernel: str,
    pkv: str,
    shard: str,
    d_head: int,
) -> bool:
    """Trace-time constant: True when every K/V gather stays within the DGE element limit; logs a refusal once."""
    p = dma_elem_plan(
        blocks,
        block_len,
        folded_bs,
        q_per_kv,
        s_active,
        lnc,
        kernel,
        pkv,
        shard,
        d_head,
    )
    if not p.fits:
        key = (
            blocks,
            block_len,
            folded_bs,
            q_per_kv,
            s_active,
            lnc,
            kernel,
            pkv,
            shard,
            d_head,
        )
        if key not in _dma_guard_logged:
            _dma_guard_logged.add(key)
            _log.warning(
                "decode attention kernel refused, PyTorch fallback: table %dx%d, folded batch %d, d %d, lnc %d, "
                "shard %s: resized block %d, K gather %d B, V gather %d B > %d B DGE element limit",
                blocks,
                block_len,
                folded_bs,
                d_head,
                lnc,
                shard,
                p.resized_block_len,
                p.k_elem_bytes,
                p.v_elem_bytes,
                DGE_ELEM_MAX_BYTES,
            )
    return p.fits


def swa_decode_kernel_fits(
    q_heads: int,
    tokens: int,
    block_table_shape: tuple,
    kv_dims: tuple,
    lnc: int,
    kernel: Optional[str] = None,
    pkv: Optional[str] = None,
    shard: str = "batch",
    kt: str = "0",
) -> bool:
    """``dma_descriptors_fit`` from the step's shapes (same arguments as ``swa_decode_attention``).

    With ``kt`` the K gather is a DMA transpose of d_tile-wide rows, smaller than the partitioned gather this models,
    so the check stays conservative.
    """
    _, kv_heads, block_len, d = kv_dims
    B, M = block_table_shape
    kernel = kernel or env_kernel_choice()
    pkv = pkv if pkv is not None else _env_pkv()
    if kt != "0" and kernel == "gemma4" and int(d) <= 256:
        pkv = _kt_pkv(pkv, kt)
    return dma_descriptors_fit(
        int(M),
        int(block_len),
        int(B) * int(kv_heads),
        int(q_heads) // int(kv_heads),
        int(tokens) // int(B),
        int(lnc),
        kernel,
        pkv,
        shard,
        int(d),
    )


def swa_decode_eligible(
    tokens: int, s_active: int, cache_dtype, q_heads: int, kv_heads: int, d_head: int
) -> bool:
    """Shapes the kernel path takes; everything else stays on the torch path."""
    return (
        cache_dtype == torch.bfloat16
        and tokens <= P_MAX
        and 1 <= s_active <= MAX_S_ACTIVE
        and q_heads % kv_heads == 0
        and d_head % P_MAX == 0
        and d_head <= 512
    )


# ---------------------------------------------------------------------------------------------------------------
# NKI kernel
# ---------------------------------------------------------------------------------------------------------------


def _transpose_heads_to_d_tiled(
    rows_sb, dst_sb, n_heads: int, d_head: int, batch: int, s_active: int
):
    """``[B * S, n_heads * d]`` rows -> ``[d_tile, n_d_tiles * B * n_heads * S]`` (d-tile outermost, then b, h, s)."""
    d_tile = min(d_head, P_MAX)
    n_d_tiles = d_head // d_tile
    tokens = batch * s_active
    dst_5d = dst_sb.reshape((d_tile, n_d_tiles, batch, n_heads, s_active))
    for head_idx in range(n_heads):
        for d_idx in range(n_d_tiles):
            psum = nl.ndarray((d_tile, tokens), dtype=rows_sb.dtype, buffer=nl.psum)
            nisa.nc_transpose(
                dst=psum,
                data=rows_sb[
                    0:tokens, nl.ds(head_idx * d_head + d_idx * d_tile, d_tile)
                ],
            )
            nisa.tensor_copy(
                dst=dst_5d[:, d_idx, :, head_idx, :],
                src=psum.reshape((d_tile, batch, s_active)),
            )


@nki.jit
def swa_decode_attention_kernel(
    q_rows,
    k_rows,
    v_active,
    kv_flat,
    block_table,
    after,
    pos_ids,
    active_mask,
    n_blocks: int,
    kv_heads: int,
    block_len: int,
    use_gemma4_kernel: bool,
    batch_shard_sprior_max: int,
    partitioned_kv_load: bool,
    start_pos_ids=None,
    k_dma_transpose: bool = False,
):
    """Decode attention over the paged cache for precomputed (normed, RoPE-applied) Q/K/V. No cache write.

    Dimensions: B batch, S active tokens, Hq query heads (kv-major: h = kv * G + g), Hkv KV heads, G = Hq / Hkv,
    d head dim (multiple of 128, <= 512), BL block length, M table width, F = B * Hkv (folded batch).

    Args:
        q_rows: [B * S, Hq * d] query rows, order (b, s). No softmax scaling is applied (Gemma 4 uses 1.0).
        k_rows: [B * S, Hkv * d] active key rows.
        v_active: [F, 1, S, d] active value (folded (b, kv)).
        kv_flat: 1-D flat tensor over the shared KV buffer: K plane then V plane, each [n_blocks, Hkv, BL, d].
        block_table: [F, M] int32 per-head pool indices (block * Hkv + kv); -1 = null block.
        after: [128, 1] int32 token from the cache write; ORs 0 into every block index so reads follow the write.
        pos_ids: [F, S] float32 frame position of each active token (= number of prior frame slots).
        active_mask: [S, F, G, S] uint8 causal mask of the active tokens.
        n_blocks, kv_heads, block_len: layer geometry of the flat buffer.
        use_gemma4_kernel: True -> nkilib.models.gemma4 attention_tkg; False -> vendored nkilib_d256 copy.
        batch_shard_sprior_max, partitioned_kv_load: gemma4 kernel config (ignored for the vendored kernel).
        start_pos_ids: [F, S] float32 first visible frame slot (window start); None (omitted) = no window.
        k_dma_transpose: gemma4 kernel, d <= 256: the patched copy (``nkilib_g4_kt``) whose partitioned K load uses one
            DMA transpose per chunk of blocks (same result; ignored unless ``partitioned_kv_load``).

    Returns:
        [F, G, d, S] attention output in the dtype of q_rows.
    """
    tokens, q_width = q_rows.shape
    d_head = v_active.shape[3]
    folded, s_active = pos_ids.shape
    batch = tokens // s_active
    q_heads = q_width // d_head
    q_per_kv = q_heads // kv_heads
    blocks = block_table.shape[1]
    s_prior = blocks * block_len
    d_tile = min(d_head, P_MAX)
    n_d_tiles = d_head // d_tile
    assert folded == batch * kv_heads  # noqa: S101
    assert tokens <= P_MAX  # noqa: S101

    sbm = create_auto_alloc_manager(logger=get_logger("gemma4-swa-decode"))
    sbm.open_scope(name="gemma4-swa-decode")

    # Block table, ordered after the cache write (indices + 0 * token).
    table = nl.ndarray((folded, blocks), dtype=nl.int32, buffer=nl.shared_hbm)
    for t in range((folded + P_MAX - 1) // P_MAX):
        rows = min(P_MAX, folded - t * P_MAX)
        tab_sb = nl.ndarray((rows, blocks), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tab_sb, src=block_table[nl.ds(t * P_MAX, rows), 0:blocks])
        edge = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=edge, src=after[0:rows, 0:1])
        zero = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
        # Bitwise ops keep the int32 indices exact (arithmetic tensor_scalar computes in float32).
        nisa.tensor_scalar(dst=zero, data=edge, op0=nl.bitwise_and, operand0=0)
        ordered = nl.ndarray((rows, blocks), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ordered, data=tab_sb, op0=nl.bitwise_or, operand0=zero)
        nisa.dma_copy(dst=table[nl.ds(t * P_MAX, rows), 0:blocks], src=ordered)

    # Q and K to the d-tiled SBUF layout of attention_tkg (folded batch (b, kv), group g).
    q_sb_rows = sbm.alloc_stack((tokens, q_width), dtype=q_rows.dtype, buffer=nl.sbuf)
    k_sb_rows = sbm.alloc_stack(
        (tokens, kv_heads * d_head), dtype=k_rows.dtype, buffer=nl.sbuf
    )
    nisa.dma_copy(dst=q_sb_rows, src=q_rows[0:tokens, 0:q_width])
    nisa.dma_copy(dst=k_sb_rows, src=k_rows[0:tokens, 0 : kv_heads * d_head])
    q_sb = sbm.alloc_stack(
        (d_tile, n_d_tiles * folded * q_per_kv * s_active),
        dtype=q_rows.dtype,
        buffer=nl.sbuf,
    )
    k_sb = sbm.alloc_stack(
        (d_tile, n_d_tiles * folded * s_active), dtype=k_rows.dtype, buffer=nl.sbuf
    )
    _transpose_heads_to_d_tiled(q_sb_rows, q_sb, q_heads, d_head, batch, s_active)
    _transpose_heads_to_d_tiled(k_sb_rows, k_sb, kv_heads, d_head, batch, s_active)

    # K and V block pools from the flat buffer (read only).
    planes = kv_flat.reshape((2, n_blocks * kv_heads, block_len, d_head))
    k_prior = planes[0]
    v_prior = planes[1]

    out = nl.ndarray(
        (folded, q_per_kv, d_head, s_active), dtype=q_rows.dtype, buffer=nl.shared_hbm
    )

    if use_gemma4_kernel:
        cfg = _g4_utils.AttnTKGConfig(
            bs=folded,
            q_head=q_per_kv,
            s_active=s_active,
            curr_sprior=s_prior,
            full_sprior=s_prior,
            d_head=d_head,
            block_len=block_len,
            tp_k_prior=True,  # block KV: the kernel transposes K on load
            strided_mm1=False,
            use_pos_id=True,
            fuse_rope=False,
            use_gpsimd_sb2sb=True,
            qk_in_sb=True,
            k_out_in_sb=False,
            out_in_sb=False,  # the d-tiled store targets HBM
            enable_fa_s_prior_tiling=True,
            fp8_packed=False,
            batch_shard_sprior_max=batch_shard_sprior_max,
            partitioned_kv_load=partitioned_kv_load,
        )
        # d_head <= 256 keeps the installed kernel; above, the patched copy (V-gather cap, see nkilib_g4_d512).
        if d_head > 256:
            attn = _gemma4_d512_attention_tkg
        elif k_dma_transpose and partitioned_kv_load:
            attn = _gemma4_kt_attention_tkg
        else:
            attn = _gemma4_attention_tkg
    else:
        cfg = _core_utils.AttnTKGConfig(
            bs=folded,
            q_head=q_per_kv,
            s_active=s_active,
            curr_sprior=s_prior,
            full_sprior=s_prior,
            d_head=d_head,
            block_len=block_len,
            tp_k_prior=True,
            strided_mm1=False,
            use_pos_id=True,
            fuse_rope=False,
            use_gpsimd_sb2sb=True,
            qk_in_sb=True,
            k_out_in_sb=False,
            out_in_sb=False,
            enable_fa_s_prior_tiling=True,
            fp8_packed=False,
        )
        attn = _vendored_attention_tkg

    attn(
        q=q_sb,
        k_active=k_sb,
        v_active=v_active,
        k_prior=k_prior,
        v_prior=v_prior,
        mask=active_mask,
        out=out,
        cfg=cfg,
        sbm=sbm,
        rope_pos_ids=pos_ids,
        start_pos_ids=start_pos_ids,
        active_blocks_table=table,
    )
    sbm.close_scope()
    return out


# ---------------------------------------------------------------------------------------------------------------
# Torch-side input preparation / output layout (no vLLM imports; testable on CPU)
# ---------------------------------------------------------------------------------------------------------------


def _per_head_table(block_table: torch.Tensor, kv_heads: int) -> torch.Tensor:
    """[B, M] base table -> [B * kv_heads, M] pool indices ``base * kv_heads + h``; -1 stays -1.

    Same mapping as ``vllm_neuron.model.kv_cache.build_per_head_block_table`` (flattened to 2-D).
    """
    base = block_table.unsqueeze(1)
    kv_h = torch.arange(
        kv_heads, dtype=block_table.dtype, device=block_table.device
    ).view(1, kv_heads, 1)
    shifted = base * kv_heads + kv_h
    return (
        torch.where(base == -1, base, shifted)
        .reshape(-1, block_table.shape[1])
        .contiguous()
    )


def swa_decode_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    swa_kv_pos_offset: Optional[torch.Tensor],
    window: Optional[int],
    kv_dims: tuple,
    lnc: int,
    kernel: str = "gemma4",
    pkv: Optional[str] = None,
    shard: str = "batch",
    kt: str = "0",
) -> dict:
    """Kernel keyword arguments (without ``kv_flat`` and ``after``) for one decode step.

    Args:
        q: [Hq, T, d] after QK-norm and RoPE. k, v: [Hkv, T, d] (v after V-norm), all in the cache dtype.
        block_table: [B, M] runner's trimmed SWA decode table (-1 = null block).
        positions: [T] absolute positions. swa_kv_pos_offset: [B] absolute position of frame slot 0, or None.
        window: sliding window, or None for a full-attention layer (no ``start_pos_ids``).
        kv_dims: (n_blocks, Hkv, BL, d) of the layer. lnc: launch grid.
        pkv: partitioned K load (``auto``/``0``/``1``; None reads ``GEMMA4_D256_PKV``). shard: see ``plan_frame``.
        kt: DMA-transpose K load (``0``/``1``/``all``, see the module docstring); gemma4 kernel, d <= 256 only.
    """
    n_blocks, kv_heads, block_len, d = kv_dims
    q_heads, tokens, _ = q.shape
    B, M = block_table.shape
    S = tokens // B
    q_per_kv = q_heads // kv_heads
    folded = B * kv_heads
    pkv = pkv if pkv is not None else _env_pkv()
    use_kt = kt != "0" and kernel == "gemma4" and d <= 256
    if use_kt:
        pkv = _kt_pkv(pkv, kt)
    if not dma_descriptors_fit(
        M, block_len, folded, q_per_kv, S, lnc, kernel, pkv, shard, d
    ):
        raise ValueError(
            f"decode kernel config exceeds the {DGE_ELEM_MAX_BYTES} B DGE element limit "
            f"(table {M}x{block_len}, folded batch {folded}, d {d}, lnc {lnc}); gate with swa_decode_kernel_fits"
        )
    plan = plan_frame(
        M,
        block_len,
        folded,
        q_per_kv,
        S,
        lnc,
        kernel,
        pkv,
        shard,
    )

    table = block_table.to(torch.int32)
    if plan.blocks > M:
        table = torch.nn.functional.pad(table, (0, plan.blocks - M), value=-1)

    q_rows = q.transpose(0, 1).reshape(tokens, q_heads * d).contiguous()
    k_rows = k.transpose(0, 1).reshape(tokens, kv_heads * d).contiguous()
    v_active = (
        v.reshape(kv_heads, B, S, d)
        .permute(1, 0, 2, 3)
        .reshape(folded, 1, S, d)
        .contiguous()
    )

    pos = positions.reshape(B, S)
    if swa_kv_pos_offset is not None:
        pos = pos - swa_kv_pos_offset.reshape(B, 1).to(pos.dtype)
    pos = torch.clamp(pos, min=0).to(torch.float32)

    def fold(t):
        return t.unsqueeze(1).expand(B, kv_heads, S).reshape(folded, S).contiguous()

    triu = torch.triu(torch.ones(S, S, dtype=torch.uint8, device=q.device))
    active_mask = triu[:, None, None, :].expand(S, folded, q_per_kv, S).contiguous()

    kw = dict(
        q_rows=q_rows,
        k_rows=k_rows,
        v_active=v_active,
        block_table=_per_head_table(table, kv_heads),
        pos_ids=fold(pos),
        active_mask=active_mask,
        n_blocks=int(n_blocks),
        kv_heads=int(kv_heads),
        block_len=int(block_len),
        use_gemma4_kernel=kernel == "gemma4",
        batch_shard_sprior_max=int(plan.batch_shard_sprior_max),
        partitioned_kv_load=bool(plan.partitioned_kv_load),
    )
    if use_kt and plan.partitioned_kv_load:
        kw["k_dma_transpose"] = True
    if window is not None:
        kw["start_pos_ids"] = fold(torch.clamp(pos - (window - 1), min=0))
    return kw


def swa_decode_finish(out: torch.Tensor, B: int, S: int, kv_heads: int) -> torch.Tensor:
    """Kernel output [B * Hkv, G, d, S] -> [B * S, Hq * d] (h = kv * G + g), the torch path's layout."""
    _, G, d, _ = out.shape
    return (
        out.reshape(B, kv_heads, G, d, S)
        .permute(0, 4, 1, 2, 3)
        .reshape(B * S, kv_heads * G * d)
    )


def swa_decode_attention(
    launch: Callable,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_flat: torch.Tensor,
    kv_dims: tuple,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    swa_kv_pos_offset: Optional[torch.Tensor],
    window: Optional[int],
    after: torch.Tensor,
    lnc: int,
    kernel: Optional[str] = None,
    pkv: Optional[str] = None,
    shard: str = "batch",
    kt: str = "0",
) -> torch.Tensor:
    """Run the kernel through ``launch`` (``wrap_nki(swa_decode_attention_kernel)[lnc]``); returns [T, Hq * d].

    ``window=None``: full attention (no window start passed to the kernel). ``pkv``/``shard``/``kt``: see
    ``swa_decode_inputs`` / ``plan_frame``.
    """
    kernel = kernel or env_kernel_choice()
    kw = swa_decode_inputs(
        q,
        k,
        v,
        block_table,
        positions,
        swa_kv_pos_offset,
        window,
        kv_dims,
        lnc,
        kernel,
        pkv,
        shard,
        kt,
    )
    out = launch(kv_flat=kv_flat, after=after, **kw)
    B = block_table.shape[0]
    return swa_decode_finish(out, B, q.shape[1] // B, kv_dims[1])
