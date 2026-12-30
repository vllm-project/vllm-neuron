# SPDX-License-Identifier: Apache-2.0
"""The QSA steps of T = 2..4 tokens per row (MTP verify, MTP draft first pass).

Which steps. ``Qwen4ExpAttention.forward_paged`` sends T > 1 to ``layers._paged_prefill``. The MTP target verify
(``verify_decoder_layer``) and the MTP draft's first pass (``Qwen4ExpMTP.forward``) run T = 1 + num_speculative_tokens
tokens per row with ``num_valid=None``; for a QSA layer with T <= 4 the original sends them to ``_qsa_sparse(...,
decode=False)``: an S-row ``index_select`` window + ``torch.topk`` + a re-pooling of the whole raw window
(``_qsa_cheap_scores``). The draft's later one-token steps (``num_speculative_tokens - 1`` of them) are T = 1 and go to
``layers._paged_decode`` (decode tkg / v2 with the pooled window), unchanged here.

This module runs these steps with ``_qsa_sparse``'s attention lines, the top-k on ``_topk_dim`` (odd rows > 1 padded by
one copied row), and the indexer window chosen by the stack:

  pooled  (pooled keys on) :func:`window_multi_pooled`: the raw indexer keys are written first (as today); the pooled
          rows of the 4-token blocks that the step touches (start // 4 .. (start + T - 1) // 4, at most 2 for T <= 4)
          are pooled in the graph from the cache rows before ``start`` (whole 512-row block reads after the write) +
          this step's keys (T exact ``torch.where`` selects) + zeros, written to ``pk_cache`` (the first op on it), and
          the window is ``[B, nb, 1, D]``: stored pooled rows for j < start // 4, this step's pooled rows for the
          touched blocks, 0 after. ``layers._qsa_cheap_scores`` (patched by pooled_keys to ``cheap_scores_dispatch``)
          scores a 4-D window without pooling. No whole-window pool.
  raw     (pooled keys off) the raw window, bit-equal to ``_qsa_cheap_window``'s.

Why the pooled form gives the original scores (for T tokens): token i at p_i = start + i sees c_i = (p_i + 1) // 4
complete blocks; every block j >= c_i is -inf before the top-k. A block j < start // 4 ends before ``start``: complete
before the step and not written by it, so its stored row is pool(the same raw rows). A touched block takes the same
raw values as the original window (cache before start, this step's T keys at start .. start + T - 1, zeros after),
pooled by the same lines (``pooled_keys.pool_keys``). After a rejection the next step starts at a position <= the first
rejected one and has the same T, so it rewrites every block that holds a rejected key before any step reads that
block as stored.

Device notes. The pooled form reads the whole pooled window with ``pooled_keys.read_pk`` after its write; the raw
indexer cache is written first and then read only as whole 512-row blocks (the touched blocks). In the draft graph the
first pass writes pk / raw rows that the later one-token steps of the same graph read as stored: the same
write-then-read order the draft already has for its raw caches.

On by default; ``QWEN4_EXP_QSA_DECODE_MULTI=0`` turns it off (read at import). It wraps ``layers._paged_prefill`` for
the QSA steps with T = 2..4 and ``num_valid`` None. Whether pooled keys are on is decided at trace time
(``layers._qsa_cheap_window is pooled_keys.cheap_window_pk``). With the switch off nothing is patched. Module-level
imports only.
"""

import os

import torch
import torch.nn.functional as F

from . import layers as L
from . import pooled_keys as PK
# Module level (not inside traced code: an import with a fallback inside the layer breaks the graph).
from vllm_neuron.functional.topk import _topk_dim

ENABLED = os.environ.get("QWEN4_EXP_QSA_DECODE_MULTI", "1") != "0"
_ORIG_PAGED_PREFILL = L._paged_prefill  # rebound by install() to the function installed at that time


def pk_on(attn) -> bool:
    """Pooled keys are installed (trace time): their raw-window writer is bound, so every other writer keeps pk_cache
    and this path must too (pooled_keys binds the writer and the 4-D score dispatch together). Fails closed without a
    pooled cache."""
    if L._qsa_cheap_window is not PK.cheap_window_pk:
        return False
    if getattr(attn, "pk_cache", None) is None:
        raise RuntimeError("pooled keys on, but this QSA layer has no pk_cache (bind_kv_cache not wrapped?)")
    return True


def window_multi_raw(attn, x, positions, idx_meta):
    """``layers._qsa_cheap_window`` for T > 1, num_valid None (its values exactly): ``(iq, window [B, S, D])``."""
    b, t = x.shape[0], x.shape[1]
    iq, ik = attn.indexer.project(x, positions)
    cache = attn.idx_cache  # [blocks, 1, block, D]
    bs, dc = cache.shape[2], ik.shape[-1]
    slots = idx_meta["slot_mapping"].long()
    L.kv_write(cache, L.kv_rows(slots, cache), ik.reshape(b * t, 1, -1))
    table = idx_meta["block_table_tensor"][:b].long().clamp(min=0)
    win = cache.index_select(0, table.flatten()).view(b, table.shape[1] * bs, -1)[..., :dc]
    s_ctx = win.shape[1]
    rel = (torch.arange(s_ctx, device=x.device).view(1, s_ctx) - positions.long()[:, :1].view(b, 1)).unsqueeze(-1)
    ikw = ik.to(win.dtype).reshape(b, t, dc)
    new = torch.zeros_like(win)
    for i in range(t):  # T <= 4 selects; each copies key i exactly at rel == i
        new = torch.where(rel == i, ikw[:, i : i + 1], new)
    win = torch.where(rel < 0, win, new)  # positions after this step can hold NaN in HBM: not read
    return iq, win.to(ik.dtype)


def window_multi_pooled(attn, x, positions, idx_meta):
    """The pooled window for T = 2..4, num_valid None: ``(iq, pooled [B, nb, 1, D])`` (see the module docstring)."""
    b, t = x.shape[0], x.shape[1]
    ix = attn.indexer
    r = ix.ratio
    iq, ik = ix.project(x, positions)
    cache, pk = attn.idx_cache, attn.pk_cache
    bs, d = cache.shape[2], cache.shape[3]
    per = bs // r
    st = positions.long()[:, :1]  # [B, 1]
    L.kv_write(cache, L.kv_rows(idx_meta["slot_mapping"].long(), cache), ik.reshape(b * t, 1, -1))  # first op (as today)
    table = idx_meta["block_table_tensor"][:b].long().clamp(min=0)
    nblk = table.shape[1]
    nc = (t + r - 2) // r + 1  # 4-token blocks touched by st .. st + t - 1 (any st % r): 2 for T = 2..4
    jab = st // r + torch.arange(nc, device=x.device).view(1, nc)  # [B, nc]
    first = jab * r
    blk = table.gather(1, (first // bs).clamp(max=nblk - 1))  # [B, nc] indexer block of each touched 4-token block
    w = cache.index_select(0, blk.reshape(-1)).view(b, nc, bs, d)  # whole-block reads, after the write
    ar = torch.arange(r, device=x.device).view(1, 1, r)
    loc = (first % bs).unsqueeze(-1) + ar  # [B, nc, r] rows within the indexer block
    craw = w.gather(2, loc.unsqueeze(-1).expand(b, nc, r, d))  # [B, nc, r, D]: cache rows of the touched blocks
    rel = (first.unsqueeze(-1) + ar - st.view(b, 1, 1)).unsqueeze(-1)  # [B, nc, r, 1]: position - start
    ikw = ik.to(cache.dtype).reshape(b, t, 1, 1, d)
    new = torch.zeros_like(craw)
    for i in range(t):  # T <= 4 selects: this step's key i exactly at qp == st + i, zeros after the step
        new = torch.where(rel == i, ikw[:, i], new)
    raw4 = torch.where(rel < 0, craw, new)  # rows of this step (and after) never come from the cache
    pc = PK.pool_keys(ix, raw4.to(ik.dtype), first)  # [B, nc, D]: the lines of _qsa_cheap_scores
    j = torch.arange(nblk * per, device=x.device).view(1, -1)
    c0 = st // r  # [B, 1]
    prow = torch.where(first < nblk * bs, blk * per + (first % bs) // r, torch.zeros_like(blk))  # outside: null
    pk.view(-1, d)[prow.reshape(-1)] = pc.reshape(-1, d).to(pk.dtype)  # the first op on pk in this layer
    past = PK.read_pk(pk, table).to(ik.dtype)  # [B, nb, D]
    pooled = torch.where((j < c0).unsqueeze(-1), past, 0.0)
    for i in range(nc):
        pooled = torch.where((j == c0 + i).unsqueeze(-1), pc[:, i : i + 1], pooled)
    return iq, pooled.unsqueeze(2)


def window_multi(attn, x, positions, idx_meta):
    """The window of the stack: 4-D pooled (pooled keys on), else 3-D raw."""
    if pk_on(attn):
        return window_multi_pooled(attn, x, positions, idx_meta)
    return window_multi_raw(attn, x, positions, idx_meta)


def qsa_sparse_multi(attn, x, positions, meta, idx_meta):
    """:func:`layers._qsa_sparse` with ``num_valid=None`` (its lines otherwise), T = 2..4, with the stack's window."""
    b, t, _ = x.shape
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    ix = attn.indexer
    r = ix.ratio
    slots = meta["slot_mapping"].long()
    k_new = k.transpose(1, 2).to(attn.k_cache.dtype)  # [B, KVH, T, D]
    v_new = v.transpose(1, 2).to(attn.v_cache.dtype)
    rows_kv = L.kv_rows(slots, attn.k_cache)
    L.kv_write(attn.k_cache, rows_kv, k.reshape(b * t, kvh, d))
    L.kv_write(attn.v_cache, rows_kv, v.reshape(b * t, kvh, d))
    pos = positions.long()
    start = pos[:, :1]
    iq, win = window_multi(attn, x, positions, idx_meta)
    scores, complete, nb = L._qsa_cheap_scores(ix, iq, win, positions)
    kk = min(ix.block_topk, nb)
    s2d = scores.reshape(b * t, nb)
    if (b * t) % 2:  # the rotational kernel at LNC 2: odd rows > 1 padded by one copied row
        s2d = torch.cat([s2d, s2d[-1:]], dim=0)
    top = _topk_dim(s2d, kk, -1)[1][: b * t].view(b, t, kk)  # [B, T, kk], sorted by score
    c = complete.unsqueeze(-1)
    blocks = torch.cat([top, c.clamp(max=nb - 1)], dim=-1)
    tokp = blocks.unsqueeze(-1) * r + torch.arange(r, device=x.device)
    keep = torch.cat([(top < c).unsqueeze(-1).expand(b, t, kk, r),
                      (tokp[:, :, kk:] >= (c * r).unsqueeze(-1)) & (tokp[:, :, kk:] <= pos.view(b, t, 1, 1))], dim=2)
    keep = keep & (tokp < start.view(b, 1, 1, 1))
    per = bs // r
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    s_ctx = table.shape[1] * bs
    pblk = table.gather(1, (blocks // per).view(b, -1)).view(b, t, 1, kk + 1)
    h = torch.arange(kvh, device=x.device).view(1, 1, kvh, 1)
    rows = ((pblk * kvh + h) * per + (blocks % per).view(b, t, 1, kk + 1)).flatten()
    n = (kk + 1) * r
    keep4 = keep.view(b * t, 1, n, 1)

    def gather(cache):
        g = cache.view(-1, r * d).index_select(0, rows).view(b * t, kvh, n, d)
        return torch.where(keep4, g, 0.0)

    i = torch.arange(t, device=x.device)
    own = i.view(1, 1, t) <= i.view(1, t, 1)
    cols = (start + i.view(1, t)).clamp(max=s_ctx - 1)
    cb = (cols // r).view(b, 1, 1, t)
    in_top = ((top.unsqueeze(-1) == cb) & (top < c).unsqueeze(-1)).any(dim=2)
    own = own & (in_top | ((cb.view(b, 1, t) == c) & (cols.view(b, 1, t) <= pos.view(b, t, 1))))

    def own_rows(new):
        return new.reshape(b, 1, kvh * t * d).expand(b, t, kvh * t * d).reshape(b * t, kvh, t, d)

    kc = torch.cat([gather(attn.k_cache), own_rows(k_new)], dim=2)
    vc = torch.cat([gather(attn.v_cache), own_rows(v_new)], dim=2)
    mask = torch.cat([keep.view(b * t, 1, 1, n), own.expand(b, t, t).reshape(b * t, 1, 1, t)], dim=-1)
    out = F.scaled_dot_product_attention(
        q.reshape(b * t, 1, attn.num_heads, d).transpose(1, 2), kc.to(q.dtype), vc.to(q.dtype), attn_mask=mask,
        scale=attn.head_dim**-0.5, enable_gqa=True,
    )
    out = out.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
    return L.all_reduce(attn.o_proj(out), attn.tp)


def multi_fits(attn, x, meta, num_valid, idx_meta) -> bool:
    """A QSA step that ``layers._paged_prefill`` sends to ``_qsa_sparse`` with ``num_valid=None`` and T = 2..4."""
    t = x.shape[1]
    return (num_valid is None and not attn.dense and idx_meta is not None and 1 < t <= L._QSA_SPARSE_MAX_T
            and L._qsa_sparse_fits(attn, meta, t))


def _paged_prefill_multi(attn, x, positions, meta, num_valid=None, idx_meta=None):
    if multi_fits(attn, x, meta, num_valid, idx_meta):
        return qsa_sparse_multi(attn, x, positions, meta, idx_meta)
    return _ORIG_PAGED_PREFILL(attn, x, positions, meta, num_valid, idx_meta)


def install() -> bool:
    """Wrap ``layers._paged_prefill`` (idempotent) over the function bound now (the original or prefill v2's wrapper;
    a wrapper installed later, e.g. prefill v2, falls through to this one for T <= 4). ``layers._paged_decode`` (decode
    v2 / tkg) is not touched. Returns whether the multi-token path is active."""
    global _ORIG_PAGED_PREFILL
    if not ENABLED:
        return False
    if L._paged_prefill is not _paged_prefill_multi:
        _ORIG_PAGED_PREFILL = L._paged_prefill
        L._paged_prefill = _paged_prefill_multi
    return True
