# SPDX-License-Identifier: Apache-2.0
"""QSA decode v2: the one-token QSA decode of :func:`layers._qsa_sparse` (``decode=True``) with the two parts that grow
with the decode bucket replaced. The outputs are the same as the original's (see below).

  window   the raw indexer-key window: for T = 1 the new key enters by ``(rel == 0) * key`` instead of an S-row
           ``index_select`` from a [B + 1, D] source (1.265 -> 0.124 ms per layer at a 49,152-token bucket). The
           window values differ from the original only in the sign of zeros after the current position; those
           positions lie only in blocks >= the open block, whose scores are masked to -inf, so the block scores are
           bit-identical.
  top-k    ``vllm_neuron.functional.topk._topk_dim`` (vllm-neuron's NKI top-k: the rotational kernel where it can
           run, else torch.topk) instead of ``torch.topk`` (2.526 -> 0.295 ms at 49,152). It returns the top-k
           sorted by score as torch.topk does: same indices, attention output bit-identical (max diff 0) at 8K,
           20K and 49K buckets.

On by default; ``QWEN4_EXP_QSA_DECODE_V2=0`` turns it off (read at import). :func:`install` then wraps
``layers._paged_decode`` so that a QSA decode step that ``layers._qsa_sparse_fits`` runs :func:`qsa_sparse_decode_v2`;
every other step runs the original function. With the switch off nothing is patched.
"""

import os

import torch
import torch.nn.functional as F

from . import layers as L
# Module level (not inside traced code: an import with a fallback inside the layer breaks the graph).
from vllm_neuron.functional.topk import _topk_dim

ENABLED = os.environ.get("QWEN4_EXP_QSA_DECODE_V2", "1") != "0"
_ORIG_PAGED_DECODE = L._paged_decode


def window_decode(attn, x, positions, idx_meta):
    """:func:`layers._qsa_cheap_window` for T = 1 and no num_valid (the cache written first): ``(iq, window)``."""
    b = x.shape[0]
    iq, ik = attn.indexer.project(x, positions)
    cache = attn.idx_cache  # [blocks, 1, block, D]
    bs, dc = cache.shape[2], ik.shape[-1]
    slots = idx_meta["slot_mapping"].long()
    L.kv_write(cache, L.kv_rows(slots, cache), ik.reshape(b, 1, -1))
    table = idx_meta["block_table_tensor"][:b].long().clamp(min=0)
    win = cache.index_select(0, table.flatten()).view(b, table.shape[1] * bs, -1)[..., :dc]
    s_ctx = win.shape[1]
    rel = (torch.arange(s_ctx, device=x.device).view(1, s_ctx) - positions.long().view(b, 1)).unsqueeze(-1)
    new = (rel == 0).to(win.dtype) * ik.to(win.dtype).reshape(b, 1, dc)  # this step's key at rel 0, zeros after it
    win = torch.where(rel < 0, win, new)  # positions after the current one can hold NaN in HBM: not read
    return iq, win.to(ik.dtype)


def qsa_sparse_decode_v2(attn, x, positions, meta, idx_meta):
    """:func:`layers._qsa_sparse` with ``num_valid=None, decode=True`` (its lines otherwise)."""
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
    iq, win = window_decode(attn, x, positions, idx_meta)
    scores, complete, nb = L._qsa_cheap_scores(ix, iq, win, positions)
    kk = min(ix.block_topk, nb)
    top = _topk_dim(scores.reshape(b * t, nb), kk, -1)[1].view(b, t, kk)  # [B, T, kk], sorted by score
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


def _paged_decode_v2(attn, x, positions, meta, num_valid=None, idx_meta=None):
    if not (attn.dense or idx_meta is None) and L._qsa_sparse_fits(attn, meta, 1):
        return qsa_sparse_decode_v2(attn, x, positions, meta, idx_meta)
    return _ORIG_PAGED_DECODE(attn, x, positions, meta, num_valid, idx_meta)


def install() -> bool:
    """Wrap ``layers._paged_decode`` when the switch is on (idempotent). Returns whether decode v2 is active."""
    if not ENABLED:
        return False
    L._paged_decode = _paged_decode_v2
    return True
