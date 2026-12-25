# SPDX-License-Identifier: Apache-2.0
"""QSA decode with the attention core on nkilib ``attention_tkg`` (block KV).

:func:`qsa_sparse_decode_tkg` is :func:`qsa_decode_v2.qsa_sparse_decode_v2` (same inputs / outputs, T = 1) with the
gather + where(keep) + cat(own) + SDPA lines replaced by one ``attention_tkg`` call on the four-token-block view of
the cache (``kernels/qsa_tkg.py`` ``qsa_attn_tkg``). The indexer window (``qsa_decode_v2.window_decode``, looked up
at call time), the scores, the top-k, keep / own, the gate, o_proj and the all-reduce are v2's lines.

Kernel inputs, per sequence:
  table  [B, 768] int32: the 513 selected four-token blocks as pool indices ``pblk * per + blk % per`` (kvh = 1), then
         -1. 768 * 4 = 3072 keeps the kernel's block_len at 4 under LNC = 2 (640 resizes it to 2 and is slower).
  mask   [3072, B, H, 1] uint8 in the kernel's shuffled block-KV order: keep for the 2052 selected rows, 0 for the
         padding, own on the last slot. The kernel writes this step's k / v on the last slot (tail overwrite), which is
         padding, so no selected row is lost.
NaN safety. attention_tkg loads V for every table slot, masked or not: -1 slots are remapped to real pool blocks
(``_fill_inactive_block_slots_with_spread``), and 0 * NaN in the PV matmul makes the whole output NaN. So:
  - a selected block with no kept row (a top-k block >= the open block, or a fully-future open block) is redirected
    to the four-token block of this step's position (an allocated block of this sequence, written up to pos). Without
    this the block can be the null block 0, which padding rows write with values that are not guaranteed finite;
  - the -1 padding slots land on pool blocks >= 128 (vLLM blocks >= 1) with this table layout;
  - the KV caches must not hold NaN anywhere else: the V2 runner allocates them with torch.zeros, and zero_kv.py
    re-zeroes them once before bind_kv_cache.
Shapes outside the tested set fall back to qsa_sparse_decode_v2 (decided at trace time from Python ints).

On by default; ``QWEN4_EXP_QSA_DECODE_TKG=0`` turns it off. :func:`install` wraps ``layers._paged_decode``; with the
switch off nothing is patched.
"""

import os

import torch

from . import qsa_decode_v2 as V2
from .kernels.qsa_tkg import qsa_attn_tkg
# Module level (an import inside the traced layer breaks the graph).
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config

L = V2.L
_topk_dim = V2._topk_dim
ENABLED = os.environ.get("QWEN4_EXP_QSA_DECODE_TKG", "1") != "0"
_ORIG_PAGED_DECODE = L._paged_decode
_LNC = 2  # the only LNC tested
_KERNEL = wrap_nki(qsa_attn_tkg)[_LNC]
_LNC_OK = get_logical_nc_config() == _LNC  # read once at import: an os.environ read inside the traced layer is avoided
M_TBL = 768  # four-token blocks per table row (>= kk + 1 = 513)
RBL = 4  # block_len after the kernel's resize at M_TBL = 768, LNC = 2, B in (1, 2), 3 q heads
TESTED_BUCKETS = (8192, 20480, 49152)


def tkg_fits(attn, x, meta) -> bool:
    """Trace-time gate (Python ints only): the tested shapes, else qsa_sparse_decode_v2 runs."""
    b, t, _ = x.shape
    ix = attn.indexer
    bs = attn.k_cache.shape[2]
    s_ctx = meta["block_table_tensor"].shape[1] * bs
    return (t == 1 and b in (1, 2) and attn.num_heads == 3 and attn.head_dim == 256 and ix.ratio == 4 and bs == 512
            and ix.block_topk == 512 and s_ctx in TESTED_BUCKETS and attn.k_cache.dtype == torch.bfloat16
            and attn.v_cache.dtype == torch.bfloat16 and _LNC_OK)


def tkg_inputs(q, k_new, v_new, k_cache, v_cache, rows4, keep, own, pos_blk4, real_row):
    """The attention_tkg block-KV inputs. q [B, H, D]; k_new / v_new [B, 1, 1, D]; rows4 [B, kk + 1] pool indices of
    the selected four-token blocks; keep [B, (kk + 1) * r] bool; own [B, 1] bool; pos_blk4 [B] the four-token block of
    this step's position; real_row [B] bool (slot >= 0). A padding row (slot -1) gets a table of -1 only: its table is
    the null block 0, which padding rows write with values that are not guaranteed finite, while the kernel remaps -1
    slots of table row >= 1 to pool blocks >= 128 (vLLM blocks >= 1). Its output is not used either way."""
    b, nh, d = q.shape
    kk1 = rows4.shape[1]
    r = RBL
    n = kk1 * r
    any_keep = keep.view(b, kk1, r).any(-1)
    rows4 = torch.where(any_keep, rows4, pos_blk4.view(b, 1))  # masked blocks read a block of this sequence
    abt = torch.cat([rows4.to(torch.int32), torch.full((b, M_TBL - kk1), -1, dtype=torch.int32, device=q.device)], 1)
    abt = torch.where(real_row.view(b, 1), abt, torch.full_like(abt, -1))
    s_prior = M_TBL * r
    lin = torch.cat([keep, torch.zeros(b, s_prior - n - 1, dtype=torch.bool, device=q.device), own.view(b, 1)], 1)
    nfold = s_prior // (128 * RBL)  # kernel order: HBM index (fold, off, p) holds token fold * 128 * RBL + p * RBL + off
    sh = lin.view(b, nfold, 128, RBL).permute(0, 1, 3, 2).reshape(b, s_prior)
    mask = sh.t().reshape(s_prior, b, 1, 1).expand(s_prior, b, nh, 1).to(torch.uint8).contiguous()
    qs = (q.reshape(b * nh, d) * d**-0.5).to(q.dtype).t().contiguous()  # [D, B * H]; 1/16 is exact in bf16
    ka = k_new.reshape(b, d).to(q.dtype).t().contiguous()  # [D, B]
    va = v_new.reshape(b, 1, 1, d).to(q.dtype).contiguous()
    return qs, ka, va, k_cache.view(-1, r, d), v_cache.view(-1, r, d), mask, abt.contiguous()


def qsa_sparse_decode_tkg(attn, x, positions, meta, idx_meta):
    """:func:`qsa_decode_v2.qsa_sparse_decode_v2` with the attention core on attention_tkg (its lines otherwise)."""
    if not tkg_fits(attn, x, meta):
        return V2.qsa_sparse_decode_v2(attn, x, positions, meta, idx_meta)
    b, t, _ = x.shape
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    assert kvh == 1, f"qsa_sparse_decode_tkg needs one KV head per rank (attention group of 8 ranks), got {kvh}"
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
    iq, win = V2.window_decode(attn, x, positions, idx_meta)  # module attribute: pooled_keys rebinds it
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
    rows4 = (pblk * per + (blocks % per).view(b, t, 1, kk + 1)).view(b, kk + 1)  # kvh == 1
    n = (kk + 1) * r

    i = torch.arange(t, device=x.device)
    own = i.view(1, 1, t) <= i.view(1, t, 1)
    cols = (start + i.view(1, t)).clamp(max=s_ctx - 1)
    cb = (cols // r).view(b, 1, 1, t)
    in_top = ((top.unsqueeze(-1) == cb) & (top < c).unsqueeze(-1)).any(dim=2)
    own = own & (in_top | ((cb.view(b, 1, t) == c) & (cols.view(b, 1, t) <= pos.view(b, t, 1))))

    p0 = start.view(b)
    pos_blk4 = table.gather(1, (p0 // bs).clamp(0, table.shape[1] - 1).view(b, 1)).view(b) * per + (p0 % bs) // r
    out = _KERNEL(*tkg_inputs(q.reshape(b, attn.num_heads, d), k_new, v_new, attn.k_cache, attn.v_cache, rows4,
                              keep.view(b, n), own.view(b, 1), pos_blk4, slots.view(b) >= 0))  # [B, H, D, 1]
    out = out.permute(0, 3, 1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
    return L.all_reduce(attn.o_proj(out), attn.tp)


def _paged_decode_tkg(attn, x, positions, meta, num_valid=None, idx_meta=None):
    if not (attn.dense or idx_meta is None) and L._qsa_sparse_fits(attn, meta, 1):
        return qsa_sparse_decode_tkg(attn, x, positions, meta, idx_meta)
    return _ORIG_PAGED_DECODE(attn, x, positions, meta, num_valid, idx_meta)


def install() -> bool:
    """Wrap ``layers._paged_decode`` when the switch is on (idempotent). Returns whether decode tkg is active.

    Non-QSA steps go to the ``layers._paged_decode`` bound when this module was imported (the original, or
    qsa_decode_v2's wrapper if that was installed first; both route non-QSA steps to the original). Decode v2 does not
    need to be on: shapes outside the tested set call qsa_sparse_decode_v2 directly."""
    if not ENABLED:
        return False
    L._paged_decode = _paged_decode_tkg
    return True
