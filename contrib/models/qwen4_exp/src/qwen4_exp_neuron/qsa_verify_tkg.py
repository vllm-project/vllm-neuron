# SPDX-License-Identifier: Apache-2.0
"""The attention core of the MTP verify / draft-first-pass QSA step (T = 2..4 tokens per row) on nkilib
``attention_tkg`` with B * T kernel rows, one per query token, as the T = 1 decode tkg path runs it.

Which steps. ``qsa_decode_multi._paged_prefill_multi`` sends the QSA steps with T = 2..4 and ``num_valid`` None (MTP
target verify, MTP draft first pass) to ``qsa_decode_multi.qsa_sparse_multi``. :func:`install` rebinds that module
attribute (looked up at call time), so no other graph traces this code: prefill (T > 4, ``num_valid`` given) and the
T = 1 decode steps (``layers._paged_decode``) never reach it.

What changes. The lines after the top-k of ``qsa_sparse_multi`` (blocks / keep / rows / index_select gathers / where /
own / cat / SDPA; about 11 ms per verify step at the 8K bucket, mostly 1-byte DMAs of the bool masks over the 12 QSA
layers) are replaced by ``qsa_decode_tkg``'s inputs + kernel on n = B * T rows:

  1. Writes, once per step, exactly as ``qsa_sparse_multi``: K / V of the T tokens (``kv_write``), the raw indexer
     keys and the pooled rows of the touched 4-token blocks (``qsa_decode_multi.window_multi``: the pooled window,
     the in-graph pooled rows of the touched blocks substituted, never read back as stored in this step).
  2. Scores [B, T, nb] and the block top-k on B * T rows (odd counts padded by one copied row: the rotational
     kernel at LNC 2), taken as a set (:func:`_topk_unsorted`).
  3. Each token (b, i) becomes decode row n = b * T + i at p = start + i with row b's block table. The decode rule
     (``qsa_decode_tkg``): selected complete blocks (top < c) and the open block c = (p + 1) // 4, cache rows < p,
     plus this token's own key through the kernel's active slot (``own`` = its block selected or open). Step tokens
     j < i are cache rows < p (written in step 1). This equals ``qsa_sparse_multi``'s ``keep`` (< start) plus its
     ``own`` columns j <= i.
  4. :func:`tkg_inputs` (table [n, 768] int32, uint8 mask [3072, n, H, 1] in the kernel's shuffled block-KV order,
     masked selected blocks redirected to the token's own 4-token block, rows with slot -1 get a table of -1) and
     ``qsa_decode_tkg._KERNEL`` -> [n, H, D, 1], gate, o_proj, all-reduce.

What it does NOT do: each of the n rows running the decode path's own writes (``window_decode_pooled`` per row). A
4-token block touched by several tokens of a row would get several different partial pooled rows scattered to the
same pk row in one graph (undefined order on the device) and read back as stored in the same graph.

NaN safety as decode tkg: the K / V caches are zeroed before bind (``zero_kv.py``).

On by default; ``QWEN4_EXP_QSA_VERIFY_TKG=0`` turns it off (read at import). Shapes outside :func:`fits` (decode
buckets 8192 / 20480 / 32768 / 49152, B * T <= 8) run ``qsa_sparse_multi`` unchanged. Module-level imports only (no
import inside traced code), no Python state written inside traced code.
"""

import os

import torch

from . import fast_topk as _FK
from . import layers as L
from . import qsa_decode_multi as QM
from . import qsa_decode_tkg as DT

ENABLED = os.environ.get("QWEN4_EXP_QSA_VERIFY_TKG", "1") != "0"
BUCKETS = (8192, 20480, 32768, 49152)  # decode buckets (s_ctx of the step)
MAX_ROWS = 8  # B * T
_ORIG_MULTI = QM.qsa_sparse_multi  # rebound by install() to the function bound at that time


def fits(attn, x, meta) -> bool:
    """Trace-time gate (Python ints only): the decode tkg shapes with n = B * T rows, else qsa_sparse_multi runs."""
    b, t, _ = x.shape
    ix = attn.indexer
    bs = attn.k_cache.shape[2]
    s_ctx = meta["block_table_tensor"].shape[1] * bs
    return (2 <= t <= L._QSA_SPARSE_MAX_T and b * t <= MAX_ROWS and attn.num_heads == 3 and attn.num_kv_heads == 1
            and attn.head_dim == 256 and ix.ratio == 4 and bs == 512 and ix.block_topk == 512 and s_ctx in BUCKETS
            and attn.k_cache.dtype == torch.bfloat16 and attn.v_cache.dtype == torch.bfloat16 and DT._LNC_OK)


def tkg_inputs(q, k_new, v_new, k_cache, v_cache, rows4, keep, own, pos_blk4, real_row):
    """``qsa_decode_tkg.tkg_inputs`` with B * T rows, built without a concatenate (neuronx-cc failed on a concatenate
    at B * T = 4, NCC_IFML902): pad + select. Same bytes as ``qsa_decode_tkg.tkg_inputs``."""
    b, nh, d = q.shape
    kk1 = rows4.shape[1]
    r = DT.RBL
    n = kk1 * r
    any_keep = keep.view(b, kk1, r).any(-1)
    rows4 = torch.where(any_keep, rows4, pos_blk4.view(b, 1))
    s_prior = DT.M_TBL * r
    abt = torch.nn.functional.pad(rows4.to(torch.int32), (0, DT.M_TBL - kk1), value=-1)
    abt = torch.where(real_row.view(b, 1), abt, torch.full_like(abt, -1))
    lin = torch.nn.functional.pad(keep.to(torch.uint8), (0, s_prior - n))
    last = torch.arange(s_prior, device=q.device) == s_prior - 1
    lin = torch.where(last.view(1, s_prior), own.view(b, 1).to(torch.uint8), lin)
    nfold = s_prior // (128 * r)
    sh = lin.view(b, nfold, 128, r).permute(0, 1, 3, 2).reshape(b, s_prior)
    mask = sh.t().reshape(s_prior, b, 1, 1).expand(s_prior, b, nh, 1).contiguous()
    qs = (q.reshape(b * nh, d) * d**-0.5).to(q.dtype).t().contiguous()
    ka = k_new.reshape(b, d).to(q.dtype).t().contiguous()
    va = v_new.reshape(b, 1, 1, d).to(q.dtype).contiguous()
    return qs, ka, va, k_cache.view(-1, r, d), v_cache.view(-1, r, d), mask, abt.contiguous()


def _topk_unsorted(tensor, k, dim):
    """The block top-k as a set: the rotational stages with sorted=False and no sort (``fast_topk``'s kernel config).
    The verify rule uses ``top`` as a set (the keep mask is per element, rows4 gathers by index, in_top uses any), so
    the order only changes the kernel's summation order. Outside the envelope: the sorted ``_topk_dim``."""
    if not _FK.fits(tensor, k, dim):
        return QM._topk_dim(tensor, k, dim)
    width = tensor.shape[-1]
    lead = tensor.shape[:-1]
    inp2d = tensor.reshape(-1, width)
    config = _FK._unsorted_config(inp2d.shape[0], width, k, getattr(_FK.nl, _FK.torch_to_nki_dtype(inp2d.dtype)))
    vals, idx = _FK._launch_unsorted(inp2d, config)
    return vals.reshape(*lead, k), idx.to(torch.int64).reshape(*lead, k)


def qsa_sparse_multi_tkg(attn, x, positions, meta, idx_meta):
    """``qsa_decode_multi.qsa_sparse_multi`` (same inputs / outputs, T = 2..4) with the attention core on
    attention_tkg over B * T rows (module docstring)."""
    if not fits(attn, x, meta):
        return _ORIG_MULTI(attn, x, positions, meta, idx_meta)
    b, t, _ = x.shape
    n = b * t
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    ix = attn.indexer
    r = ix.ratio
    # 1. writes, once: K / V of the T tokens, then the raw indexer keys + the touched pooled rows (window_multi)
    slots = meta["slot_mapping"].long()
    rows_kv = L.kv_rows(slots, attn.k_cache)
    L.kv_write(attn.k_cache, rows_kv, k.reshape(n, kvh, d))
    L.kv_write(attn.v_cache, rows_kv, v.reshape(n, kvh, d))
    pos = positions.long()
    iq, win = QM.window_multi(attn, x, positions, idx_meta)
    scores, complete, nb = L._qsa_cheap_scores(ix, iq, win, positions)  # [B, T, nb]
    # 2. block top-k on the B * T rows (odd counts padded: the rotational kernel at LNC 2)
    kk = min(ix.block_topk, nb)
    s2d = scores.reshape(n, nb)
    if n % 2:
        s2d = torch.cat([s2d, s2d[-1:]], dim=0)
    top = _topk_unsorted(s2d, kk, -1)[1][:n].view(n, 1, kk)  # [n, 1, kk], a set (not sorted)
    # 3. the decode rule per token row (qsa_decode_tkg's lines with b -> n, t -> 1, start -> p)
    p = pos.reshape(n, 1)
    c = complete.reshape(n, 1, 1)
    blocks = torch.cat([top, c.clamp(max=nb - 1)], dim=-1)  # [n, 1, kk + 1]: the top-k, then the open block
    tokp = blocks.unsqueeze(-1) * r + torch.arange(r, device=x.device)  # [n, 1, kk + 1, r]
    pv = p.view(n, 1, 1, 1)
    keep = torch.cat([(top < c).unsqueeze(-1).expand(n, 1, kk, r),
                      (tokp[:, :, kk:] >= (c * r).unsqueeze(-1)) & (tokp[:, :, kk:] <= pv)], dim=2)
    keep = keep & (tokp < pv)  # cache rows < p_i: the past and this step's tokens j < i (written above)
    per = bs // r
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    nblk = table.shape[1]
    s_ctx = nblk * bs
    tab_n = table.unsqueeze(1).expand(b, t, nblk).reshape(n, nblk)  # row b's table for each of its T tokens
    pblk = tab_n.gather(1, (blocks // per).view(n, -1))  # [n, kk + 1]
    rows4 = pblk * per + (blocks % per).view(n, kk + 1)  # kvh == 1
    cols = p.clamp(max=s_ctx - 1)  # [n, 1] this token's own key position
    cb = cols // r
    top2 = top.view(n, kk)
    in_top = ((top2 == cb) & (top2 < c.view(n, 1))).any(dim=-1, keepdim=True)  # [n, 1]
    own = in_top | ((cb == c.view(n, 1)) & (cols <= p))
    p0 = p.view(n)
    pos_blk4 = tab_n.gather(1, (p0 // bs).clamp(0, nblk - 1).view(n, 1)).view(n) * per + (p0 % bs) // r
    k_new = k.reshape(n, 1, 1, d).to(attn.k_cache.dtype)
    v_new = v.reshape(n, 1, 1, d).to(attn.v_cache.dtype)
    out = DT._KERNEL(*tkg_inputs(q.reshape(n, attn.num_heads, d), k_new, v_new, attn.k_cache, attn.v_cache, rows4,
                                    keep.view(n, (kk + 1) * r), own, pos_blk4, slots.view(n) >= 0))  # [n, H, D, 1]
    out = out.permute(0, 3, 1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
    return L.all_reduce(attn.o_proj(out), attn.tp)


def install() -> bool:
    """Rebind ``qsa_decode_multi.qsa_sparse_multi`` (idempotent) when the switch is on. Returns whether it is active.
    Needs the multi-token path (qsa_decode_multi, on by default) to route the steps here; without it nothing calls
    this function."""
    global _ORIG_MULTI
    if not ENABLED:
        return False
    if QM.qsa_sparse_multi is not qsa_sparse_multi_tkg:
        _ORIG_MULTI = QM.qsa_sparse_multi
        QM.qsa_sparse_multi = qsa_sparse_multi_tkg
    return True


def uninstall() -> None:
    """Restore (CPU tests switch worlds in one process)."""
    if QM.qsa_sparse_multi is qsa_sparse_multi_tkg:
        QM.qsa_sparse_multi = _ORIG_MULTI

