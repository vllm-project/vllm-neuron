# SPDX-License-Identifier: Apache-2.0
"""QSA prefill v2: the block-mask QSA prefill (:func:`layers._paged_prefill_qsa`) with the top-k block selection done
by one NKI kernel (``kernels/qsa_select.py``) instead of ``torch.topk`` + ``scatter``, and the attention on
``kernels/qsa_attention_cte.py`` ``qsa_attention_cte_v2`` (attention_cte with the bias built on chip from the uint8
window block map [T, S/4]; no [T, S + T] mask tensor).

On by default; ``QWEN4_EXP_QSA_PREFILL_V2=0`` turns it off (read at import). :func:`install` then wraps
``layers._paged_prefill`` so that a QSA prefill chunk that :func:`fits` runs :func:`paged_prefill_qsa_v2`; every other
step runs the original function. With the switch off nothing is patched.

Selection: the k best complete blocks per query by score (ties at the k-th score by the lowest block index; a row with
fewer than k complete blocks takes all of them), plus the open block, as in ``_qsa_cheap_blocks``. ``torch.topk``'s
choice among tied scores is unspecified, so the two forms agree on every row without a tie at the k-th score.

Attention: the prior segment is the window padded by T zero keys (prior_used_len = S), so the kernel's contract
start + T <= S + T holds for every chunk, also a padded last chunk near the end of its context bucket. The kernel's
unnormalized flash accumulator stays in fp32 between key sections (``fp32_flash_acc``).
"""

import os

import torch

from . import layers as L
# Resolved here, not in _select: an import inside traced code makes dynamo give up on the frame.
from .kernels.qsa_attention_cte import qsa_attention_cte_v2
from .kernels.qsa_select import qsa_select_v1

ENABLED = os.environ.get("QWEN4_EXP_QSA_PREFILL_V2", "1") != "0"
_CTE_EXTRA = {"fp32_flash_acc": True}
_ORIG_PAGED_PREFILL = L._paged_prefill
_TILE = 128


def thr_select_ref(scores: torch.Tensor, k: int) -> torch.Tensor:
    """The kernel's selection in torch (CPU reference): ``[..., nb]`` fp32 (>= +0 or -inf) -> bool ``[..., nb]``."""
    bits = scores.contiguous().view(torch.int32)
    thr = torch.zeros(scores.shape[:-1] + (1,), dtype=torch.int32, device=scores.device)
    for b in range(30, -1, -1):
        cand = thr | (1 << b)
        thr = torch.where((bits >= cand).sum(-1, keepdim=True) >= k, cand, thr)
    gt, eq = bits > thr, bits == thr
    return gt | (eq & (torch.cumsum(eq.int(), dim=-1) <= k - gt.sum(-1, keepdim=True)))


def _select(scores: torch.Tensor, k: int) -> torch.Tensor:
    b, t, nb = scores.shape
    if scores.device.type == "cpu":
        return thr_select_ref(scores, k)
    sel = L._nki(qsa_select_v1)(scores=scores.reshape(b * t, nb).contiguous(), k=k)
    return sel.view(b, t, nb).to(torch.bool)


def select_blocks(scores: torch.Tensor, complete: torch.Tensor, k: int) -> torch.Tensor:
    """``[B, T, nb]`` bool: the selected complete blocks or the open block (``j == complete``), ``j <= complete``."""
    nb = scores.shape[-1]
    j = torch.arange(nb, device=scores.device).view(1, 1, nb)
    c = complete.unsqueeze(-1)
    return (_select(scores, k) | (j == c)) & (j <= c)


def _lnc() -> int:
    try:
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        return int(get_logical_nc_config())
    except Exception:  # CPU tests
        return 1


def fits(attn, x, meta, idx_meta) -> bool:
    """A QSA prefill chunk whose shapes the kernels take: rows (B * T) a multiple of 128 * LNC, blocks a multiple of 128,
    the key and indexer windows of the same width, 4-key blocks and T a multiple of 512."""
    b, t = x.shape[0], x.shape[1]
    if attn.dense or idx_meta is None or t <= L._QSA_SPARSE_MAX_T:
        return False
    ix = attn.indexer
    s = meta["block_table_tensor"].shape[1] * attn.k_cache.shape[2]
    s_idx = idx_meta["block_table_tensor"].shape[1] * attn.idx_cache.shape[2]
    if s != s_idx or s % ix.ratio:
        return False
    nb = s // ix.ratio
    if ix.ratio != 4 or t % 512:  # the kernel: 4-key blocks, prior length % 512
        return False
    return nb % _TILE == 0 and (b * t) % (_TILE * _lnc()) == 0


def cte_blk_inputs(q, k_new, v_new, kp, vp, blk, start, i: int) -> dict:
    """``qsa_attention_cte_v2`` arguments for request ``i``: q [B, T, H, D] (scaled here by D**-0.5, the kernel runs
    with scale 1.0), k_new / v_new [B, KVH, T, D], kp / vp [B, KVH, S, D] (window, zero at j >= start), blk [B, T, S/4]
    bool, start [B, 1]. The prior is padded by T zero keys and blk by T/4 zero columns (prior_used_len = S)."""
    t, d = q.shape[1], q.shape[3]
    s_ctx = kp.shape[2]
    z = kp.new_zeros(kp.shape[1], t, d)
    return dict(
        q=(q[i].transpose(0, 1).float() * d**-0.5).to(q.dtype).contiguous(),  # [H, T, D]
        k=k_new[i].to(q.dtype), v=v_new[i].to(q.dtype),  # [KVH, T, D]
        blk=torch.cat([blk[i], blk.new_zeros(t, t // 4)], dim=-1).to(torch.uint8),  # [T, (S + T) / 4]
        start=start[i].to(torch.int32),  # (1,)
        k_prior=torch.cat([kp[i], z], dim=1).to(q.dtype), v_prior=torch.cat([vp[i], z], dim=1).to(q.dtype),
        prior_used_len=torch.full((1,), s_ctx, dtype=torch.int32, device=q.device),
    )


def _attn_cte_blk(q, k_new, v_new, kp, vp, blk, start):
    """[B, T, H, D] attention output; one kernel call per request (the block map is per request)."""
    outs = []
    for i in range(q.shape[0]):
        o = L._nki(qsa_attention_cte_v2)(**cte_blk_inputs(q, k_new, v_new, kp, vp, blk, start, i), scale=1.0, **_CTE_EXTRA,
                                         causal_mask=True, tp_q=True, tp_k=True, tp_out=False)  # [H, T, D]
        outs.append(o.transpose(0, 1))
    return torch.stack(outs)


def paged_prefill_qsa_v2(attn, x, positions, meta, num_valid=None, idx_meta=None):
    """:func:`layers._paged_prefill_qsa` with :func:`select_blocks` and the attention on the kernel."""
    b, t, _ = x.shape
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    slots = meta["slot_mapping"].long()
    k_new = k.transpose(1, 2).to(attn.k_cache.dtype)  # [B, KVH, T, D]
    v_new = v.transpose(1, 2).to(attn.v_cache.dtype)
    rows_kv = L.kv_rows(slots, attn.k_cache)
    L.kv_write(attn.k_cache, rows_kv, k.reshape(b * t, kvh, d))
    L.kv_write(attn.v_cache, rows_kv, v.reshape(b * t, kvh, d))
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    nblk = table.shape[1]

    def window(cache):
        w = cache.index_select(0, table.flatten()).view(b, nblk, kvh, bs, d)
        return w.permute(0, 2, 1, 3, 4).reshape(b, kvh, nblk * bs, d)

    kc, vc = window(attn.k_cache), window(attn.v_cache)
    s_ctx = kc.shape[2]
    start = positions[:, :1].long()  # [B, 1]
    past = torch.arange(s_ctx, device=x.device).view(1, s_ctx) < start  # [B, S]
    kp = torch.where(past.view(b, 1, s_ctx, 1), kc, 0.0)  # unwritten / future window rows may hold NaN: 0 * NaN
    vp = torch.where(past.view(b, 1, s_ctx, 1), vc, 0.0)
    ix = attn.indexer
    iq, win = L._qsa_cheap_window(attn, x, positions, idx_meta, start, num_valid)
    scores, complete, nb = L._qsa_cheap_scores(ix, iq, win, positions)
    blk = select_blocks(scores, complete, min(ix.block_topk, nb))  # [B, T, nb]
    out = _attn_cte_blk(q, k_new, v_new, kp, vp, blk, start)
    out = out.reshape(b, t, -1) * torch.sigmoid(gate)
    return L.all_reduce(attn.o_proj(out), attn.tp)


def _paged_prefill_v2(attn, x, positions, meta, num_valid=None, idx_meta=None):
    if fits(attn, x, meta, idx_meta) and not (L._QSA_DENSE_SHORT and L._qsa_dense_short_fits(attn, meta, idx_meta, x.shape[1])):
        return paged_prefill_qsa_v2(attn, x, positions, meta, num_valid, idx_meta)
    return _ORIG_PAGED_PREFILL(attn, x, positions, meta, num_valid, idx_meta)


def install() -> bool:
    """Wrap ``layers._paged_prefill`` when the switch is on (idempotent). Returns whether v2 is active."""
    if not ENABLED:
        return False
    L._paged_prefill = _paged_prefill_v2
    return True
