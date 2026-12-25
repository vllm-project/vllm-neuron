# SPDX-License-Identifier: Apache-2.0
"""Global-layer KV layout: decode context parallelism (DCP) and a K-only cache for the K=V layers.

Pure torch (no vLLM / nki imports), so the unit tests check exactly the functions ``Gemma4Attention`` runs.

**Why.** With more TP ranks than global KV heads (Gemma 4 31B: 4 global KV heads, head_dim 512), each global KV head
is replicated on ``R = TP / heads`` ranks, and each of them stores the whole sequence. At 16K+ contexts decode is
bound by reading that cache. Two independent options remove the duplication:

- **DCP** (``GEMMA4_GLOBAL_DCP``): the ``D`` ranks that hold the same global KV head (D divides R; consecutive TP
  ranks, the same layout as the weight loader's ``kv_rank = rank // R``) each store a different slice of the tokens.
  Decode all-gathers Q over the D ranks, each rank attends over its own rows and returns the partial output and its
  log-sum-exp (LSE), and an exact LSE merge plus a reduce-scatter gives each rank the output of its own heads.
- **K-only** (``GEMMA4_KONLY_KV``, K=V layers only): ``k_prerope = k_norm.weight * v`` exactly in bf16 (k_norm and
  v_norm normalize the same projection, and k_norm then scales by its weight), so the cache stores V only (the
  normalized projection, before the weight and RoPE) and K is derived at read time: ``K = rope(w * V)``. Half the
  cache, the same values as the torch-path K.

**How the runner is told.** Nothing in the runner changes (its DCP stays 1). The global layers declare a smaller
``head_size`` (``head_dim / (D * kf)``, kf = 2 with K-only) in their ``LayerSpec``; vLLM's hybrid page unification
then gives that KV group a block ``bs_g`` that many times larger than the sliding layers', at the same page bytes.
One page then holds ``bs_g`` tokens of the sequence, of which each rank stores its ``rpp = bs_g / D`` rows:

- owner of in-page offset ``o``: ``o // rpp`` (contiguous runs, so every write and read is a whole-row DMA);
- local row ``o % rpp``. Without K-only the K rows are in the K plane of the page and the V rows at the same place in
  the V plane (the standard layout, ``rpp`` rows per plane). With K-only the page's ``rpp`` rows fill the K plane's
  ``rpp / 2`` rows of the page first, then the V plane's.

The token owned by rank ``d`` at local row ``j * rpp + r`` of the gathered table (table column ``j``) is at
position ``j * bs_g + d * rpp + r``.
"""

import torch

# Finite stand-ins for -inf (no inf arithmetic in the device graph).
_NEG = -1.0e30


def parse_dcp_flag(value: str) -> str | int:
    """``GEMMA4_GLOBAL_DCP``: "0" (off), "auto" (D = number of replicas of a global KV head) or an integer D."""
    v = (value or "0").strip().lower()
    if v in ("0", "off", "false", "no", ""):
        return 0
    if v == "auto":
        return "auto"
    try:
        d = int(v)
    except ValueError:
        raise ValueError(
            f"GEMMA4_GLOBAL_DCP={value!r}: use 0, auto or an integer"
        ) from None
    if d < 1:
        raise ValueError(f"GEMMA4_GLOBAL_DCP={value!r}: must be >= 1")
    return 0 if d == 1 else d


def parse_konly_flag(value: str) -> bool:
    """``GEMMA4_KONLY_KV``: "1" caches V only on the K=V global layers, "0" (default) caches K and V."""
    v = (value or "0").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"GEMMA4_KONLY_KV={value!r}: use 0 or 1")


def resolve_layout(
    dcp_flag, konly_flag: bool, *, eligible: bool, k_eq_v: bool, num_kv_replicas: int
) -> tuple[int, bool]:
    """``(D, konly)`` of one layer. ``eligible``: a Gemma 4 global layer that projects its own K/V (not KV-shared)."""
    if not eligible:
        return 1, False
    konly = bool(konly_flag and k_eq_v)
    if dcp_flag == "auto":
        d = num_kv_replicas
    elif dcp_flag:
        d = int(dcp_flag)
        if num_kv_replicas % d:
            raise ValueError(
                f"GEMMA4_GLOBAL_DCP={d}: must divide the replicas per global KV head ({num_kv_replicas} at this TP)"
            )
    else:
        d = 1
    return max(d, 1), konly


def declared_head_size(head_dim: int, dcp: int, konly: bool) -> int:
    """``head_size`` the layer declares to the runner, so its page holds ``dcp * kf`` times more tokens."""
    div = dcp * (2 if konly else 1)
    if head_dim % div:
        raise ValueError(
            f"head_dim {head_dim} is not divisible by DCP x K-only factor {div}"
        )
    return head_dim // div


def logical_kv_dims(kshape, head_dim: int, dcp: int, konly: bool):
    """From the bound K plane ``[n, 1, bs_g, head_size]``: ``(kv_dims, bs_g, rpp)``.

    ``kv_dims = (n, 1, rows_per_plane, head_dim)`` is the shape the flat-cache kernels see; ``rpp`` the rows this rank
    stores per page (both planes together with K-only).
    """
    n, heads, bs_g, hs = (int(x) for x in kshape)
    assert heads == 1, f"global DCP / K-only needs 1 KV head per rank, got {heads}"
    rows_per_plane = bs_g * hs // head_dim
    rpp = bs_g // dcp
    assert rows_per_plane * (2 if konly else 1) == rpp, (bs_g, hs, head_dim, dcp, konly)
    if konly:
        assert rpp % 2 == 0
    return (n, 1, rows_per_plane, head_dim), bs_g, rpp


def write_row_index(slots, bs_g: int, rpp: int, dcp_rank, n_blocks: int, konly: bool):
    """Flat cache rows (``head_dim`` wide) this rank writes for ``slots`` (``[T]``, -1 = pad).

    Returns ``rows`` ``[T]`` (K-only: the V row; else the K row, the V row is ``rows + n_blocks * rpp``) with an
    out-of-range value ``2 * n_blocks * rows_per_plane`` for tokens another rank owns and for pads (the write kernel
    skips out-of-range rows).
    """
    slots = slots.to(torch.int64).reshape(-1)
    rows_per_plane = rpp // 2 if konly else rpp
    oob = 2 * n_blocks * rows_per_plane
    valid = slots >= 0
    s = torch.clamp(slots, min=0)
    page = s // bs_g
    off = s % bs_g
    owner = off // rpp
    lr = off % rpp
    rank = (
        dcp_rank.to(torch.int64).reshape(-1)[:1]
        if torch.is_tensor(dcp_rank)
        else int(dcp_rank)
    )
    mine = valid & (owner == rank) & (page < n_blocks)
    if konly:
        plane = lr // rows_per_plane
        row = (
            plane * (n_blocks * rows_per_plane)
            + page * rows_per_plane
            + lr % rows_per_plane
        )
    else:
        row = page * rpp + lr
    return torch.where(mine, row, torch.full_like(row, oob))


def local_positions(n_cols: int, bs_g: int, rpp: int, dcp_rank, device=None):
    """Sequence position of every gathered local row (``[n_cols * rpp]``, table column-major)."""
    j = torch.arange(n_cols, dtype=torch.int64, device=device).view(-1, 1)
    r = torch.arange(rpp, dtype=torch.int64, device=device).view(1, -1)
    rank = (
        dcp_rank.to(torch.int64).reshape(-1)[:1].view(1, 1)
        if torch.is_tensor(dcp_rank)
        else int(dcp_rank)
    )
    return (j * bs_g + rank * rpp + r).reshape(-1)


def gather_block_ids(block_table, n_blocks: int, spread: bool):
    """Flat pool block ids of a decode block table (``[B, nb]``, -1 = unallocated) for the KV gather: ``[B * nb]``.

    Unallocated entries are read and then masked (or belong to a padding row), so any in-range block will do.
    ``spread=False`` clamps them to block 0, so every one of them reads the same block; ``spread=True`` gives
    entry ``i`` of the flattened table block ``i % n_blocks``, which spreads those reads over distinct blocks (the
    same idea as nki-library's spread of inactive block-table slots). Allocated entries are unchanged either way.
    """
    ids = block_table.reshape(-1)
    if not spread:
        return torch.clamp(ids, min=0)
    fill = torch.remainder(
        torch.arange(ids.shape[0], dtype=ids.dtype, device=ids.device), n_blocks
    )
    return torch.where(ids < 0, fill, ids)


def pages_to_rows(k_blocks, v_blocks, konly: bool):
    """Gathered planes ``[nb, 1, rows_per_plane, d]`` -> this rank's rows per page: ``(k, v)``, each ``[nb, rpp, d]``.

    K-only: one row set (the K plane's rows of a page, then its V plane's), returned as ``(x, x)``.
    """
    if konly:
        x = torch.cat([k_blocks[:, 0], v_blocks[:, 0]], dim=1)
        return x, x
    return k_blocks[:, 0], v_blocks[:, 0]


def rope_cos_sin(
    positions,
    rope_theta: float,
    head_dim: int,
    rope_angles: int,
    linear_factor: float,
    dtype,
):
    """cos / sin ``[P, rope_angles]`` of the rotated half-pairs only, the same values ``Gemma4RotaryEmbedding`` gives
    for those dims (proportional RoPE: frequency exponent over head_dim; positions float32)."""
    inv = 1.0 / (
        rope_theta
        ** (
            torch.arange(
                0, 2 * rope_angles, 2, dtype=torch.float, device=positions.device
            )
            / head_dim
        )
    )
    if linear_factor != 1.0:
        inv = inv / linear_factor
    freqs = positions.reshape(-1, 1).float() * inv.view(1, -1)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def derive_k(x, weight, cos, sin, rope_angles: int):
    """K from the cached normalized projection: ``rope(weight * x)``, rotating only the RoPE dims.

    x: ``[..., P, d]`` (bf16); weight: ``[d]``; cos / sin: ``[P, rope_angles]``. Rotated dims are
    ``[0, a)`` and ``[d/2, d/2 + a)`` (rotate_half pairs); the others pass through (the full-width rotation has cos 1,
    sin 0 there, so this is the same value). Same bf16 op order as ``_apply_rotary_emb``.
    """
    k = x * weight
    if rope_angles == 0:
        return k
    half = k.shape[-1] // 2
    a = k[..., :rope_angles]
    b = k[..., half : half + rope_angles]
    ra = a * cos + (-b) * sin
    rb = b * cos + a * sin
    return torch.cat(
        [ra, k[..., rope_angles:half], rb, k[..., half + rope_angles :]], dim=-1
    )


def partial_attention(q, k, v, keep, scaling: float):
    """Attention of all query heads of one KV head over this rank's rows, with the LSE.

    q: ``[H, B*S, d]`` (token order b-major); k, v: ``[B, L, d]``; keep: ``[B, S, L]`` bool.
    Returns ``(out [H, B*S, d] float32, lse [H, B*S] float32)``; a row with no visible key gets out 0, lse ``_NEG``.
    """
    H, T, d = q.shape
    B, L, _ = k.shape
    S = T // B
    qb = q.reshape(H, B, S, d).permute(1, 0, 2, 3).reshape(B, H * S, d).float()
    scores = torch.matmul(qb, k.float().transpose(-2, -1)) * scaling  # [B, H*S, L]
    keep_h = keep.unsqueeze(1).expand(B, H, S, L).reshape(B, H * S, L)
    scores = torch.where(keep_h, scores, torch.full_like(scores, _NEG))
    m = scores.amax(dim=-1, keepdim=True)
    p = torch.where(keep_h, torch.exp(scores - m), torch.zeros_like(scores))
    denom = p.sum(dim=-1, keepdim=True)
    has = denom > 0
    safe = torch.where(has, denom, torch.ones_like(denom))
    out = torch.matmul(p, v.float()) / safe  # [B, H*S, d]
    lse = torch.where(has, m + torch.log(safe), torch.full_like(m, _NEG))
    out = out.view(B, H, S, d).permute(1, 0, 2, 3).reshape(H, T, d)
    lse = lse.view(B, H, S).permute(1, 0, 2).reshape(H, T)
    return out, lse


def partial_attention_konly(
    q, x, weight, cos, sin, rope_angles: int, keep, scaling: float
):
    """``partial_attention`` with K derived from the cached rows ``x`` without materializing it.

    ``q . rope(w * x) = (q * w_nope) . x + q_rope . rope(w * x)_rope``: the weight folds into Q on the dims RoPE leaves
    alone, and only the ``2 * rope_angles`` rotated dims of K are built. V = x. Same math as
    ``partial_attention(q, derive_k(x, ...), x, ...)`` up to float rounding (the bf16 rounding of ``w * x`` on the
    NoPE dims is skipped). x: ``[B, L, d]``; cos / sin: ``[L, rope_angles]``.
    """
    H, T, d = q.shape
    B, L, _ = x.shape
    S = T // B
    half = d // 2
    a = rope_angles
    qb = q.reshape(H, B, S, d).permute(1, 0, 2, 3).reshape(B, H * S, d).float()
    xf = x.float()
    w = weight.float()
    nope = torch.ones(d, dtype=torch.float32, device=q.device)
    nope[:a] = 0
    nope[half : half + a] = 0
    scores = torch.matmul(qb * (w * nope), xf.transpose(-2, -1))
    if a:
        xa = x[..., :a] * weight[:a]
        xb = x[..., half : half + a] * weight[half : half + a]
        kr = torch.cat(
            [xa * cos + (-xb) * sin, xb * cos + xa * sin], dim=-1
        )  # [B, L, 2a]
        qr = torch.cat([qb[..., :a], qb[..., half : half + a]], dim=-1)
        scores = scores + torch.matmul(qr, kr.float().transpose(-2, -1))
    scores = scores * scaling
    keep_h = keep.unsqueeze(1).expand(B, H, S, L).reshape(B, H * S, L)
    scores = torch.where(keep_h, scores, torch.full_like(scores, _NEG))
    m = scores.amax(dim=-1, keepdim=True)
    p = torch.where(keep_h, torch.exp(scores - m), torch.zeros_like(scores))
    denom = p.sum(dim=-1, keepdim=True)
    has = denom > 0
    safe = torch.where(has, denom, torch.ones_like(denom))
    out = torch.matmul(p, xf) / safe
    lse = torch.where(has, m + torch.log(safe), torch.full_like(m, _NEG))
    out = out.view(B, H, S, d).permute(1, 0, 2, 3).reshape(H, T, d)
    lse = lse.view(B, H, S).permute(1, 0, 2).reshape(H, T)
    return out, lse


def merge_scale(lse_mine, lse_all):
    """Weight of this rank's partial output in the exact merge: ``exp(lse_mine - M) / sum_d exp(lse_d - M)``.

    lse_mine: ``[H, T]``; lse_all: ``[D, H, T]`` (every rank of the group, this one included). float32.
    """
    m = lse_all.amax(dim=0)
    total = torch.exp(lse_all - m.unsqueeze(0)).sum(dim=0)
    return torch.exp(lse_mine - m) / total


def interleave_prior(gathered, dcp: int, n_cols: int, rpp: int):
    """All-gathered local rows ``[D * n_cols * rpp, d]`` (rank-major) -> sequence order ``[n_cols * D * rpp, d]``."""
    d = gathered.shape[-1]
    return (
        gathered.view(dcp, n_cols, rpp, d)
        .permute(1, 0, 2, 3)
        .reshape(n_cols * dcp * rpp, d)
    )


def prefill_attention_prior_torch(
    q, k, v, k_prior, v_prior, used, groups: int, scaling: float
):
    """Causal attention of one chunk over ``[prior (first ``used`` rows valid); chunk]`` (PyTorch, float32).

    q: ``[Nh, T, d]``; k, v: ``[Nkv, T, d]``; k_prior, v_prior: ``[Nkv, P, d]``; used: ``[1]`` int. Returns
    ``[Nh, T, d]`` in q's dtype. The fallback of the segmented global-layer prefill when attention_cte is not used.
    """
    nkv, T, d = k.shape
    P = k_prior.shape[1]
    kk = torch.cat([k_prior, k], dim=1).float()
    vv = torch.cat([v_prior, v], dim=1).float()
    qg = q.reshape(nkv, groups * T, d).float()
    scores = torch.matmul(qg, kk.transpose(-2, -1)) * scaling  # [Nkv, G*T, P+T]
    prior_ok = (
        torch.arange(P, device=q.device) < used.reshape(()).to(torch.int64)
    ).view(1, P)
    causal = torch.arange(T, device=q.device).view(1, T) <= torch.arange(
        T, device=q.device
    ).view(T, 1)
    keep = torch.cat([prior_ok.expand(T, P), causal], dim=1)  # [T, P+T]
    keep = keep.unsqueeze(0).expand(groups, T, P + T).reshape(1, groups * T, P + T)
    scores = scores.masked_fill(~keep, float("-inf"))
    out = torch.matmul(torch.softmax(scores, dim=-1), vv)
    return out.view(nkv * groups, T, d).to(q.dtype)
