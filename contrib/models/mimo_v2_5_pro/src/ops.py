# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiMo-V2 tensor operations
=========================

<-- MODEL-SPECIFIC: Pure torch operations for the MiMo-V2 decoder.

These functions have no process-group dependency. The numerics follow the HF
eager reference in fp32. The weights stay in bf16 to fit the device memory.

- RMSNorm normalizes and multiplies in fp32. The caller casts the output.
- Attention computes the scores, the sink column, the softmax and the value
  product in fp32.

The model uses these functions as the torch fallback of the NKI paths. The
padded functions (``padded_rope_tables``, ``kernel_rope_tables`` and
``fused_experts_forward``) read the kernel layouts that ``weights.py`` writes.
"""

import torch
import torch.nn.functional as F

from vllm_neuron.model.kv_cache import paged_slot_indices

_NEG = torch.finfo(torch.float32).min


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply the MiMo-V2 RMSNorm in fp32. Return an fp32 tensor.

    Example:
        >>> y = rms_norm(torch.randn(4, 8), torch.ones(8), 1e-5)
    """
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return h * weight.float()


def apply_rope_full(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot: torch.Tensor
) -> torch.Tensor:
    """Apply a partial RoPE to the fp32 ``x`` [..., T, D] with full-width tables.

    The pass-through dims get ``x * 1 + 0``, so they do not change.

    Example:
        >>> y = apply_rope_full(torch.randn(2, 4, 192), cos, sin, rot)
    """
    return x * cos + (x @ rot) * sin


def padded_rope_tables(
    positions: torch.Tensor, theta: float, rope_dim: int, pad: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the fp32 rotate-half RoPE tables for the padded head layout.

    The padded layout (see ``weights.qk_pad_columns``) puts the RoPE pair
    (i, i + rope_dim / 2) at the columns (i, i + pad / 2). Column j and column
    j + pad / 2 use the frequency of pair j when j < rope_dim / 2, and the
    frequency 0 (cos 1, sin 0) for the other columns.
    Returns cos [T, pad], sin [T, pad] and the rotate-half matrix rot
    [pad, pad]. ``x @ rot`` gives ``cat(-x2, x1)``, and each output sums one
    nonzero product, so the matmul is exact.

    Example:
        >>> cos, sin, rot = padded_rope_tables(torch.arange(4), 1e4, 64, 256)
    """
    half, rope_half = pad // 2, rope_dim // 2
    dim = torch.arange(pad, dtype=torch.int64, device=positions.device)
    pair = torch.remainder(dim, half)
    inv_freq = 1.0 / (theta ** ((pair * 2).float() / rope_dim))
    inv_freq = torch.where(pair < rope_half, inv_freq, torch.zeros_like(inv_freq))
    freqs = positions.float()[:, None] * inv_freq[None, :]
    first = dim < half
    perm = torch.where(first, dim + half, dim - half)
    one = torch.ones(pad, dtype=torch.float32, device=positions.device)
    sign = torch.where(first, -one, one)
    pick = dim[:, None] == perm[None, :]
    rot = torch.where(pick, sign[None, :], torch.zeros_like(pick, dtype=one.dtype))
    return freqs.cos(), freqs.sin(), rot


def kernel_rope_tables(
    cos: torch.Tensor, sin: torch.Tensor, batch: int, steps: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert full-width tables [T, D] to the decode kernel layout [D/2, B, S].

    ``attention_decode`` with ``rope_contiguous_layout=True`` reads the first
    half of the columns.

    Example:
        >>> cos_k, sin_k = kernel_rope_tables(cos, sin, 4, 1, torch.bfloat16)
    """
    half = cos.shape[-1] // 2

    def convert(table: torch.Tensor) -> torch.Tensor:
        table = table[:, :half].reshape(batch, steps, half)
        return table.permute(2, 0, 1).contiguous().to(dtype)

    return convert(cos), convert(sin)


def write_paged_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
) -> None:
    """Write K/V [Hkv, T, D] into the paged caches [N, Hkv, block, D].

    ``paged_slot_indices`` sends a padding slot (-1) to the null block 0.

    Example:
        >>> write_paged_kv(kc, vc, k, v, torch.arange(4), 32)
    """
    num_heads, tokens, dim = k.shape
    blocks, offsets = paged_slot_indices(slot_mapping, block_size, k_cache.shape[0])
    blocks = blocks.to(torch.long).repeat(num_heads)
    offsets = offsets.to(torch.long).repeat(num_heads)
    heads = torch.arange(num_heads, dtype=torch.long, device=k.device)
    heads = heads.repeat_interleave(tokens)
    k_flat = k.reshape(-1, dim).to(k_cache.dtype)
    v_flat = v.reshape(-1, dim).to(v_cache.dtype)
    k_cache.index_put_((blocks, heads, offsets), k_flat)
    v_cache.index_put_((blocks, heads, offsets), v_flat)


def gather_paged_kv(cache: torch.Tensor, block_table: torch.Tensor) -> torch.Tensor:
    """Gather the cache blocks of each sequence as [B, Hkv, S, D].

    Example:
        >>> kv = gather_paged_kv(cache, torch.zeros(1, 4, dtype=torch.int32))
    """
    bt = torch.where(block_table < 0, torch.zeros_like(block_table), block_table)
    blocks = cache[bt.to(torch.long)]  # [B, nb, Hkv, bs, D]
    b, nb, hkv, bs, d = blocks.shape
    return blocks.permute(0, 2, 1, 3, 4).reshape(b, hkv, nb * bs, d)


def sink_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    allowed: torch.Tensor,
    scale: float,
    sink: torch.Tensor | None,
) -> torch.Tensor:
    """Compute eager attention in fp32 with an optional learned sink column.

    Shapes: q [B, Hq, Tq, D], k/v [B, Hkv, S, Dv], allowed [B, Tq, S].
    Returns an fp32 tensor [B, Hq, Tq, Dv].

    Example:
        >>> out = sink_attention(q, k, v, allowed, 192**-0.5, None)
    """
    q, k, v = q.float(), k.float(), v.float()
    groups = q.shape[1] // k.shape[1]
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    neg = torch.full((), _NEG, dtype=scores.dtype, device=scores.device)
    scores = torch.where(allowed[:, None, :, :], scores, neg)
    if sink is not None:
        b, h, t, _ = scores.shape
        col = sink.float().view(1, h, 1, 1).expand(b, h, t, 1)
        scores = torch.cat([scores, col], dim=-1)
    scores = scores - scores.max(dim=-1, keepdim=True).values
    probs = F.softmax(scores, dim=-1, dtype=torch.float32)
    if sink is not None:
        probs = probs[..., :-1]
    return torch.matmul(probs, v)


def paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    q_pos: torch.Tensor,
    kv_offset: torch.Tensor,
    scale: float,
    sink: torch.Tensor | None,
    window: int | None,
    v_dim: int,
) -> torch.Tensor:
    """Attend q [B, Hq, Tq, D] over the paged cache of each sequence.

    ``q_pos`` [B, Tq] holds the absolute query positions. ``kv_offset`` [B]
    holds the absolute position of the first key in the block table.
    Returns [B, Hq, Tq, v_dim].

    Example:
        >>> out = paged_attention(q, kc, vc, bt, pos, off, 0.07, None, None, 128)
    """
    k = gather_paged_kv(k_cache, block_table)
    v = gather_paged_kv(v_cache, block_table)[..., :v_dim]
    seq = k.shape[2]
    q_pos = q_pos.to(torch.int32)
    k_pos = kv_offset.to(torch.int32).view(-1, 1) + torch.arange(
        seq, dtype=torch.int32, device=q.device
    ).view(1, -1)  # [B, S]
    allowed = k_pos[:, None, :] <= q_pos[:, :, None]
    q_max = q_pos.max(dim=1, keepdim=True).values
    live = k_pos <= q_max
    if window is not None:
        allowed = allowed & ((q_pos[:, :, None] - k_pos[:, None, :]) < window)
        q_min = q_pos.min(dim=1, keepdim=True).values
        live = live & ((q_min - k_pos) < window)
    # Stale cache entries can hold any value. Zero them so that a masked key
    # cannot give NaN through the probability and value product.
    live = live[:, None, :, None]
    k = torch.where(live, k, torch.zeros_like(k))
    v = torch.where(live, v, torch.zeros_like(v))
    return sink_attention(q, k, v, allowed, scale, sink)


def fused_experts_forward(
    x: torch.Tensor,
    local_weights: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    """Run the local experts densely in fp32 with the fused kernel layout.

    This is the torch fallback of ``moe_tkg``. Shapes: x [T, H],
    local_weights [T, E_local], gate_up [E_local, H, 2, I] and
    down [E_local, I, H]. Returns an fp32 tensor [T, H].

    Example:
        >>> y = fused_experts_forward(x, w, gate_up, down)
    """
    x = x.float()
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    for e in range(gate_up.shape[0]):
        g = gate_up[e, :, 0, :].float()
        u = gate_up[e, :, 1, :].float()
        h = F.silu(x @ g) * (x @ u)
        out = out + (h @ down[e].float()) * local_weights[:, e : e + 1].float()
    return out
