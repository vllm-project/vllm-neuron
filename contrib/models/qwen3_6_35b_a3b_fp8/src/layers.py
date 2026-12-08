# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Torch building blocks for the Qwen3.6 MoE text model.

The functions here have no parallelism. The modules call them on the
per-rank head shards. They are also the CPU path of each module.
"""

import torch
import torch.nn.functional as F
from torch import nn


class OffsetRMSNorm(nn.Module):
    """RMSNorm with the ``(1 + weight)`` scale. Compute in fp32."""

    def __init__(self, dim: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)
        out = out * (1.0 + self.weight.float())
        return out.to(x.dtype)


def gated_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Apply the GatedDeltaNet output norm. The weight has no offset."""
    dtype = x.dtype
    out = x.float()
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
    out = weight * out.to(dtype)
    out = out * F.silu(gate.float())
    return out.to(dtype)


def rope_head_ranges(rotary_dim: int, head_dim: int) -> list[tuple[int, int]]:
    """Return the checkpoint dim ranges of one q or k head in kernel order.

    The checkpoint rotates the dim pairs (i, i + rotary_dim / 2) of the first
    ``rotary_dim`` dims. The fused RoPE of the qkv kernel and of the decode
    attention kernel rotates the pairs (i, i + head_dim / 2). The kernel
    order puts the two halves of the rotated dims at the start of each
    kernel half. The pass dims fill the rest of each half, in their order.

    The loader reads the q and k rows of each head in this order. The order
    is the same for q and k, so q @ k does not change. V keeps its order.

    Example:
        >>> rope_head_ranges(64, 256)
        [(0, 32), (64, 160), (32, 64), (160, 256)]
    """
    r, half = rotary_dim // 2, head_dim // 2
    ranges = [
        (0, r),
        (rotary_dim, rotary_dim + half - r),
        (r, rotary_dim),
        (rotary_dim + half - r, head_dim),
    ]
    return [(a, b) for a, b in ranges if b > a]


def rope_cos_sin(
    positions: torch.Tensor,
    rotary_dim: int,
    theta: float,
    dtype: torch.dtype,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos and sin [T, head_dim] in the kernel order of the head dims.

    See :func:`rope_head_ranges` for the kernel order. Kernel dim p uses the
    frequency of checkpoint dim p % (head_dim / 2). A pass dim gets cos 1 and
    sin 0, so that the half-split RoPE of the kernels does not change it.
    The result is a rotate_half RoPE on the first ``rotary_dim`` checkpoint
    dims, which is the partial RoPE of the checkpoint.

    For text input, the interleaved MRoPE of the checkpoint uses the same
    position on each axis. This is equal to the 1D RoPE here.

    Example:
        >>> cos, sin = rope_cos_sin(positions, 64, 1e7, torch.bfloat16, 256)
    """
    r, half = rotary_dim // 2, head_dim // 2
    dims = torch.arange(head_dim, dtype=torch.int64, device=positions.device)
    freq_index = dims % half
    exponent = (2 * freq_index).float().div(rotary_dim)
    inv_freq = 1.0 / (theta**exponent)
    freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    is_rot = (freq_index < r).unsqueeze(0)
    cos = torch.where(is_rot, freqs.cos(), torch.ones_like(freqs))
    sin = torch.where(is_rot, freqs.sin(), torch.zeros_like(freqs))
    return cos.to(dtype), sin.to(dtype)


def stable_softplus(x: torch.Tensor) -> torch.Tensor:
    """Return softplus(x) as max(x, 0) + log1p(exp(-|x|)).

    The exp argument is never positive, so the result has no overflow. A
    direct log(1 + exp(x)) gives inf for a large x.

    Example: ``stable_softplus(torch.tensor([0.0]))`` gives ``[0.6931]``.
    """
    return torch.clamp(x, min=0.0) + torch.log1p(torch.exp(-x.abs()))


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _unit_lower_inverse(lower: torch.Tensor) -> torch.Tensor:
    """Return inverse(I + L) for a strictly lower triangular L [..., C, C].

    The function doubles the inverted diagonal blocks at each step. For the
    block pair [[A, 0], [X, B]], the inverse is [[Ai, 0], [-Bi X Ai, Bi]].
    D is block diagonal, so D - D (L * mask) D gives all pairs at one time.
    The size C must be a power of 2. This uses matmuls only.

    Do not use the product of (I + (-L)^(2^k)). The powers of L get large
    when the keys are correlated, and fp32 then loses all precision.
    """
    size = lower.shape[-1]
    if size & (size - 1):
        raise ValueError(
            f"Chunk size {size} is not a power of 2. Use a chunk size such as 64."
        )
    idx = torch.arange(size, device=lower.device)
    row, col = idx.view(-1, 1), idx.view(1, -1)
    inv = torch.eye(size, dtype=lower.dtype, device=lower.device).expand_as(lower)
    block = 1
    while block < size:
        same_pair = (row // (2 * block)) == (col // (2 * block))
        off_diag = same_pair & ((row // block) % 2 == 1) & ((col // block) % 2 == 0)
        cross = torch.where(off_diag, lower, torch.zeros_like(lower))
        inv = inv - inv @ cross @ inv
        block *= 2
    return inv


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the chunked gated delta rule for one sequence.

    Args:
        q: [H, T, Dk] fp32, already l2-normalized and scaled.
        k: [H, T, Dk] fp32, already l2-normalized.
        v: [H, T, Dv] fp32.
        g: [H, T] fp32 log decay. Use 0 for a padded token.
        beta: [H, T] fp32. Use 0 for a padded token.
        initial_state: [H, Dk, Dv] fp32.
        chunk_size: The chunk length. T must be a multiple of it.

    Returns:
        The output [H, T, Dv] and the final state [H, Dk, Dv].
    """
    heads, length, dk = k.shape
    dv = v.shape[-1]
    n = length // chunk_size
    v_beta = (v * beta.unsqueeze(-1)).view(heads, n, chunk_size, dv)
    k_beta = (k * beta.unsqueeze(-1)).view(heads, n, chunk_size, dk)
    q = q.view(heads, n, chunk_size, dk)
    k = k.view(heads, n, chunk_size, dk)
    cum = g.view(heads, n, chunk_size).cumsum(dim=-1)

    lower_incl = torch.ones(
        chunk_size, chunk_size, dtype=torch.bool, device=q.device
    ).tril()
    diff = cum.unsqueeze(-1) - cum.unsqueeze(-2)
    # Use no infinity. The upper triangle of diff is positive, and its exp can
    # overflow. Set it to 0 before exp, and set the result to 0 after exp. An
    # inf or a -inf here gives NaN on Neuron, and the NaN goes to all tokens.
    zeros = torch.zeros_like(diff)
    pair = torch.where(lower_incl, torch.where(lower_incl, diff, zeros).exp(), zeros)

    strict = torch.ones_like(lower_incl).tril(-1)
    ut = (k_beta @ k.transpose(-1, -2)) * pair
    ut = torch.where(strict, ut, torch.zeros_like(ut))
    inv = _unit_lower_inverse(ut)
    new_values = inv @ v_beta
    k_cumdecay = inv @ (k_beta * cum.exp().unsqueeze(-1))
    intra = (q @ k.transpose(-1, -2)) * pair

    q_dec = q * cum.exp().unsqueeze(-1)
    k_dec = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]

    state = initial_state
    outs = []
    for i in range(n):
        v_new = new_values[:, i] - k_cumdecay[:, i] @ state
        outs.append(q_dec[:, i] @ state + intra[:, i] @ v_new)
        state = state * chunk_decay[:, i] + k_dec[:, i].transpose(-1, -2) @ v_new
    return torch.cat(outs, dim=1), state


def recurrent_gated_delta_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one decode step for a batch.

    Args:
        q, k: [B, H, Dk] fp32. q is scaled.
        v: [B, H, Dv] fp32.
        g, beta: [B, H] fp32.
        state: [B, H, Dk, Dv] fp32.

    Returns:
        The output [B, H, Dv] and the new state.
    """
    state = state * g.exp()[..., None, None]
    kv_mem = (state * k.unsqueeze(-1)).sum(dim=-2)
    delta = (v - kv_mem) * beta.unsqueeze(-1)
    state = state + k.unsqueeze(-1) * delta.unsqueeze(-2)
    out = (state * q.unsqueeze(-1)).sum(dim=-2)
    return out, state


def causal_depthwise_conv(
    x: torch.Tensor, history: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Apply a causal depthwise conv1d and SiLU.

    Args:
        x: [C, T] input channels.
        history: [C, K-1] earlier inputs. Use zeros for a new sequence.
        weight: [C, K] conv weight.

    Returns:
        The output [C, T].
    """
    kernel = weight.shape[-1]
    length = x.shape[-1]
    full = torch.cat((history.to(x.dtype), x), dim=-1).float()
    w = weight.float()
    out = full[:, 0:length] * w[:, 0:1]
    for j in range(1, kernel):
        out = out + full[:, j : j + length] * w[:, j : j + 1]
    # Round to the input dtype before SiLU, as the bf16 conv1d does.
    return F.silu(out.to(x.dtype))
