# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Step-3.5-Flash shared layers: parallel layout, norm, RoPE, and router."""

import math
from dataclasses import dataclass

import torch
from torch import nn

# A finite value below every router score. It removes a selected expert from
# the next argmax step. An infinite value is not safe in the compiled graph.
MASK_VALUE = -1e30


# =============================================================================
# Parallel layout
# >>> PARALLELISM: EP x TP-sub mesh over the world TP group <<<
# =============================================================================


@dataclass(frozen=True)
class ParallelLayout:
    """Rank layout for attention, dense MLP, and MoE.

    The world group has ``world`` ranks. EP splits it into ``ep_degree`` rows
    of ``tp_sub`` contiguous ranks. Attention, the dense MLP, and the shared
    expert shard over the ``tp_sub`` ranks of a row. Each row holds a copy of
    these weights. The routed experts shard over the EP rows, and the expert
    intermediate dimension shards over ``tp_sub``.

    All collectives use the world group. The copied layers scale their output
    weight by ``1 / ep_degree`` at load, so that a world reduction gives the
    correct sum.

    Example:
        >>> layout = ParallelLayout(world=64, ep_degree=16)
        >>> layout.tp_sub, layout.sub_rank(5), layout.ep_rank(5)
        (4, 1, 1)
    """

    world: int
    ep_degree: int

    @property
    def tp_sub(self) -> int:
        return self.world // self.ep_degree

    def sub_rank(self, rank: int) -> int:
        return rank % self.tp_sub

    def ep_rank(self, rank: int) -> int:
        return rank // self.tp_sub

    @property
    def replica_scale(self) -> float:
        return 1.0 / self.ep_degree


def runtime_layout() -> ParallelLayout:
    """Read the layout from the initialized vLLM and Neuron groups."""
    from vllm.config import get_current_vllm_config
    from vllm.distributed.parallel_state import get_tp_group

    from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_degree

    world = get_tp_group().world_size
    ep_on = get_current_vllm_config().parallel_config.enable_expert_parallel
    ep_degree = get_neuron_ep_degree() if ep_on else 1
    if world % ep_degree != 0:
        raise ValueError(
            f"World size {world} is not divisible by ep_degree {ep_degree}. "
            "Set neuron_config.ep_degree to a divisor of the world size."
        )
    if ep_degree & (ep_degree - 1):
        raise ValueError(
            f"ep_degree {ep_degree} is not a power of 2. The copied layers "
            "scale their output weight by 1 / ep_degree, which is exact in "
            "bf16 only for a power of 2."
        )
    return ParallelLayout(world=world, ep_degree=ep_degree)


# =============================================================================
# Zero-centered RMSNorm
# <-- MODEL-SPECIFIC: output = norm(x) * (1 + weight), computed in fp32
# =============================================================================


def zero_centered_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + weight.float())).to(x.dtype)


class Step3p5RMSNorm(nn.Module):
    """RMSNorm with a zero-centered weight.

    The checkpoint stores ``weight`` with a zero center. The scale is
    ``1 + weight``. The norm keeps the raw checkpoint value, so no load-time
    conversion occurs.
    """

    def __init__(self, dim: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return zero_centered_rms_norm(x, self.weight, self.eps)


# =============================================================================
# Partial RoPE in a permuted head layout
# <-- MODEL-SPECIFIC: the full-attention layers rotate 64 of the 128 head dims
# =============================================================================


def rope_head_permutation(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """Return the per-head dim permutation that the loader applies to Q and K.

    The permuted head is ``new = old[perm]``. The first half of the new head
    holds the first half of the rotary dims and the first half of the
    pass-through dims. The second half holds the other halves. The
    rotate-half rule over the full head then pairs rotary dim ``i`` with
    rotary dim ``i + rotary_dim // 2``, which is the HF partial RoPE rule, and
    a pass-through dim gets cos 1 and sin 0. Attention scores do not change,
    because Q and K get the same permutation. When ``rotary_dim == head_dim``
    the permutation is the identity.

    The decode kernel and the torch paths then apply the full-head RoPE that
    they support, with no partial-RoPE handling.

    Args:
        head_dim: The size of one attention head.
        rotary_dim: The number of head dims that RoPE rotates. It must be even
            and not larger than ``head_dim``.

    Returns:
        A ``[head_dim]`` int64 tensor on CPU. The result is on CPU also in a
        ``torch.device("meta")`` context.

    Example:
        >>> rope_head_permutation(8, 4).tolist()
        [0, 1, 4, 5, 2, 3, 6, 7]
    """
    if rotary_dim % 2 != 0 or rotary_dim > head_dim or head_dim % 2 != 0:
        raise ValueError(
            f"rotary_dim ({rotary_dim}) must be even and not larger than "
            f"head_dim ({head_dim}). head_dim must be even."
        )
    r = rotary_dim // 2
    half = head_dim // 2
    order = (
        list(range(0, r))
        + list(range(rotary_dim, rotary_dim + half - r))
        + list(range(r, rotary_dim))
        + list(range(rotary_dim + half - r, head_dim))
    )
    # The runner builds the model in a torch.device("meta") context. A meta
    # index selects no values from a CPU weight, and torch gives no error.
    # Thus give the CPU device explicitly.
    return torch.tensor(order, dtype=torch.int64, device="cpu")


def rope_inv_freq(
    head_dim: int, theta: float, partial: float, scaling: dict | None
) -> list[float]:
    """Return the inverse frequencies as Python floats (HF math).

    Example:
        >>> len(rope_inv_freq(128, 5e6, 0.5, None))
        32
    """
    dim = int(head_dim * partial)
    inv = [1.0 / (theta ** (i / dim)) for i in range(0, dim, 2)]
    if not scaling or scaling.get("rope_type", "default") != "llama3":
        return inv
    factor = scaling["factor"]
    low = scaling["low_freq_factor"]
    high = scaling["high_freq_factor"]
    old_len = scaling["original_max_position_embeddings"]
    low_wavelen = old_len / low
    high_wavelen = old_len / high
    out = []
    for f in inv:
        wavelen = 2 * math.pi / f
        scaled = f / factor if wavelen > low_wavelen else f
        if high_wavelen <= wavelen <= low_wavelen:
            smooth = (old_len / wavelen - low) / (high - low)
            scaled = (1 - smooth) * scaled / factor + smooth * scaled
        out.append(scaled)
    return out


class Step3p5RotaryEmbedding(nn.Module):
    """Compute full-head cos and sin in the permuted head layout.

    Each half of the table has ``rotary_dim / 2`` RoPE entries, then
    ``(head_dim - rotary_dim) / 2`` pass-through entries with cos 1 and sin 0.
    See :func:`rope_head_permutation`.

    The forward builds inv_freq on the device of ``positions`` with tensor
    arithmetic, so the graph has no lifted constant tensor. ``self.inv_freq``
    keeps the Python values for the CPU checks only.
    """

    def __init__(
        self, head_dim: int, theta: float, partial: float, scaling: dict | None
    ):
        super().__init__()
        self.inv_freq = rope_inv_freq(head_dim, theta, partial, scaling)
        self.head_dim = head_dim
        self.rotary_dim = 2 * len(self.inv_freq)
        self.dim = int(head_dim * partial)
        self.theta = theta
        self.scaling = (
            scaling
            if scaling and scaling.get("rope_type", "default") == "llama3"
            else None
        )

    def _inv_freq(self, device: torch.device) -> torch.Tensor:
        """Return inv_freq [rotary_dim / 2] in fp32 with the rope_inv_freq math."""
        exponent = (
            torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim
        )
        inv = 1.0 / (self.theta**exponent)
        if self.scaling is None:
            return inv
        factor = self.scaling["factor"]
        low = self.scaling["low_freq_factor"]
        high = self.scaling["high_freq_factor"]
        old_len = self.scaling["original_max_position_embeddings"]
        wavelen = 2 * math.pi / inv
        scaled = torch.where(wavelen > old_len / low, inv / factor, inv)
        smooth = (old_len / wavelen - low) / (high - low)
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = (wavelen >= old_len / high) & (wavelen <= old_len / low)
        return torch.where(medium, smoothed, scaled)

    def forward(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin [T, head_dim] in ``dtype``."""
        inv_freq = self._inv_freq(positions.device)
        freqs = positions.float()[:, None] * inv_freq[None, :]  # [T, R/2]
        cos_half = freqs.cos()
        sin_half = freqs.sin()
        num_pass = (self.head_dim - self.rotary_dim) // 2
        if num_pass > 0:
            ones = torch.ones(
                freqs.shape[0], num_pass, dtype=freqs.dtype, device=freqs.device
            )
            cos_half = torch.cat([cos_half, ones], dim=-1)
            sin_half = torch.cat([sin_half, torch.zeros_like(ones)], dim=-1)
        cos = torch.cat([cos_half, cos_half], dim=-1)  # [T, head_dim]
        sin = torch.cat([sin_half, sin_half], dim=-1)
        return cos.to(dtype), sin.to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotate-half RoPE over the full head.

    Args:
        x: [heads, T, D] in the permuted head layout.
        cos, sin: [T, D] from :class:`Step3p5RotaryEmbedding`.
    """
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos.unsqueeze(0) + rotated * sin.unsqueeze(0)


# =============================================================================
# SwiGLU clamp
# <-- MODEL-SPECIFIC: HF clamps silu(gate) after the activation
# =============================================================================


def silu_inverse(limit: float) -> float:
    """Return the x > 0 where silu(x) == limit.

    The MoE kernels clamp the gate before the activation. silu is monotonic
    for x > -1.28 and stays in (-0.28, 0) for x < 0. Thus, for limit > 0,
    silu(min(x, silu_inverse(limit))) == min(silu(x), limit).

    Example:
        >>> round(silu_inverse(7.0), 4)
        7.0064
    """
    if limit <= 0:
        raise ValueError(f"The SwiGLU limit {limit} must be positive.")
    x = max(limit, 1.0)
    for _ in range(50):
        sig = 1.0 / (1.0 + math.exp(-x))
        f = x * sig - limit
        df = sig + x * sig * (1.0 - sig)
        x -= f / df
    return x


def clamped_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Return silu(gate).clamp(max=limit) * up.clamp(-limit, limit).

    A limit of 0 means no clamp. This matches the HF Step-3.5 MLP.
    """
    act = torch.nn.functional.silu(gate.float())
    upf = up.float()
    if limit > 0:
        act = act.clamp(max=limit)
        upf = upf.clamp(min=-limit, max=limit)
    return (act * upf).to(gate.dtype)


# =============================================================================
# Router
# <-- MODEL-SPECIFIC: sigmoid scores, biased top-k selection, unbiased weights
# =============================================================================


def step3p5_router(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    scaling_factor: float,
    return_indices: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Return dense expert affinities [T, E] with zeros for the other experts.

    With ``return_indices``, also return the selected experts as int32
    [T, top_k].

    The router runs in fp32: the checkpoint sets ``need_fp32_gate``, and the
    modeling code that ships with the checkpoint computes the router logits in
    fp32. The bias changes the expert selection only. The weights come from
    the sigmoid scores without the bias, normalized over the top-k experts,
    and then multiplied by ``scaling_factor``.

    NF.router cannot express this order. Its router bias goes into the
    activation input, and it does not support a selection-only bias. The
    top-k is an iterative argmax instead of ``torch.topk``. Each step makes a
    one-hot row from an arange compare and masks the selected expert with a
    finite value, with typed tensors for all constants.
    """
    logits = hidden.float() @ weight.float().T
    scores = torch.sigmoid(logits)
    choice = scores + bias.float()[None, :]
    experts = torch.arange(scores.shape[-1], device=scores.device)[None, :]
    sentinel = torch.full((), MASK_VALUE, dtype=scores.dtype, device=scores.device)
    mask = torch.zeros_like(scores)
    indices = []
    for _ in range(top_k):
        idx = torch.argmax(choice, dim=-1, keepdim=True)
        indices.append(idx)
        hit = experts == idx
        mask = mask + hit.to(scores.dtype)
        choice = torch.where(hit, sentinel, choice)
    selected = scores * mask
    tiny = torch.full((), 1e-20, dtype=scores.dtype, device=scores.device)
    scale = torch.full((), scaling_factor, dtype=scores.dtype, device=scores.device)
    affinities = selected / (selected.sum(dim=-1, keepdim=True) + tiny) * scale
    if return_indices:
        return affinities, torch.cat(indices, dim=-1).to(torch.int32)
    return affinities
