# SPDX-License-Identifier: Apache-2.0
"""Shared building blocks of Kimi-K3: norms, SiTU, linear weights, TP helpers.

Every module keeps the checkpoint parameter names (``<module>.weight``), so the
checkpoint mapping is the parameter name with the ``language_model.`` prefix.
"""

import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
)


def tp_info() -> tuple[object, int, int]:
    """Return ``(tp_group, world_size, rank)`` of the current process."""
    group = get_tp_group()
    return group, group.world_size, group.rank_in_group


def all_reduce(x: torch.Tensor, group, world_size: int) -> torch.Tensor:
    """Sum ``x`` over the TP group (identity for one rank)."""
    if world_size == 1:
        return x
    return group.all_reduce(x)


def heads_per_rank(num_heads: int, world_size: int) -> int:
    """Attention heads per TP rank: ``ceil(num_heads / world_size)``.

    When ``num_heads`` does not divide by the TP degree (96 heads at TP 128), the
    heads are padded at the end to ``world_size * heads_per_rank``: rank ``r`` holds
    heads ``[r*h, (r+1)*h)`` and every head ``>= num_heads`` is a zero head (zero
    weights, see ``row_shard_loader``), whose input to ``o_proj`` is exactly 0.
    """
    return -(-num_heads // world_size)


def row_shard_loader(
    rank: int, size: int, dim: int = 0, total: int | None = None
) -> SafetensorsWeightLoader:
    """Load rows (``dim=0``) or columns (``dim=1``) ``[rank*size, (rank+1)*size)``.

    ``total`` is the checkpoint size of ``dim`` when the shards may run past it
    (padded heads): the part past ``total`` is zero-filled, so a shard that lies
    wholly past it is all zeros.
    """

    def transform(slices, _rank):
        assert len(slices) == 1
        s = slices[0]
        shape = list(s.get_shape())
        start, end = rank * size, (rank + 1) * size
        if total is None or end <= total:
            index = [slice(None)] * len(shape)
            index[dim] = slice(start, end)
            return s[tuple(index)]
        if shape[dim] < total:  # longer is allowed: A_log is stored [128] for 96 heads
            raise ValueError(f"checkpoint dim {dim} is {shape[dim]}, expected >= {total}")
        index = [slice(None)] * len(shape)
        index[dim] = slice(start, total) if start < total else slice(0, 1)
        part = s[tuple(index)]
        shape[dim] = size
        out = part.new_zeros(shape)
        if start < total:
            out.narrow(dim, 0, total - start).copy_(part)
        return out

    return SafetensorsWeightLoader(transform=transform)


class Weight(nn.Module):
    """A bare ``weight`` parameter (checkpoint ``<name>.weight``), optionally TP-sharded.

    ``shard_dim`` is the dim of the checkpoint tensor to shard (0 = rows /
    column-parallel, 1 = columns / row-parallel); ``None`` replicates. ``total``
    is the checkpoint size of ``shard_dim`` when the shards are zero-padded past it
    (padded attention heads, ``heads_per_rank``).
    """

    def __init__(
        self,
        shape: tuple,
        dtype: torch.dtype,
        shard_dim: int | None = None,
        rank: int = 0,
        bias_shape: tuple | None = None,
        total: int | None = None,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
        if shard_dim is not None:
            set_weight_loader(
                self.weight, row_shard_loader(rank, shape[shard_dim], shard_dim, total)
            )
        if bias_shape is not None:
            self.bias = nn.Parameter(
                torch.empty(bias_shape, dtype=dtype), requires_grad=False
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.weight.t())


class KimiRMSNorm(nn.Module):
    """HF ``KimiRMSNorm``: normalize in fp32, cast to the input dtype, scale."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.ones(hidden_size, dtype=dtype), requires_grad=False
        )
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * xf.to(dtype)


def situ_and_mul(
    gate: torch.Tensor, up: torch.Tensor, beta: float, linear_beta: float | None
) -> torch.Tensor:
    """HF ``SituAndMul``: ``beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)`` in fp32."""
    dtype = gate.dtype
    g = gate.float()
    u = up.float()
    act = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    if linear_beta is not None:
        u = linear_beta * torch.tanh(u / linear_beta)
    return (act * u).to(dtype)


class KimiMLP(nn.Module):
    """Dense SiTU MLP (layer 0, shared experts), TP-sharded on the intermediate dim.

    ``forward`` returns this rank's partial sum; the caller all-reduces.
    """

    def __init__(self, config, intermediate_size: int, rank: int, world_size: int):
        super().__init__()
        if intermediate_size % world_size:
            raise ValueError(
                f"MLP intermediate size {intermediate_size} must divide by TP {world_size}."
            )
        inter = intermediate_size // world_size
        h, dt = config.hidden_size, config.torch_dtype
        self.gate_proj = Weight((inter, h), dt, shard_dim=0, rank=rank)
        self.up_proj = Weight((inter, h), dt, shard_dim=0, rank=rank)
        self.down_proj = Weight((h, inter), dt, shard_dim=1, rank=rank)
        self.beta = config.activation_situ_beta
        self.linear_beta = config.activation_situ_linear_beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        act = situ_and_mul(self.gate_proj(x), self.up_proj(x), self.beta, self.linear_beta)
        return self.down_proj(act)


def apply_attn_res(
    prefix_sum: torch.Tensor, blocks: list, proj: Weight, norm: KimiRMSNorm
) -> torch.Tensor:
    """HF ``_apply_attn_res``: softmax-weighted mix of the block residuals and ``prefix_sum``.

    ``blocks`` is the list of ``[N, H]`` block residuals; ``prefix_sum`` ``[N, H]``.
    """
    v = torch.stack(list(blocks) + [prefix_sum], dim=1)  # [N, nb + 1, H]
    vf = v.float()
    k = vf * torch.rsqrt(vf.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
    score_weight = norm.weight.float() * proj.weight.squeeze(0).float()
    scores = (k * score_weight).sum(-1)
    probs = scores.softmax(-1).unsqueeze(1)
    return torch.matmul(probs, vf).squeeze(1).to(v.dtype)
