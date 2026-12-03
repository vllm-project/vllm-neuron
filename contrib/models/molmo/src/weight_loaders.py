# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for the checkpoint layout of the Molmo text decoder.

Molmo stores two decoder weights in a layout that the generic loaders do not
cover:

- ``att_proj`` fuses Q, K and V as ``[Q_all | K_all | V_all]`` rows of one
  tensor, with one bias. Each rank needs its own Q heads and its own KV head.
- ``ff_proj`` holds the up branch of the SwiGLU MLP in the first half of its
  rows and the gate branch in the second half. HF Molmo computes
  ``x, gate = ff_proj(h).chunk(2, dim=-1)`` and then ``ff_out(silu(gate) * x)``.

Each loader returns the shard of one rank in the layout of the parameter.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

__all__ = [
    "kv_head_for_rank",
    "text_ff_out_loader",
    "text_ff_proj_loader",
    "text_qkv_bias_loader",
    "text_qkv_weight_loader",
]


def kv_head_for_rank(rank: int, num_kv_heads_per_rank: int, num_kv_replicas: int):
    """Return the first KV head that a rank owns.

    Example:
        >>> kv_head_for_rank(3, 1, 1)  # TP 4, 4 KV heads
        3
        >>> kv_head_for_rank(3, 1, 2)  # TP 8, 4 KV heads: 2 ranks per head
        1
    """
    return (rank // num_kv_replicas) * num_kv_heads_per_rank


def _qkv_rows(
    rank: int,
    hidden_size: int,
    num_q_heads_per_rank: int,
    num_kv_heads_per_rank: int,
    num_kv_heads: int,
    num_kv_replicas: int,
    head_dim: int,
) -> list[tuple[int, int]]:
    """Return the ``(start, stop)`` rows of ``att_proj`` that one rank holds."""
    q_width = num_q_heads_per_rank * head_dim
    kv_width = num_kv_heads_per_rank * head_dim
    k_offset = hidden_size
    v_offset = hidden_size + num_kv_heads * head_dim
    kv_start = kv_head_for_rank(rank, num_kv_heads_per_rank, num_kv_replicas) * head_dim
    return [
        (rank * q_width, (rank + 1) * q_width),
        (k_offset + kv_start, k_offset + kv_start + kv_width),
        (v_offset + kv_start, v_offset + kv_start + kv_width),
    ]


def text_qkv_weight_loader(
    hidden_size: int,
    num_q_heads_per_rank: int,
    num_kv_heads_per_rank: int,
    num_kv_heads: int,
    num_kv_replicas: int,
    head_dim: int,
) -> SafetensorsWeightLoader:
    """Shard the fused ``att_proj.weight`` into the QKV parameter of a rank.

    The checkpoint tensor is ``[hidden + 2 * num_kv_heads * head_dim, hidden]``.
    The result is ``[hidden, (q_heads + 2 * kv_heads) * head_dim]`` per rank.

    Args:
        hidden_size: Text hidden size (also the total Q width).
        num_q_heads_per_rank: Q heads on each rank.
        num_kv_heads_per_rank: KV heads on each rank.
        num_kv_heads: KV heads in the checkpoint.
        num_kv_replicas: Number of ranks that hold the same KV head.
        head_dim: Head dimension.
    """

    def transform(slices, rank):
        weight = slices[0]
        rows = _qkv_rows(
            rank,
            hidden_size,
            num_q_heads_per_rank,
            num_kv_heads_per_rank,
            num_kv_heads,
            num_kv_replicas,
            head_dim,
        )
        return torch.cat([weight[a:b] for a, b in rows], dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def text_qkv_bias_loader(
    hidden_size: int,
    num_q_heads_per_rank: int,
    num_kv_heads_per_rank: int,
    num_kv_heads: int,
    num_kv_replicas: int,
    head_dim: int,
) -> SafetensorsWeightLoader:
    """Shard the fused ``att_proj.bias`` into the QKV bias of a rank.

    The arguments are those of ``text_qkv_weight_loader``.
    """

    def transform(slices, rank):
        bias = slices[0][:]
        rows = _qkv_rows(
            rank,
            hidden_size,
            num_q_heads_per_rank,
            num_kv_heads_per_rank,
            num_kv_heads,
            num_kv_replicas,
            head_dim,
        )
        return torch.cat([bias[a:b] for a, b in rows], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def text_ff_proj_loader(
    branch: str,
    branch_size: int,
    shard_size: int,
    chunk_start: int = 0,
    chunk_size: int | None = None,
) -> SafetensorsWeightLoader:
    """Take one SwiGLU branch of ``ff_proj.weight`` and shard it for a rank.

    Rows ``[0, branch_size)`` of the checkpoint tensor are the up branch and
    rows ``[branch_size, 2 * branch_size)`` are the gate branch. The result is
    ``[hidden, chunk_size]``: the columns ``[chunk_start, chunk_start +
    chunk_size)`` of the rank shard.

    Args:
        branch: ``"up"`` or ``"gate"``.
        branch_size: Rows in one branch (intermediate_size // 2).
        shard_size: Rows of one branch on each rank.
        chunk_start: First column of the chunk in the rank shard.
        chunk_size: Columns in the chunk. None selects the full shard.
    """
    if branch not in ("up", "gate"):
        raise ValueError(f"branch {branch!r} is not valid. Use 'up' or 'gate'.")
    offset = 0 if branch == "up" else branch_size
    size = shard_size if chunk_size is None else chunk_size
    if chunk_start + size > shard_size:
        raise ValueError(
            f"The chunk [{chunk_start}, {chunk_start + size}) is outside the "
            f"rank shard of {shard_size} rows."
        )

    def transform(slices, rank):
        start = offset + rank * shard_size + chunk_start
        return slices[0][start : start + size].T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def text_ff_out_loader(
    shard_size: int, chunk_start: int = 0, chunk_size: int | None = None
) -> SafetensorsWeightLoader:
    """Shard ``ff_out.weight`` of a decoder block on its input dimension.

    The checkpoint tensor is ``[hidden, branch_size]``. The result is
    ``[chunk_size, hidden]``: the rows ``[chunk_start, chunk_start +
    chunk_size)`` of the rank shard.

    Args:
        shard_size: Input columns on each rank.
        chunk_start: First row of the chunk in the rank shard.
        chunk_size: Rows in the chunk. None selects the full shard.
    """
    size = shard_size if chunk_size is None else chunk_size
    if chunk_start + size > shard_size:
        raise ValueError(
            f"The chunk [{chunk_start}, {chunk_start + size}) is outside the "
            f"rank shard of {shard_size} columns."
        )

    def transform(slices, rank):
        start = rank * shard_size + chunk_start
        return slices[0][:, start : start + size].T.contiguous()

    return SafetensorsWeightLoader(transform=transform)
