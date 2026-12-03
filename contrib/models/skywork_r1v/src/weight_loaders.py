# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for Skywork-R1V.

Text decoder:
    The Qwen2 Q, K and V projections have a bias. The fused QKV bias loader
    uses the same head sharding as ``fused_qkv_weight_loader``.

Vision encoder:
    The encoder has 25 heads. 25 does not divide by the tensor-parallel degree
    (8), so the loaders pad the heads to 32 (4 heads on each rank). A padded
    head has zero Q, K and V weights, a zero QK-norm gamma, and zero rows in
    the output projection. A padded head thus adds zero to the output and zero
    to the cross-rank QK-norm sum of squares.

    The checkpoint keeps the fused QKV weight as ``[Q_all | K_all | V_all]``
    on dim 0, with shape ``[3 * 3200, 3200]``.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def text_qkv_bias_loader(
    q_size: int,
    kv_size: int,
    num_kv_replicas: int,
) -> SafetensorsWeightLoader:
    """Return a loader that fuses and shards the Q, K and V biases.

    The mapping supplies three checkpoint keys: q_proj.bias, k_proj.bias and
    v_proj.bias. Rank ``r`` gets ``q[r*q_size:(r+1)*q_size]`` and the KV slice
    of KV rank ``r // num_kv_replicas``.

    Args:
        q_size: Q bias elements on one rank (Q heads per rank * head_dim).
        kv_size: K bias elements on one rank (KV heads per rank * head_dim).
        num_kv_replicas: Number of ranks that share one KV shard.

    Returns:
        SafetensorsWeightLoader that gives a ``[q_size + 2 * kv_size]`` tensor.
    """

    def transform(slices, rank):
        kv_rank = rank // num_kv_replicas
        q = slices[0][rank * q_size : (rank + 1) * q_size]
        k = slices[1][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        v = slices[2][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        return torch.cat([q, k, v], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def _rank_heads(rank: int, heads_per_rank: int, num_heads: int) -> list[int | None]:
    """Return the real head index for each local head slot, or None for a pad."""
    heads = []
    for slot in range(heads_per_rank):
        h = rank * heads_per_rank + slot
        heads.append(h if h < num_heads else None)
    return heads


def vis_padded_qkv_weight_loader(
    heads_per_rank: int,
    head_dim: int,
    num_heads: int,
    hidden_size: int,
) -> SafetensorsWeightLoader:
    """Return a loader for the fused vision QKV weight with head padding.

    The result is ``[hidden_size, 3 * heads_per_rank * head_dim]``. This is the
    ``[in, out]`` layout that ``NF.qkv_proj`` uses.

    Args:
        heads_per_rank: Padded heads on one rank.
        head_dim: Dimension of one head.
        num_heads: Real heads in the checkpoint.
        hidden_size: Vision hidden size (num_heads * head_dim).

    Returns:
        SafetensorsWeightLoader for the padded and sharded QKV weight.
    """

    def transform(slices, rank):
        w = slices[0][:]  # [3 * H, H]
        parts = []
        for block in range(3):
            base = block * hidden_size
            for h in _rank_heads(rank, heads_per_rank, num_heads):
                if h is None:
                    parts.append(torch.zeros(head_dim, w.shape[1], dtype=w.dtype))
                else:
                    parts.append(w[base + h * head_dim : base + (h + 1) * head_dim])
        fused = torch.cat(parts, dim=0)  # [3 * hpr * d, H]
        return fused.T.contiguous()  # [H, 3 * hpr * d]

    return SafetensorsWeightLoader(transform=transform)


def vis_padded_proj_weight_loader(
    heads_per_rank: int,
    head_dim: int,
    num_heads: int,
) -> SafetensorsWeightLoader:
    """Return a loader for the vision output projection with head padding.

    The checkpoint weight is ``[out, in]``. The result is
    ``[heads_per_rank * head_dim, out]``. The rows of a padded head are zero.

    Args:
        heads_per_rank: Padded heads on one rank.
        head_dim: Dimension of one head.
        num_heads: Real heads in the checkpoint.

    Returns:
        SafetensorsWeightLoader for the row-parallel output projection.
    """

    def transform(slices, rank):
        w = slices[0][:]  # [out, in]
        rows = []
        for h in _rank_heads(rank, heads_per_rank, num_heads):
            if h is None:
                rows.append(torch.zeros(head_dim, w.shape[0], dtype=w.dtype))
            else:
                rows.append(w[:, h * head_dim : (h + 1) * head_dim].T)
        return torch.cat(rows, dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def vis_padded_head_vector_loader(
    heads_per_rank: int,
    head_dim: int,
    num_heads: int,
) -> SafetensorsWeightLoader:
    """Return a loader for a per-head vector (the QK-norm gamma) with padding.

    The checkpoint vector is ``[num_heads * head_dim]``. The result is
    ``[heads_per_rank * head_dim]``. The entries of a padded head are zero.

    Args:
        heads_per_rank: Padded heads on one rank.
        head_dim: Dimension of one head.
        num_heads: Real heads in the checkpoint.

    Returns:
        SafetensorsWeightLoader for the sharded per-head vector.
    """

    def transform(slices, rank):
        v = slices[0][:]
        parts = []
        for h in _rank_heads(rank, heads_per_rank, num_heads):
            if h is None:
                parts.append(torch.zeros(head_dim, dtype=v.dtype))
            else:
                parts.append(v[h * head_dim : (h + 1) * head_dim])
        return torch.cat(parts, dim=0)

    return SafetensorsWeightLoader(transform=transform)
