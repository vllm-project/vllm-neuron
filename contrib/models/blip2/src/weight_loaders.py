# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for BLIP-2.

The vision tower stores one fused ``qkv`` Linear. Its rows are
``[Q_all | K_all | V_all]``, so a contiguous row slice gives rank 0 all of Q
and no K or V. These loaders take the head slice of each part for the rank.

The OPT decoder stores separate q/k/v biases. The bias loader fuses the head
slices of the rank in the same order as ``fused_qkv_weight_loader``.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def _qkv_row_ranges(
    total_size: int, heads_per_rank: int, head_dim: int, rank: int
) -> list[tuple[int, int]]:
    """Return the (start, end) rows of Q, K and V for one rank."""
    shard = heads_per_rank * head_dim
    return [
        (part * total_size + rank * shard, part * total_size + (rank + 1) * shard)
        for part in range(3)
    ]


def vision_qkv_weight_loader(
    hidden_size: int, heads_per_rank: int, head_dim: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Shard the fused vision ``qkv.weight`` by heads.

    The checkpoint tensor is ``[3 * hidden_size, hidden_size]`` (nn.Linear
    layout). The result is ``[hidden_size, 3 * heads_per_rank * head_dim]``,
    in the ``[Q_r | K_r | V_r]`` order that ``NF.qkv_proj`` expects.

    Args:
        hidden_size: Vision hidden size (all heads).
        heads_per_rank: Attention heads on each encoder TP rank.
        head_dim: Dimension of one head.
        num_shards: Encoder TP size.
    """

    def transform(slices, rank):
        rank = rank % num_shards
        parts = [
            slices[0][start:end]
            for start, end in _qkv_row_ranges(
                hidden_size, heads_per_rank, head_dim, rank
            )
        ]
        return torch.cat(parts, dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def vision_qkv_bias_loader(
    hidden_size: int, heads_per_rank: int, head_dim: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Shard the fused vision ``qkv.bias`` by heads.

    The checkpoint tensor is ``[3 * hidden_size]``. HF fuses
    ``(q_bias, zeros, v_bias)`` into it, so the K part is zero.

    Args:
        hidden_size: Vision hidden size (all heads).
        heads_per_rank: Attention heads on each encoder TP rank.
        head_dim: Dimension of one head.
        num_shards: Encoder TP size.
    """

    def transform(slices, rank):
        rank = rank % num_shards
        parts = [
            slices[0][start:end]
            for start, end in _qkv_row_ranges(
                hidden_size, heads_per_rank, head_dim, rank
            )
        ]
        return torch.cat(parts, dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def fused_qkv_bias_loader(
    q_size: int, kv_size: int, num_shards: int, num_kv_replicas: int = 1
) -> SafetensorsWeightLoader:
    """Fuse separate q/k/v biases into one sharded ``[q + 2 * kv]`` bias.

    The slice order matches ``fused_qkv_weight_loader``.

    Args:
        q_size: Q size on each rank (heads per rank times head_dim).
        kv_size: K (and V) size on each rank.
        num_shards: TP size.
        num_kv_replicas: Ranks that share one KV head.
    """

    def transform(slices, rank):
        if len(slices) != 3:
            raise ValueError(
                f"fused_qkv_bias_loader got {len(slices)} slices. "
                "Map the parameter to [q_proj.bias, k_proj.bias, v_proj.bias]."
            )
        local_rank = rank % num_shards
        kv_rank = local_rank // num_kv_replicas
        q = slices[0][local_rank * q_size : (local_rank + 1) * q_size]
        k = slices[1][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        v = slices[2][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        return torch.cat([q, k, v], dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def patch_embedding_weight_loader() -> SafetensorsWeightLoader:
    """Pack the patch Conv2d weight for a matrix multiplication.

    The checkpoint tensor is ``[out, C, P, P]``. The result is
    ``[C * P * P, out]``. The patch flatten order is ``(C, P, P)``, so it
    matches ``Conv2d`` with ``kernel_size == stride == P``.
    """

    def transform(slices, rank):
        del rank
        weight = slices[0][:]
        out_channels = weight.shape[0]
        return weight.reshape(out_channels, -1).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)
