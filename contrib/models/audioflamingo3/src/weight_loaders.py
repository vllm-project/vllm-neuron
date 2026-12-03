# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for Audio Flamingo 3 (also Music Flamingo).

The checkpoint stores the Q, K and V projections as separate tensors. The
audio ``k_proj`` has no bias. The loaders below fuse the tensors into the
per-rank layout that ``NF.qkv_proj`` and ``NF.attention_decode`` read.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def audio_conv_weight_loader() -> SafetensorsWeightLoader:
    """Pack a Conv1d weight ``[out, in, k]`` for an im2col matrix product.

    The result has the shape ``[k * in, out]``. Row ``j * in + c`` holds the
    weight of input channel ``c`` at kernel tap ``j``. This matches the patch
    layout that ``AudioFlamingo3Encoder._conv_im2col`` builds.
    """

    def transform(slices, rank):
        del rank
        weight = slices[0][:]
        out_channels, in_channels, kernel_size = weight.shape
        return (
            weight.permute(2, 1, 0)
            .reshape(kernel_size * in_channels, out_channels)
            .contiguous()
        )

    return SafetensorsWeightLoader(transform=transform)


def audio_qkv_weight_loader(
    num_heads_per_rank: int,
    head_dim: int,
) -> SafetensorsWeightLoader:
    """Fuse the separate audio Q, K and V weights into one sharded QKV weight.

    Args:
        num_heads_per_rank: Attention heads on each TP rank.
        head_dim: Dimension of one attention head.
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        q, k, v = slices[0][:], slices[1][:], slices[2][:]
        fused = torch.cat(
            [
                q[rank * hd : (rank + 1) * hd],
                k[rank * hd : (rank + 1) * hd],
                v[rank * hd : (rank + 1) * hd],
            ],
            dim=0,
        )  # [3 * hd, d_model]
        return fused.T.contiguous()  # [d_model, 3 * hd]

    return SafetensorsWeightLoader(transform=transform)


def audio_qkv_bias_loader(
    num_heads_per_rank: int,
    head_dim: int,
) -> SafetensorsWeightLoader:
    """Fuse the audio Q and V biases with a zero K bias.

    The audio ``k_proj`` has no bias in the checkpoint. The mapping gives the
    Q and V bias tensors only. This loader puts zeros in the K slot.

    Args:
        num_heads_per_rank: Attention heads on each TP rank.
        head_dim: Dimension of one attention head.
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        bq, bv = slices[0][:], slices[1][:]
        q_r = bq[rank * hd : (rank + 1) * hd]
        return torch.cat(
            [q_r, torch.zeros_like(q_r), bv[rank * hd : (rank + 1) * hd]], dim=0
        )  # [3 * hd]

    return SafetensorsWeightLoader(transform=transform)


def text_qkv_bias_loader(
    q_size: int,
    kv_size: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Fuse the text Q, K and V biases into one sharded bias.

    The rank rule is the same as ``fused_qkv_weight_loader``: Q uses
    ``rank``, and K and V use ``rank // num_kv_replicas``.

    Args:
        q_size: Q width on each rank (Q heads per rank * head_dim).
        kv_size: K width on each rank (KV heads per rank * head_dim).
        num_kv_replicas: Ranks that share one KV head group.
    """

    def transform(slices, rank):
        bq, bk, bv = slices[0][:], slices[1][:], slices[2][:]
        kv_rank = rank // num_kv_replicas
        return torch.cat(
            [
                bq[rank * q_size : (rank + 1) * q_size],
                bk[kv_rank * kv_size : (kv_rank + 1) * kv_size],
                bv[kv_rank * kv_size : (kv_rank + 1) * kv_size],
            ],
            dim=0,
        )

    return SafetensorsWeightLoader(transform=transform)


def mlp_column_slice_loader(
    shard_size: int,
    start: int,
    end: int,
) -> SafetensorsWeightLoader:
    """Load one intermediate slice of a column-parallel MLP weight.

    The checkpoint weight has the shape ``[I, H]``. The rank first takes its
    shard ``[rank * shard_size : (rank + 1) * shard_size]``. The loader then
    keeps rows ``[start:end]`` of the shard and transposes to ``[H, end - start]``.

    Args:
        shard_size: Intermediate rows on each rank.
        start: First row of the slice inside the rank shard.
        end: End row (exclusive) of the slice inside the rank shard.
    """

    def transform(slices, rank):
        base = rank * shard_size
        return slices[0][base + start : base + end].T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def mlp_row_slice_loader(
    shard_size: int,
    start: int,
    end: int,
) -> SafetensorsWeightLoader:
    """Load one intermediate slice of a row-parallel MLP weight.

    The checkpoint weight has the shape ``[H, I]``. The rank first takes its
    shard of columns. The loader then keeps columns ``[start:end]`` of the shard
    and transposes to ``[end - start, H]``.

    Args:
        shard_size: Intermediate columns on each rank.
        start: First column of the slice inside the rank shard.
        end: End column (exclusive) of the slice inside the rank shard.
    """

    def transform(slices, rank):
        base = rank * shard_size
        return slices[0][:, base + start : base + end].T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def bias_slice_loader(
    shard_size: int,
    start: int,
    end: int,
) -> SafetensorsWeightLoader:
    """Load one intermediate slice of a column-parallel bias.

    The checkpoint bias has the shape ``[I]``. The rank first takes its shard
    ``[rank * shard_size : (rank + 1) * shard_size]``. The loader then keeps
    elements ``[start:end]`` of the shard.

    Args:
        shard_size: Intermediate elements on each rank.
        start: First element of the slice inside the rank shard.
        end: End element (exclusive) of the slice inside the rank shard.
    """

    def transform(slices, rank):
        base = rank * shard_size
        return slices[0][base + start : base + end].contiguous()

    return SafetensorsWeightLoader(transform=transform)
