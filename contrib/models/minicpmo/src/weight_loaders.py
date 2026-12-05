# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders of the MiniCPM-o text decoder.

Each loader converts checkpoint tensors into the parameter layout that the NKI
kernels read. The kernels read a projection weight as ``[in, out]``. The
checkpoint stores an ``nn.Linear`` weight as ``[out, in]``, so the MLP
loaders transpose the tensor.

- ``fused_qkv_bias_loader`` fuses the Q, K and V biases of one rank.
- The MLP loaders pad the per-rank intermediate dimension with zeros and split
  it into equal chunks. One ``NF.mlp`` call then runs on each chunk.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def fused_qkv_bias_loader(
    q_size: int,
    kv_size: int,
    num_shards: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Fuse the Q, K and V biases into one sharded ``[q + 2 * kv]`` bias.

    The mapping gives ``[q_bias, k_bias, v_bias]``. The Q bias gives the slice
    of the Q heads of the rank. The K and V biases give the slice of the KV
    heads of the rank. With KV replication, a group of ``num_kv_replicas``
    ranks shares one KV head.

    Args:
        q_size: The Q bias size on one rank.
        kv_size: The K (and V) bias size on one rank.
        num_shards: The TP degree.
        num_kv_replicas: The number of ranks that share one KV shard.
    """

    def transform(slices, rank):
        assert len(slices) == 3, "Expect [q_bias, k_bias, v_bias] slices."
        local_rank = rank % num_shards
        kv_rank = local_rank // num_kv_replicas
        bq = slices[0][local_rank * q_size : (local_rank + 1) * q_size]
        bk = slices[1][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        bv = slices[2][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        return torch.cat([bq, bk, bv], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def pad_and_chunk(
    weight_in_out: torch.Tensor,
    intermediate_dim: int,
    padded_size: int,
    num_chunks: int,
) -> torch.Tensor:
    """Pad the intermediate dim of an ``[in, out]`` weight and split it into chunks.

    For ``intermediate_dim == 1`` the input is ``[H, I]`` and the output is
    ``[num_chunks, H, padded_size / num_chunks]``. For ``intermediate_dim == 0``
    the input is ``[I, H]`` and the output is
    ``[num_chunks, padded_size / num_chunks, H]``.

    Example:
        >>> pad_and_chunk(torch.ones(4, 6), 1, 8, 2).shape
        torch.Size([2, 4, 4])
        >>> pad_and_chunk(torch.ones(6, 4), 0, 8, 2)[1, 2:].sum().item()
        0.0
    """
    size = weight_in_out.shape[intermediate_dim]
    assert size <= padded_size, f"Size {size} is larger than padded size {padded_size}."
    assert padded_size % num_chunks == 0
    chunk = padded_size // num_chunks
    if intermediate_dim == 1:
        w = F.pad(weight_in_out, (0, padded_size - size))
        return w.view(w.shape[0], num_chunks, chunk).permute(1, 0, 2).contiguous()
    w = F.pad(weight_in_out, (0, 0, 0, padded_size - size))
    return w.view(num_chunks, chunk, w.shape[1]).contiguous()


def chunked_mlp_up_loader(
    shard_size: int,
    num_shards: int,
    padded_size: int,
    num_chunks: int,
) -> SafetensorsWeightLoader:
    """Load a gate or up weight into ``[num_chunks, H, padded_size / num_chunks]``.

    The checkpoint stores ``[I, H]``. The loader takes the rows of this rank,
    transposes them, pads them with zeros and splits them into chunks. A zero
    gate column and a zero up column give a zero activation, so the padding
    does not change the output.

    Args:
        shard_size: The intermediate size on one rank, before padding.
        num_shards: The TP degree.
        padded_size: The intermediate size on one rank, after padding.
        num_chunks: The number of chunks.
    """

    def transform(slices, rank):
        local_rank = rank % num_shards
        w = slices[0][local_rank * shard_size : (local_rank + 1) * shard_size]
        return pad_and_chunk(w.T, 1, padded_size, num_chunks)

    return SafetensorsWeightLoader(transform=transform)


def chunked_mlp_down_loader(
    shard_size: int,
    num_shards: int,
    padded_size: int,
    num_chunks: int,
) -> SafetensorsWeightLoader:
    """Load a down weight into ``[num_chunks, padded_size / num_chunks, H]``.

    The checkpoint stores ``[H, I]``. The loader takes the columns of this
    rank, transposes them, pads them with zero rows and splits them into
    chunks.

    Args:
        shard_size: The intermediate size on one rank, before padding.
        num_shards: The TP degree.
        padded_size: The intermediate size on one rank, after padding.
        num_chunks: The number of chunks.
    """

    def transform(slices, rank):
        local_rank = rank % num_shards
        w = slices[0][:, local_rank * shard_size : (local_rank + 1) * shard_size]
        return pad_and_chunk(w.T, 0, padded_size, num_chunks)

    return SafetensorsWeightLoader(transform=transform)
