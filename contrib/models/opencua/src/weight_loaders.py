# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders of the OpenCUA text decoder.

The attention has separate Q, K and V biases. The shared
``fused_qkv_weight_loader`` fuses 2D weights only, so this module gives a 1D
loader for the fused QKV bias, with the same head sharding.

The MLP splits the intermediate dimension of each rank into chunks (see
``OpenCUATextMLP`` in ``model.py``). The chunk loaders below cut one chunk
out of the rank shard of a checkpoint weight.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def fused_qkv_bias_loader(
    q_size: int,
    kv_size: int,
    num_shards: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Create a loader that fuses the Q, K and V biases of one rank.

    Args:
        q_size: Q bias elements of one rank.
        kv_size: K (and V) bias elements of one rank.
        num_shards: TP world size.
        num_kv_replicas: Ranks that share one KV head.

    Returns:
        SafetensorsWeightLoader: Loader that gives ``[q_size + 2 * kv_size]``
        from the slices ``[q_bias, k_bias, v_bias]``.

    Example::

        >>> loader = fused_qkv_bias_loader(896, 128, num_shards=4)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) != 3:
            raise ValueError(
                f"fused_qkv_bias_loader got {len(slices)} slices. Map exactly 3 "
                "checkpoint keys in the order q_proj.bias, k_proj.bias, v_proj.bias."
            )
        local_rank = rank % num_shards
        kv_rank = local_rank // num_kv_replicas
        q = slices[0][local_rank * q_size : (local_rank + 1) * q_size]
        k = slices[1][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        v = slices[2][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        return torch.cat([q, k, v], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def chunked_column_loader(
    shard_size: int,
    start: int,
    end: int,
) -> SafetensorsWeightLoader:
    """Create a loader for one chunk of a column-parallel weight.

    The checkpoint stores ``[out, in]``. The parameter is ``[in, end - start]``.
    Rank ``r`` takes rows ``[r*shard_size + start, r*shard_size + end)`` of the
    checkpoint.

    Args:
        shard_size: Output columns of one rank.
        start: First column of the chunk in the rank shard.
        end: End column (exclusive) of the chunk in the rank shard.

    Returns:
        SafetensorsWeightLoader: Loader that gives ``[in, end - start]``.

    Example::

        >>> loader = chunked_column_loader(4736, 0, 4096)
    """
    if not 0 <= start < end <= shard_size:
        raise ValueError(
            f"Chunk [{start}, {end}) is not inside the shard of size {shard_size}."
        )

    def transform(slices: list, rank: int) -> torch.Tensor:
        base = rank * shard_size
        return slices[0][base + start : base + end].T

    return SafetensorsWeightLoader(transform=transform)


def chunked_row_loader(
    shard_size: int,
    start: int,
    end: int,
) -> SafetensorsWeightLoader:
    """Create a loader for one chunk of a row-parallel weight.

    The checkpoint stores ``[out, in]``. The parameter is ``[end - start, out]``.
    Rank ``r`` takes columns ``[r*shard_size + start, r*shard_size + end)`` of
    the checkpoint.

    Args:
        shard_size: Input rows of one rank.
        start: First row of the chunk in the rank shard.
        end: End row (exclusive) of the chunk in the rank shard.

    Returns:
        SafetensorsWeightLoader: Loader that gives ``[end - start, out]``.

    Example::

        >>> loader = chunked_row_loader(4736, 4096, 4736)
    """
    if not 0 <= start < end <= shard_size:
        raise ValueError(
            f"Chunk [{start}, {end}) is not inside the shard of size {shard_size}."
        )

    def transform(slices: list, rank: int) -> torch.Tensor:
        base = rank * shard_size
        return slices[0][:, base + start : base + end].T

    return SafetensorsWeightLoader(transform=transform)


def mlp_chunk_bounds(size: int, max_chunk: int) -> list[tuple[int, int]]:
    """Split ``[0, size)`` into contiguous chunks of at most ``max_chunk``.

    Args:
        size: Total size to split.
        max_chunk: Largest chunk size.

    Returns:
        list[tuple[int, int]]: ``(start, end)`` of each chunk.

    Example::

        >>> mlp_chunk_bounds(4736, 4096)
        [(0, 4096), (4096, 4736)]
    """
    if size <= 0 or max_chunk <= 0:
        raise ValueError(f"size ({size}) and max_chunk ({max_chunk}) must be positive.")
    return [(s, min(s + max_chunk, size)) for s in range(0, size, max_chunk)]
