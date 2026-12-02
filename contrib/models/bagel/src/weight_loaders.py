# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders of the BAGEL text model.

The checkpoint stores each projection as a separate ``nn.Linear`` weight with
the layout ``[out, in]``. The parameters of this model use the layout
``[in, out]``, because the NKI projection kernels read that layout. The fused
QKV weight, the output projection, the embedding and the LM head use the
shared loaders of ``vllm_neuron.utils.weight_loader``. This file adds the two
loaders that those do not cover: the fused QKV bias, and one chunk of the
TP shard of an MLP weight.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def head_sharded_qkv_bias_loader(
    num_q_heads_per_rank: int,
    num_kv_heads_per_rank: int,
    head_dim: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Fuse the separate q, k and v biases into one ``[q + 2 * kv]`` shard.

    Rank ``r`` takes the Q heads ``[r * nq, (r + 1) * nq)`` and the KV heads of
    group ``r // num_kv_replicas``, the same head split as
    ``fused_qkv_weight_loader``.

    Args:
        num_q_heads_per_rank: Q heads for each rank.
        num_kv_heads_per_rank: K and V heads for each rank.
        head_dim: Size of one head.
        num_kv_replicas: Number of ranks that share one KV head.

    Example:
        >>> loader = head_sharded_qkv_bias_loader(7, 1, 128)
        >>> # rank 1 gets q bias [896:1792], k bias [128:256], v bias [128:256]
    """
    q_size = num_q_heads_per_rank * head_dim
    kv_size = num_kv_heads_per_rank * head_dim

    def transform(slices, rank):
        kv_rank = rank // num_kv_replicas
        bq = slices[0][rank * q_size : (rank + 1) * q_size]
        bk = slices[1][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        bv = slices[2][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        return torch.cat([bq, bk, bv], dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def intermediate_chunk_loader(
    shard_size: int, start: int, end: int, *, row_parallel: bool
) -> SafetensorsWeightLoader:
    """Load one chunk of the TP shard of an MLP weight.

    Rank ``r`` owns the intermediate range
    ``[r * shard_size, (r + 1) * shard_size)``. This loader takes the part
    ``[start, end)`` of that range.

    Args:
        shard_size: Intermediate size for each rank.
        start: Start of the chunk in the shard.
        end: End of the chunk in the shard.
        row_parallel: ``False`` for gate and up (``[I, H]`` in the checkpoint,
            ``[H, chunk]`` in the parameter). ``True`` for down (``[H, I]`` in
            the checkpoint, ``[chunk, H]`` in the parameter).

    Example:
        >>> loader = intermediate_chunk_loader(4736, 0, 2432, row_parallel=False)
        >>> # rank 1 gets gate_proj rows [4736:7168], transposed to [3584, 2432]
    """

    def transform(slices, rank):
        lo = rank * shard_size + start
        hi = rank * shard_size + end
        if row_parallel:
            return slices[0][:, lo:hi].T.contiguous()
        return slices[0][lo:hi].T.contiguous()

    return SafetensorsWeightLoader(transform=transform)
