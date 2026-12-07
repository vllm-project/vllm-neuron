# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The fused Q/K/V bias loader, the bias counterpart of ``fused_qkv_weight_loader``.

``vllm_neuron/utils/weight_loader.py`` of vLLM Neuron 0.32.0.1.3.0 has a
loader that fuses the Q, K and V weights of one rank (``fused_qkv_weight_loader``)
and a loader that divides a row-parallel bias by the TP degree
(``scaled_bias_loader``). It has no loader for 1-D Q, K and V biases. This file
adds one, with the rank layout of ``fused_qkv_weight_loader`` for a plain TP
group (no attention data parallelism, which the factory refuses).
"""

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def fused_qkv_bias_loader(
    q_size: int,
    kv_size: int,
    num_shards: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Fuse the Q, K and V biases of one rank into ``[q | k | v]``.

    Rank ``r`` gets ``q[r * q_size:(r + 1) * q_size]`` and the K and V slices of
    KV shard ``r // num_kv_replicas``, as ``fused_qkv_weight_loader`` gives the
    output columns of the fused weight. Give the bias the same arguments as the
    weight, so that each bias element stays aligned with its output column.

    Args:
        q_size: Size of the Q bias on one rank (Q heads per rank x head_dim).
        kv_size: Size of the K bias (and the V bias) on one rank.
        num_shards: TP degree.
        num_kv_replicas: Number of ranks that share one KV head shard.

    Returns:
        A loader that gives a 1-D tensor of size ``q_size + 2 * kv_size``.

    Example:
        8 KV heads of size 128 at TP 16 (each KV head on 2 ranks)::

            set_weight_loader(qkv_bias, fused_qkv_bias_loader(
                q_size=2 * 128, kv_size=128, num_shards=16, num_kv_replicas=2))
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 3, (
            "fused_qkv_bias_loader expects the [Q, K, V] bias slices in order"
        )
        for slice_obj in slices:
            assert len(slice_obj.get_shape()) == 1, "A Q/K/V bias slice must be 1-D"

        q_rank = rank % num_shards
        kv_rank = q_rank // num_kv_replicas
        parts = []
        for slice_obj, size, shard_rank in zip(
            slices, (q_size, kv_size, kv_size), (q_rank, kv_rank, kv_rank)
        ):
            start = shard_rank * size
            parts.append(slice_obj[start : start + size])
        return torch.cat(parts, dim=0)

    return SafetensorsWeightLoader(transform=transform)
