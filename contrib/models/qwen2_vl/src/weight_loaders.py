# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders of the Qwen2-VL text decoder.

The text attention has a separate bias for Q, K and V. The text QKV bias
loader shards each bias by head and fuses the three shards in the same
order as ``fused_qkv_weight_loader``.

The text decoder keeps its projection weights with a zero-padded hidden
dim (see ``padded_hidden_size`` in ``model.py``). ``zero_pad_loader`` adds the
zero rows or columns once at load time.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, pad_to_shape

__all__ = [
    "text_qkv_bias_loader",
    "zero_pad_loader",
]


def zero_pad_loader(
    loader: SafetensorsWeightLoader, target_shape: tuple[int, ...]
) -> SafetensorsWeightLoader:
    """Load with ``loader``, then add zeros at the end of each dim to ``target_shape``.

    Args:
        loader: The loader that gives the sharded tensor.
        target_shape: The shape of the parameter.

    Returns:
        A SafetensorsWeightLoader that gives a tensor with ``target_shape``.

    Example:
        >>> base = sharding_weight_loader(shard_dim=1, shard_size=2432, num_shards=2)
        >>> set_weight_loader(mlp.gate_proj_weight, zero_pad_loader(base, (1024, 2432)))
    """
    target = tuple(target_shape)

    def transform(slices, rank: int) -> torch.Tensor:
        tensor = loader.load(slices, rank)
        if tensor.dim() != len(target) or any(
            actual > size for actual, size in zip(tensor.shape, target)
        ):
            raise ValueError(
                f"The loaded tensor {tuple(tensor.shape)} is larger than the "
                f"parameter {target}. Check the shard sizes of the loader."
            )
        return pad_to_shape(tensor, target)

    return SafetensorsWeightLoader(transform=transform)


def text_qkv_bias_loader(
    q_size: int,
    kv_size: int,
    num_shards: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Load the separate Q, K and V biases into one fused bias for each rank.

    The rank selection is the same as ``fused_qkv_weight_loader``: Q uses the
    TP rank, and K and V use ``rank // num_kv_replicas``.

    Args:
        q_size: Size of the Q bias for each rank.
        kv_size: Size of the K bias (and the V bias) for each rank.
        num_shards: TP world size.
        num_kv_replicas: Number of ranks that hold the same KV head.

    Returns:
        A SafetensorsWeightLoader that gives a 1D tensor [q_size + 2 * kv_size].

    Example:
        >>> loader = text_qkv_bias_loader(q_size=448, kv_size=64, num_shards=2)
        >>> set_weight_loader(attn.qkv_proj_bias, loader)
    """

    def transform(slices, rank: int) -> torch.Tensor:
        if len(slices) != 3:
            raise ValueError(
                f"The QKV bias loader got {len(slices)} tensors. "
                "Give the Q, K and V bias tensors in this order."
            )
        local_rank = rank % num_shards
        kv_rank = local_rank // num_kv_replicas
        parts = []
        for slice_obj, size, shard_rank in zip(
            slices, (q_size, kv_size, kv_size), (local_rank, kv_rank, kv_rank)
        ):
            parts.append(slice_obj[shard_rank * size : (shard_rank + 1) * size])
        return torch.cat(parts, dim=0)

    return SafetensorsWeightLoader(transform=transform)
