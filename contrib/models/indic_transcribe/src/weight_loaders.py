# SPDX-License-Identifier: Apache-2.0
"""Checkpoint transforms for the IndicCanary decoder.

``fused_head_shard_loader`` is copied from the Nemotron-Parse contrib model
proposed in vllm-project/vllm-neuron#246 (``src/weight_loaders.py``, same
repository, Apache-2.0), so this folder imports nothing from another contrib
model.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def fused_head_shard_loader(
    shard_size: int, is_weight: bool
) -> SafetensorsWeightLoader:
    """Shard each checkpoint tensor on its output dimension and concatenate.

    The decoder fuses ``query_net``, ``key_net`` and ``value_net`` into one
    parameter. Each rank takes the rows ``[rank * shard_size, (rank + 1) *
    shard_size)`` of each tensor, in the mapping order.

    Args:
        shard_size: Output features for each rank, for each tensor.
        is_weight: True for an ``[out, in]`` weight (result ``[in, n * shard]``),
            False for a bias (result ``[n * shard]``).
    """

    def transform(slices, rank):
        start, end = rank * shard_size, (rank + 1) * shard_size
        parts = []
        for s in slices:
            part = s[start:end]
            parts.append(part.T if is_weight else part)
        return torch.cat(parts, dim=-1)

    return SafetensorsWeightLoader(transform=transform)
