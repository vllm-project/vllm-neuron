# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GraniteMoe expert weight loaders.

The HF GraniteMoe checkpoint stores the experts of one layer as two 3D tensors:

- ``block_sparse_moe.input_linear.weight``: ``[E, 2 * I, H]``. Rows ``[0, I)``
  are the gate projection. Rows ``[I, 2 * I)`` are the up projection.
- ``block_sparse_moe.output_linear.weight``: ``[E, H, I]``.

The loaders shard the intermediate dimension across the TP ranks. They also
transpose the tensors into the layout that the MoE kernels use.
"""

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def expert_gate_up_weight_loader(
    intermediate_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Create a loader for the fused expert gate/up weight.

    The result has the shape ``[E, H, 2 * I_tp]``. The first ``I_tp`` columns
    hold the gate shard of this rank, and the next ``I_tp`` columns hold the up
    shard. A reshape to ``[E, H, 2, I_tp]`` gives the kernel layout.

    Args:
        intermediate_size: Per-expert intermediate size ``I`` (not sharded).
        num_shards: Number of TP shards for the intermediate dimension.

    Returns:
        A SafetensorsWeightLoader for ``input_linear.weight``.

    Example::

        >>> loader = expert_gate_up_weight_loader(intermediate_size=512, num_shards=4)
        >>> w = torch.randn(32, 1024, 1024)
        >>> loader.transform([w], 1).shape
        torch.Size([32, 1024, 256])
    """
    if intermediate_size % num_shards != 0:
        raise ValueError(
            f"Intermediate size {intermediate_size} is not divisible by the TP "
            f"degree {num_shards}. Use a TP degree that divides it."
        )
    shard = intermediate_size // num_shards

    def transform(slices: list, rank: int) -> torch.Tensor:
        s = slices[0]
        gate = s[:, rank * shard : (rank + 1) * shard, :]
        up = s[
            :,
            intermediate_size + rank * shard : intermediate_size + (rank + 1) * shard,
            :,
        ]
        # [E, 2 * I_tp, H] -> [E, H, 2 * I_tp]
        return torch.cat([gate, up], dim=1).transpose(1, 2).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def expert_down_weight_loader(
    intermediate_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Create a loader for the expert down weight.

    The result has the shape ``[E, I_tp, H]``.

    Args:
        intermediate_size: Per-expert intermediate size ``I`` (not sharded).
        num_shards: Number of TP shards for the intermediate dimension.

    Returns:
        A SafetensorsWeightLoader for ``output_linear.weight``.

    Example::

        >>> loader = expert_down_weight_loader(intermediate_size=512, num_shards=4)
        >>> w = torch.randn(32, 1024, 512)
        >>> loader.transform([w], 3).shape
        torch.Size([32, 128, 1024])
    """
    if intermediate_size % num_shards != 0:
        raise ValueError(
            f"Intermediate size {intermediate_size} is not divisible by the TP "
            f"degree {num_shards}. Use a TP degree that divides it."
        )
    shard = intermediate_size // num_shards

    def transform(slices: list, rank: int) -> torch.Tensor:
        s = slices[0]
        # [E, H, I_tp] -> [E, I_tp, H]
        return s[:, :, rank * shard : (rank + 1) * shard].transpose(1, 2).contiguous()

    return SafetensorsWeightLoader(transform=transform)
