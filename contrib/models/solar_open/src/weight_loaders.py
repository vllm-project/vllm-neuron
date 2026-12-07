# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Solar-Open weight loaders
=========================

<-- MODEL-SPECIFIC: The checkpoint stores one tensor for each expert and each
projection (``mlp.experts.{e}.{gate,up,down}_proj.weight``). The loaders here
stack the local experts of a rank into the layout of the MoE kernels.

The load-time conversion is a transpose and a stack. The loaders do not change
the values. The router weight and the selection bias change to float32,
because the HF router computes in float32.
"""

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def expert_key(prefix: str, expert: int, proj: str) -> str:
    """Return the checkpoint key of one expert projection."""
    return f"{prefix}.mlp.experts.{expert}.{proj}.weight"


def local_expert_keys(prefix: str, experts: range) -> dict[str, list[str]]:
    """Return the checkpoint keys of the local experts for each parameter.

    The gate_up list holds all gate keys first, then all up keys.
    """
    gate = [expert_key(prefix, e, "gate_proj") for e in experts]
    up = [expert_key(prefix, e, "up_proj") for e in experts]
    down = [expert_key(prefix, e, "down_proj") for e in experts]
    return {"gate_up_proj_weight": gate + up, "down_proj_weight": down}


def stack_gate_up(gate: list[torch.Tensor], up: list[torch.Tensor]) -> torch.Tensor:
    """Stack [I, H] gate and up weights to the kernel layout [E, H, 2, I]."""
    per_expert = [torch.stack((g.T, u.T), dim=1) for g, u in zip(gate, up)]
    return torch.stack(per_expert, dim=0)


def stack_down(down: list[torch.Tensor]) -> torch.Tensor:
    """Stack [H, I] down weights to the kernel layout [E, I, H]."""
    return torch.stack([d.T for d in down], dim=0)


def expert_gate_up_loader(num_local_experts: int) -> SafetensorsWeightLoader:
    """Return a loader that builds [E_local, H, 2, I] from 2 * E_local tensors."""

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) != 2 * num_local_experts:
            raise ValueError(
                f"The gate_up loader got {len(slices)} tensors. It expects "
                f"{2 * num_local_experts}. Check the expert key mapping."
            )
        tensors = [s[:] for s in slices]
        return stack_gate_up(tensors[:num_local_experts], tensors[num_local_experts:])

    return SafetensorsWeightLoader(transform=transform)


def expert_down_loader(num_local_experts: int) -> SafetensorsWeightLoader:
    """Return a loader that builds [E_local, I, H] from E_local tensors."""

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) != num_local_experts:
            raise ValueError(
                f"The down loader got {len(slices)} tensors. It expects "
                f"{num_local_experts}. Check the expert key mapping."
            )
        return stack_down([s[:] for s in slices])

    return SafetensorsWeightLoader(transform=transform)


def transposed_loader() -> SafetensorsWeightLoader:
    """Return a loader that loads a full 2-D tensor and transposes it."""
    return SafetensorsWeightLoader(transform=lambda slices, rank: slices[0][:].T)


def float32_loader() -> SafetensorsWeightLoader:
    """Return a loader that loads a full tensor as float32."""
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: slices[0][:].to(torch.float32)
    )
