# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint loaders of the Qwen2-MoE weights that the shared loaders do not cover.

``fused_qkv_bias_loader`` is adapted from
``vllm_neuron/model/gpt_oss/weight_loaders_bf16.py`` of vLLM Neuron
0.32.0.1.3.0, without the attention data-parallel arguments. The two expert
loaders stack the per-expert tensors of the published checkpoint.

The checkpoint stores one tensor for each expert and projection. The loaders
stack the experts and shard the intermediate dimension across TP. The Q, K
and V biases are fused in the column order of the fused QKV weight.
"""

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def fused_qkv_bias_loader(
    q_size: int,
    kv_size: int,
    num_shards: int,
    num_kv_heads: int,
    head_dim: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Return a loader that fuses the Q, K and V biases of one TP rank.

    The mapping gives three slices: ``q_proj.bias``, ``k_proj.bias`` and
    ``v_proj.bias``. The result is ``[q_size + 2 * kv_size]``: the Q bias of
    the rank's heads, then the K bias and the V bias of the rank's KV heads.
    When the TP size is at least the KV head count, ``num_kv_replicas`` ranks
    share one KV head.

    Args:
        q_size: Q width on one rank (Q heads per rank times head_dim).
        kv_size: K (or V) width on one rank.
        num_shards: Tensor-parallel size.
        num_kv_heads: Number of KV heads in the checkpoint.
        head_dim: Head dimension.
        num_kv_replicas: Number of ranks that hold the same KV head.

    Returns:
        A loader for the fused QKV bias parameter.

    Example:
        >>> loader = fused_qkv_bias_loader(256, 256, 8, 16, 128)
    """
    if num_shards >= num_kv_heads:
        num_kv_heads_per_rank = 1
    else:
        num_kv_heads_per_rank = num_kv_heads // num_shards
    kv_size_per_rank = num_kv_heads_per_rank * head_dim
    if kv_size_per_rank != kv_size:
        raise ValueError(
            f"kv_size ({kv_size}) is not the KV width of one rank "
            f"({kv_size_per_rank} for {num_kv_heads} KV heads at TP {num_shards})."
        )

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) != 3:
            raise ValueError(
                f"The QKV bias loader got {len(slices)} slices. It needs 3 "
                "(q_proj.bias, k_proj.bias, v_proj.bias)."
            )
        q_slice, k_slice, v_slice = slices

        q_start = rank * q_size
        q_tensor = q_slice[q_start : q_start + q_size]

        kv_rank = rank // num_kv_replicas
        kv_start = kv_rank * kv_size_per_rank
        k_tensor = k_slice[kv_start : kv_start + kv_size_per_rank]
        v_tensor = v_slice[kv_start : kv_start + kv_size_per_rank]

        return torch.cat([q_tensor, k_tensor, v_tensor], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def stacked_expert_gate_up_loader(
    num_experts: int, intermediate_size_per_rank: int
) -> SafetensorsWeightLoader:
    """Return a loader that stacks the gate and up weights of all experts.

    The mapping gives ``2 * num_experts`` slices in the order
    ``[gate_0 .. gate_{E-1}, up_0 .. up_{E-1}]``. Each slice has the HF shape
    ``[I, H]``. The result has the shape ``[E, H, 2 * I_TP]``: the gate shard
    of the rank, then the up shard of the rank.

    Args:
        num_experts: Number of routed experts (E).
        intermediate_size_per_rank: Expert intermediate size on one rank (I_TP).

    Returns:
        A loader for the fused gate/up parameter.

    Example:
        >>> loader = stacked_expert_gate_up_loader(60, 176)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) != 2 * num_experts:
            raise ValueError(
                f"The gate/up loader got {len(slices)} slices. It needs "
                f"{2 * num_experts} slices (gate then up for each expert)."
            )
        start = rank * intermediate_size_per_rank
        end = start + intermediate_size_per_rank
        experts = []
        for e in range(num_experts):
            gate = slices[e][start:end, :]  # [I_TP, H]
            up = slices[num_experts + e][start:end, :]  # [I_TP, H]
            experts.append(torch.cat([gate, up], dim=0).T)  # [H, 2 * I_TP]
        return torch.stack(experts, dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def stacked_expert_down_loader(
    num_experts: int, intermediate_size_per_rank: int
) -> SafetensorsWeightLoader:
    """Return a loader that stacks the down weights of all experts.

    The mapping gives ``num_experts`` slices with the HF shape ``[H, I]``.
    The result has the shape ``[E, I_TP, H]``.

    Args:
        num_experts: Number of routed experts (E).
        intermediate_size_per_rank: Expert intermediate size on one rank (I_TP).

    Returns:
        A loader for the stacked down parameter.

    Example:
        >>> loader = stacked_expert_down_loader(60, 176)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) != num_experts:
            raise ValueError(
                f"The down loader got {len(slices)} slices. It needs "
                f"{num_experts} slices (one for each expert)."
            )
        start = rank * intermediate_size_per_rank
        end = start + intermediate_size_per_rank
        experts = [slices[e][:, start:end].T for e in range(num_experts)]
        return torch.stack(experts, dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)
