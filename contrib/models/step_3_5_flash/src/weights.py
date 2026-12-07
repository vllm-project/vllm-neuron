# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Step-3.5-Flash weight loaders and checkpoint key mappings.

>>> PARALLELISM <<<
The loaders receive the global rank. Attention, the dense MLP, and the shared
expert shard over the ``tp_sub`` ranks of an EP row (sub rank =
rank % tp_sub). The routed experts shard over the EP rows and the
intermediate dimension.

Load-time conversions. The values do not change, except for the exact
1 / ep_degree scale:

- Each HF Linear weight [out, in] is transposed to [in, out].
- q, k, v fuse into one [H, q + 2 * kv] tensor for each rank. In the
  full-attention layers (partial RoPE), the dims of each Q and K head and of
  the q_norm and k_norm weights take the order of
  :func:`~layers.rope_head_permutation`.
- The routed gate and up weights [E, I, H] fuse to [E_local, H, 2 * I_shard].
- The routed down weight [E, H, I] becomes [E_local, I_shard, H].
- o_proj, the dense down_proj, and the shared down_proj are multiplied by
  1 / ep_degree. ep_degree is a power of 2, so the bf16 result is exact.
- The router weight and the router bias stay in fp32.
- The MTP layers 45-47 are not used by the decoder, so no mapping reads them.
"""

import torch

from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    expert_parallel_tensor_dim_loader,
)

from .layers import ParallelLayout


def _permute_heads(rows: torch.Tensor, heads: int, perm: torch.Tensor | None):
    """Permute the dims of each head in rows [heads * D, H]."""
    if perm is None:
        return rows
    head_dim = perm.numel()
    return rows.reshape(heads, head_dim, -1)[:, perm, :].reshape(heads * head_dim, -1)


def fused_qkv_loader(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    tp_sub: int,
    perm: torch.Tensor | None,
) -> SafetensorsWeightLoader:
    """Fuse q, k, v [out, H] into [H, q + 2 * kv] for the sub rank.

    Args:
        num_heads: Q heads on one rank.
        num_kv_heads: KV heads on one rank.
        head_dim: The size of one head.
        tp_sub: The size of the TP sub-group (ranks of one EP row).
        perm: The head-dim permutation of Q and K, or None for the identity.
    """
    q_rows = num_heads * head_dim
    kv_rows = num_kv_heads * head_dim

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 3, "fused_qkv_loader expects the q, k and v tensors"
        s = rank % tp_sub
        q = slices[0][s * q_rows : (s + 1) * q_rows, :]
        k = slices[1][s * kv_rows : (s + 1) * kv_rows, :]
        v = slices[2][s * kv_rows : (s + 1) * kv_rows, :]
        q = _permute_heads(q, num_heads, perm)
        k = _permute_heads(k, num_kv_heads, perm)
        return torch.cat([q, k, v], dim=0).T

    return SafetensorsWeightLoader(transform=transform)


def head_norm_loader(perm: torch.Tensor | None) -> SafetensorsWeightLoader:
    """Load a per-head norm weight [D] in the permuted head layout."""

    def transform(slices, rank: int) -> torch.Tensor:
        weight = slices[0][:]
        return weight if perm is None else weight[perm]

    return SafetensorsWeightLoader(transform=transform)


def sub_sharded_rows_loader(shard: int, tp_sub: int) -> SafetensorsWeightLoader:
    """Load rows [s * shard, (s + 1) * shard) of [out, H] as [H, shard]."""

    def transform(slices, rank: int) -> torch.Tensor:
        start = (rank % tp_sub) * shard
        return slices[0][start : start + shard, :].T

    return SafetensorsWeightLoader(transform=transform)


def scaled_row_loader(shard: int, layout: ParallelLayout) -> SafetensorsWeightLoader:
    """Load columns of an output weight [H, in] as [shard, H], scaled.

    The scale is 1 / ep_degree, because each EP row holds a copy of this
    weight and the world reduction sums all copies.
    """
    tp_sub = layout.tp_sub
    scale = layout.replica_scale

    def transform(slices, rank: int) -> torch.Tensor:
        start = (rank % tp_sub) * shard
        weight = slices[0][:, start : start + shard].T
        if scale == 1.0:
            return weight
        return (weight.float() * scale).to(weight.dtype)

    return SafetensorsWeightLoader(transform=transform)


def _local_experts(num_experts: int, layout: ParallelLayout, rank: int) -> list:
    per_rank = num_experts // layout.ep_degree
    start = layout.ep_rank(rank) * per_rank
    return list(range(start, start + per_rank))


def expert_gate_up_loader(
    num_experts: int, shard: int, layout: ParallelLayout, rank: int
) -> SafetensorsWeightLoader:
    """Fuse gate and up [E, I, H] into [E_local, H, 2 * shard]."""
    tp_sub = layout.tp_sub

    def transform(slices, rank: int) -> torch.Tensor:
        start = (rank % tp_sub) * shard
        parts = [s[:, start : start + shard, :].transpose(1, 2) for s in slices]
        return torch.cat(parts, dim=2)

    inner = SafetensorsWeightLoader(transform=transform)
    local = _local_experts(num_experts, layout, rank)
    return expert_parallel_tensor_dim_loader(local, inner, expert_dim=0)


def expert_down_loader(
    num_experts: int, shard: int, layout: ParallelLayout, rank: int
) -> SafetensorsWeightLoader:
    """Load down [E, H, I] as [E_local, shard, H]."""
    tp_sub = layout.tp_sub

    def transform(slices, rank: int) -> torch.Tensor:
        start = (rank % tp_sub) * shard
        return slices[0][:, :, start : start + shard].transpose(1, 2)

    inner = SafetensorsWeightLoader(transform=transform)
    local = _local_experts(num_experts, layout, rank)
    return expert_parallel_tensor_dim_loader(local, inner, expert_dim=0)


def vocab_loader(shard: int, world: int) -> SafetensorsWeightLoader:
    """Load rows of a [V, H] weight for the vocab shard of the world rank."""

    def transform(slices, rank: int) -> torch.Tensor:
        start = (rank % world) * shard
        return slices[0][start : start + shard, :]

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Checkpoint key mappings
# <-- MODEL-SPECIFIC: Step-3.5-Flash checkpoint names
# =============================================================================


def _attention_mappings(prefix: str) -> dict:
    attn = f"{prefix}.self_attn"
    return {
        f"{attn}.qkv_proj_weight": [
            f"{attn}.q_proj.weight",
            f"{attn}.k_proj.weight",
            f"{attn}.v_proj.weight",
        ],
        f"{attn}.g_proj_weight": f"{attn}.g_proj.weight",
        f"{attn}.o_proj_weight": f"{attn}.o_proj.weight",
        f"{attn}.q_norm_weight": f"{attn}.q_norm.weight",
        f"{attn}.k_norm_weight": f"{attn}.k_norm.weight",
    }


def _mlp_mappings(param_prefix: str, ckpt_prefix: str) -> dict:
    return {
        f"{param_prefix}.{name}_proj_weight": f"{ckpt_prefix}.{name}_proj.weight"
        for name in ("gate", "up", "down")
    }


def _moe_mappings(prefix: str) -> dict:
    moe = f"{prefix}.moe"
    out = {
        f"{moe}.router_weight": f"{moe}.gate.weight",
        f"{moe}.router_bias": f"{moe}.router_bias",
        f"{moe}.gate_up_proj_weight": [
            f"{moe}.gate_proj.weight",
            f"{moe}.up_proj.weight",
        ],
        f"{moe}.down_proj_weight": f"{moe}.down_proj.weight",
    }
    out.update(_mlp_mappings(f"{moe}.shared", f"{prefix}.share_expert"))
    return out


def build_mappings(num_layers: int, moe_layers: list[int]) -> dict:
    """Return the parameter name to checkpoint key mappings.

    Example:
        >>> m = build_mappings(4, [3])
        >>> m["model.layers.3.moe.router_weight"]
        'model.layers.3.moe.gate.weight'
    """
    mappings = {}
    for i in range(num_layers):
        prefix = f"model.layers.{i}"
        # The norm names are equal to the checkpoint names. List them, so the
        # mappings name every decoder key that the model reads.
        for norm in ("input_layernorm", "post_attention_layernorm"):
            mappings[f"{prefix}.{norm}.weight"] = f"{prefix}.{norm}.weight"
        mappings.update(_attention_mappings(prefix))
        if i in moe_layers:
            mappings.update(_moe_mappings(prefix))
        else:
            mappings.update(_mlp_mappings(f"{prefix}.mlp", f"{prefix}.mlp"))
    return mappings
