# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiMo-V2 checkpoint mappings
===========================

<-- MODEL-SPECIFIC: Each function maps the parameters of one module to their
checkpoint keys and attaches the weight loaders. The keys of the returned
dict are relative to the module. The model adds the module prefix.

>>> PARALLELISM: The loaders select the rank shard at load time. <<<
"""

import torch

from vllm_neuron.utils.weight_loader import set_weight_loader

from . import weights as W
from .layers import MiMoV2Attention, MiMoV2DenseMLP, MiMoV2MoE


def attention_mappings(
    attn: MiMoV2Attention, layer: int, names: set[str], qkv_chunks: int
) -> dict[str, list[str]]:
    """Map the attention parameters of a layer to checkpoint keys.

    ``qkv_chunks`` is the row chunk count of the fused qkv weight (see
    ``weights.QKVLayout``).

    Example:
        >>> m = attention_mappings(attn, 1, checkpoint.get_tensor_names(), 4)
    """
    pre = f"model.layers.{layer}.self_attn"
    mappings = {}
    keys, scaled = W.weight_keys(f"{pre}.qkv_proj", names)
    mappings["qkv_weight"] = keys
    layout = W.QKVLayout(
        attn.num_heads, attn.num_kv, attn.head_dim, attn.v_dim, qkv_chunks
    )
    # <-- MODEL-SPECIFIC: Pad each head to HEAD_PAD columns and fold the V scale.
    set_weight_loader(
        attn.qkv_weight,
        W.padded_qkv_loader(
            attn.tp, layout, scaled, attn.rope_dim, attn.v_scale, attn.dtype
        ),
    )
    keys, scaled = W.weight_keys(f"{pre}.o_proj", names)
    mappings["o_weight"] = keys
    shard = attn.heads_per_rank * attn.v_dim
    set_weight_loader(attn.o_weight, W.col_shard_loader(shard, scaled, attn.dtype))
    if attn.sink is not None:
        mappings["sink"] = [f"{pre}.attention_sink_bias"]
        set_weight_loader(
            attn.sink, W.vector_shard_loader(attn.heads_per_rank, torch.float32)
        )
    return mappings


def dense_mappings(
    mlp: MiMoV2DenseMLP, layer: int, names: set[str]
) -> dict[str, list[str]]:
    """Map the dense MLP parameters of a layer to checkpoint keys.

    Example:
        >>> m = dense_mappings(mlp, 0, checkpoint.get_tensor_names())
    """
    shard = mlp.gate_weight.shape[1]
    mappings = {}
    for proj, loader in (
        ("gate", W.row_shard_loader),
        ("up", W.row_shard_loader),
        ("down", W.col_shard_loader),
    ):
        keys, scaled = W.weight_keys(f"model.layers.{layer}.mlp.{proj}_proj", names)
        mappings[f"{proj}_weight"] = keys
        param = getattr(mlp, f"{proj}_weight")
        set_weight_loader(param, loader(shard, scaled, param.dtype))
    return mappings


def moe_mappings(
    mlp: MiMoV2MoE, layer: int, names: set[str], rank: int
) -> dict[str, list[str]]:
    """Map the router and the local experts of a rank to checkpoint keys.

    Rank r owns the complete experts [r * E_local, (r + 1) * E_local).

    Example:
        >>> m = moe_mappings(moe, 1, checkpoint.get_tensor_names(), rank=0)
    """
    pre = f"model.layers.{layer}.mlp"
    mappings = {
        "router_weight": [f"{pre}.gate.weight"],
        "router_bias": [f"{pre}.gate.e_score_correction_bias"],
    }
    # router_noaux_tc reads the router weight as [H, E].
    set_weight_loader(mlp.router_weight, W.router_t_loader())
    set_weight_loader(mlp.router_bias, W.fp32_loader())
    first = rank * mlp.num_local
    experts = range(first, first + mlp.num_local)

    def keys(e: int, proj: str) -> tuple[list[str], bool]:
        return W.weight_keys(f"{pre}.experts.{e}.{proj}_proj", names)

    # For each expert: the gate keys, then the up keys (weight, then scale).
    gate_up, scaled = [], False
    for e in experts:
        for proj in ("gate", "up"):
            k, scaled = keys(e, proj)
            gate_up.extend(k)
    mappings["gate_up_weight"] = gate_up
    set_weight_loader(
        mlp.gate_up_weight,
        W.experts_gate_up_loader(mlp.num_local, scaled, mlp.dtype),
    )
    down = []
    for e in experts:
        k, scaled = keys(e, "down")
        down.extend(k)
    mappings["down_weight"] = down
    set_weight_loader(
        mlp.down_weight, W.experts_down_loader(mlp.num_local, scaled, mlp.dtype)
    )
    return mappings
