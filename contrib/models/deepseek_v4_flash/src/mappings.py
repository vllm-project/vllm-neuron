# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Map the model parameter names to the DeepSeek-V4-Flash checkpoint keys.

The checkpoint keys have no ``model.`` prefix. Each FP8 or FP4 parameter maps
to the list ``[weight, scale]``. The routed experts map to the alternating
list ``[w_e.weight, w_e.scale, ...]`` of the local experts. The gate-up
parameter reads the ``w1`` list and then the ``w3`` list. The multi-token
prediction keys (``mtp.*``) are not used.
"""

from .config import DeepseekV4FlashConfig
from .weights import local_experts

_QUANT_ATTN = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
_HC = ("fn", "base", "scale")


def layer_mappings(
    cfg: DeepseekV4FlashConfig, i: int, rank: int, world_size: int
) -> dict[str, str | list[str]]:
    """Return the mappings of decoder layer ``i`` on ``rank``."""
    p, c = f"model.layers.{i}", f"layers.{i}"
    m: dict[str, str | list[str]] = {}
    for name in _QUANT_ATTN:
        key = f"{c}.attn.{name}"
        m[f"{p}.attn.{name}_weight"] = [f"{key}.weight", f"{key}.scale"]
    for name in ("q_norm", "kv_norm"):
        m[f"{p}.attn.{name}.weight"] = f"{c}.attn.{name}.weight"
    m[f"{p}.attn.attn_sink"] = f"{c}.attn.attn_sink"
    if cfg.compress_ratios[i]:
        cp, cc = f"{p}.attn.compressor", f"{c}.attn.compressor"
        m[f"{cp}.wkv_weight"] = f"{cc}.wkv.weight"
        m[f"{cp}.wgate_weight"] = f"{cc}.wgate.weight"
        m[f"{cp}.ape"] = f"{cc}.ape"
        m[f"{cp}.norm.weight"] = f"{cc}.norm.weight"
    for name in ("attn_norm", "ffn_norm"):
        m[f"{p}.{name}.weight"] = f"{c}.{name}.weight"
    for site in ("attn", "ffn"):
        for name in _HC:
            m[f"{p}.hc_{site}.{name}"] = f"{c}.hc_{site}_{name}"
    m[f"{p}.ffn.gate_weight"] = f"{c}.ffn.gate.weight"
    if cfg.mlp_is_hash[i]:
        m[f"{p}.ffn.tid2eid"] = f"{c}.ffn.gate.tid2eid"
    else:
        m[f"{p}.ffn.gate_bias"] = f"{c}.ffn.gate.bias"
    experts = local_experts(rank, world_size, cfg.n_routed_experts)
    keys = {}
    for w in ("w1", "w2", "w3"):
        keys[w] = []
        for e in experts:
            key = f"{c}.ffn.experts.{e}.{w}"
            keys[w] += [f"{key}.weight", f"{key}.scale"]
        m[f"{p}.ffn.shared_{w}"] = [
            f"{c}.ffn.shared_experts.{w}.weight",
            f"{c}.ffn.shared_experts.{w}.scale",
        ]
    # The routed experts load in the kernel layout. gate_up_weight reads the
    # w1 pairs and then the w3 pairs. down_weight reads the w2 pairs.
    m[f"{p}.ffn.gate_up_weight"] = keys["w1"] + keys["w3"]
    m[f"{p}.ffn.down_weight"] = keys["w2"]
    return m


def checkpoint_mappings(
    cfg: DeepseekV4FlashConfig, rank: int, world_size: int
) -> dict[str, str | list[str]]:
    """Return the mappings of all parameters on ``rank``.

    Example:
        >>> m = checkpoint_mappings(cfg, rank=0, world_size=64)
        >>> m["lm_head.weight"]
        'head.weight'
    """
    m: dict[str, str | list[str]] = {
        "model.embed.weight": "embed.weight",
        "lm_head.weight": "head.weight",
        "model.norm.weight": "norm.weight",
        "model.hc_head.hc_fn": "hc_head_fn",
        "model.hc_head.hc_base": "hc_head_base",
        "model.hc_head.hc_scale": "hc_head_scale",
    }
    if cfg.tie_word_embeddings:
        m["lm_head.weight"] = "embed.weight"
    for i in range(cfg.num_hidden_layers):
        m.update(layer_mappings(cfg, i, rank, world_size))
    return m


def expert_coverage(
    cfg: DeepseekV4FlashConfig, world_size: int
) -> dict[int, list[int]]:
    """Return the routed experts of each rank. The union holds every expert.

    Example:
        >>> cov = expert_coverage(cfg, 64)
        >>> sorted(e for ids in cov.values() for e in ids) == list(range(256))
        True
    """
    return {
        r: local_experts(r, world_size, cfg.n_routed_experts) for r in range(world_size)
    }
