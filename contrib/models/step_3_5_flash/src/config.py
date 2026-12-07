# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Step-3.5-Flash configuration.

<-- MODEL-SPECIFIC: All fields in this file are specific to Step-3.5-Flash.

The checkpoint ``config.json`` lists 48 entries in the per-layer lists. The
last 3 entries are for the multi-token prediction (MTP) layers. The model has
45 decoder layers, so this config keeps the first 45 entries only.

The HF config can come in three forms, and the parser accepts all of them:

* the raw ``config.json`` (a path or a dict),
* the vLLM ``Step3p5Config`` that the engine passes to the model (raw field
  names, with the RoPE scaling moved into ``rope_parameters``),
* the transformers ``Step3p7TextConfig`` (renamed fields, one RoPE dict for
  each layer type).
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

FULL_ATTENTION = "full_attention"
SLIDING_ATTENTION = "sliding_attention"


@dataclass
class Step3p5Config:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 128896
    hidden_size: int = 4096
    intermediate_size: int = 11264
    num_hidden_layers: int = 45
    num_attention_heads: int = 64
    num_sliding_attention_heads: int = 96
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-5
    sliding_window: int = 512
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Per-layer lists. Each list has num_hidden_layers entries.
    layer_types: list[str] = field(default_factory=list)
    rope_thetas: list[float] = field(default_factory=list)
    partial_rotary_factors: list[float] = field(default_factory=list)
    swiglu_limits: list[float] = field(default_factory=list)
    swiglu_limits_shared: list[float] = field(default_factory=list)
    moe_layers: list[int] = field(default_factory=list)

    # RoPE scaling (llama3 type) for the layer types in yarn_only_types.
    rope_scaling: dict | None = None
    yarn_only_types: list[str] = field(default_factory=lambda: [FULL_ATTENTION])

    # MoE
    num_experts: int = 288
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 1280
    share_expert_dim: int = 1280
    moe_router_scaling_factor: float = 3.0

    neuron_config: NeuronConfig | None = None

    def is_sliding(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == SLIDING_ATTENTION

    def num_heads(self, layer_idx: int) -> int:
        if self.is_sliding(layer_idx):
            return self.num_sliding_attention_heads
        return self.num_attention_heads

    def rotary_dim(self, layer_idx: int) -> int:
        """Return the number of head dims that RoPE rotates in this layer.

        Example:
            >>> cfg = Step3p5Config(layer_types=[FULL_ATTENTION],
            ...                     partial_rotary_factors=[0.5])
            >>> cfg.rotary_dim(0)
            64
        """
        return int(self.head_dim * self.partial_rotary_factors[layer_idx])

    def is_moe(self, layer_idx: int) -> bool:
        return layer_idx in self.moe_layers

    def rope_scaling_for(self, layer_idx: int) -> dict | None:
        if self.layer_types[layer_idx] in self.yarn_only_types:
            return self.rope_scaling
        return None

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig | dict | str, neuron_config=None
    ) -> "Step3p5Config":
        """Build the config from an HF config (any of the three forms).

        Args:
            hf_config: A path to ``config.json``, its dict, or a
                ``PretrainedConfig``.
            neuron_config: The Neuron config of the engine, or None.
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                d = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            d = hf_config.to_dict()
            dtype = getattr(hf_config, "dtype", None)
            if isinstance(dtype, torch.dtype):
                d["torch_dtype"] = dtype
        else:
            d = dict(hf_config)
        return cls(**_parse(d), neuron_config=neuron_config)


def _first(d: dict, *keys, default=None):
    for key in keys:
        if d.get(key) is not None:
            return d[key]
    return default


def _per_layer(value, n: int, default) -> list:
    """Return a list of n entries. Cut the MTP entries from a long list."""
    if value is None:
        return [default] * n
    if not isinstance(value, (list, tuple)):
        return [value] * n
    if len(value) < n:
        raise ValueError(
            f"A per-layer config list has {len(value)} entries, but the model "
            f"has {n} layers. Use the original checkpoint config.json."
        )
    return list(value[:n])


def _moe_layers(d: dict, n: int) -> list[int]:
    mlp_types = d.get("mlp_layer_types")
    if mlp_types:
        return [i for i, t in enumerate(mlp_types[:n]) if t == "sparse"]
    enum = d.get("moe_layers_enum")
    if enum is None:
        return list(range(3, n))
    items = enum.split(",") if isinstance(enum, str) else enum
    return sorted(int(i) for i in items if str(i).strip() and int(i) < n)


def _rope_fields(d: dict, n: int, layer_types: list[str]) -> dict:
    """Read the per-layer RoPE theta, rotary factor, and scaling."""
    rope_params = d.get("rope_parameters") or {}
    typed = isinstance(rope_params.get(FULL_ATTENTION), dict)
    if typed and not isinstance(d.get("rope_theta"), list):
        # transformers Step3p7TextConfig: one RoPE dict for each layer type.
        thetas = [rope_params[t]["rope_theta"] for t in layer_types]
        factors = [
            rope_params[t].get("partial_rotary_factor", 1.0) for t in layer_types
        ]
        full = dict(rope_params[FULL_ATTENTION])
        scaling = full if full.get("rope_type", "default") != "default" else None
    else:
        thetas = _per_layer(d.get("rope_theta"), n, 10000.0)
        factors = _per_layer(d.get("partial_rotary_factors"), n, 1.0)
        scaling = d.get("rope_scaling")
        if scaling is None and rope_params.get("rope_type") not in (None, "default"):
            # vLLM moves rope_scaling into rope_parameters.
            scaling = dict(rope_params)
    return {
        "rope_thetas": [float(t) for t in thetas],
        "partial_rotary_factors": [float(f) for f in factors],
        "rope_scaling": scaling,
    }


def _parse(d: dict) -> dict:
    n = int(d["num_hidden_layers"])
    layer_types = _per_layer(d.get("layer_types"), n, FULL_ATTENTION)
    other = d.get("attention_other_setting") or {}
    out = {
        "vocab_size": d["vocab_size"],
        "hidden_size": d["hidden_size"],
        "intermediate_size": d["intermediate_size"],
        "num_hidden_layers": n,
        "num_attention_heads": d["num_attention_heads"],
        "num_sliding_attention_heads": _first(
            d,
            "num_sliding_attention_heads",
            default=other.get("num_attention_heads", d["num_attention_heads"]),
        ),
        "num_key_value_heads": _first(
            d, "num_attention_groups", "num_key_value_heads", default=8
        ),
        "head_dim": _first(d, "head_dim", default=128),
        "max_position_embeddings": _first(
            d, "max_position_embeddings", "max_seq_len", default=262144
        ),
        "rms_norm_eps": _first(d, "rms_norm_eps", default=1e-5),
        "sliding_window": _first(d, "sliding_window", default=512),
        "tie_word_embeddings": bool(d.get("tie_word_embeddings", False)),
        "layer_types": layer_types,
        "swiglu_limits": [
            float(x or 0.0) for x in _per_layer(d.get("swiglu_limits"), n, 0.0)
        ],
        "swiglu_limits_shared": [
            float(x or 0.0) for x in _per_layer(d.get("swiglu_limits_shared"), n, 0.0)
        ],
        "moe_layers": _moe_layers(d, n),
        "yarn_only_types": list(d.get("yarn_only_types") or [FULL_ATTENTION]),
        "num_experts": _first(d, "moe_num_experts", "n_routed_experts", default=288),
        "num_experts_per_tok": _first(d, "moe_top_k", "num_experts_per_tok", default=8),
        "moe_intermediate_size": d["moe_intermediate_size"],
        "share_expert_dim": _first(d, "share_expert_dim", default=1280),
        "moe_router_scaling_factor": float(
            _first(d, "moe_router_scaling_factor", default=1.0)
        ),
    }
    out.update(_rope_fields(d, n, layer_types))
    dtype = d.get("torch_dtype") or d.get("dtype") or torch.bfloat16
    out["torch_dtype"] = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    return out
