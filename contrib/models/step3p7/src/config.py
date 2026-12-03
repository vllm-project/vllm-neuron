# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Step-3.7-Flash text config.

<-- MODEL-SPECIFIC: every field in this file is specific to Step-3.7-Flash.

The checkpoint ``config.json`` has a top-level multimodal config (model type
``step3p7``) with a ``vision_config`` and a ``text_config``. This folder serves
the text decoder only, so the config reads the ``text_config`` part.

The text config can come in three forms, and the parser accepts all of them:

* the raw ``config.json`` (a path or a dict),
* the config class of the checkpoint's remote code (``--trust-remote-code``),
  which keeps the raw field names (``num_attention_groups``,
  ``moe_num_experts``, ``moe_top_k``, ``moe_layers_enum``, a per-layer
  ``rope_theta`` list),
* the transformers ``Step3p7TextConfig`` (renamed fields, one RoPE dict for
  each layer type).

The raw per-layer lists have 48 entries: 45 decoder layers and 3 multi-token
prediction (MTP) layers. The config keeps the first 45 entries.
"""

import json
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_neuron.model.neuron_config import NeuronConfig

FULL_ATTENTION = "full_attention"
SLIDING_ATTENTION = "sliding_attention"


@dataclass
class Step3p7Config:
    # <-- MODEL-SPECIFIC: architecture parameters
    vocab_size: int = 128896
    hidden_size: int = 4096
    intermediate_size: int = 11264
    num_hidden_layers: int = 45
    num_attention_heads: int = 64
    num_sliding_attention_heads: int = 96
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    sliding_window: int = 512
    query_pre_attn_scalar: float = 128.0
    layer_types: list[str] = field(default_factory=list)
    mlp_layer_types: list[str] = field(default_factory=list)
    n_routed_experts: int = 288
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 1280
    share_expert_dim: int = 1280
    moe_router_scaling_factor: float = 3.0
    swiglu_limits: list[float] = field(default_factory=list)
    swiglu_limits_shared: list[float] = field(default_factory=list)
    # Per layer type: rope_type, rope_theta, partial_rotary_factor and the
    # llama3 scaling values.
    rope_parameters: dict[str, dict[str, Any]] = field(default_factory=dict)
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Fields that the factory checks. The model implements the published
    # values only.
    use_head_wise_attn_gate: bool = True
    use_moe_router_bias: bool = True
    moe_router_activation: str = "sigmoid"
    sink: bool = False
    zero_centered: bool = True
    use_qk_norm: bool = True
    quantization_config: dict | None = None

    neuron_config: NeuronConfig | None = None

    def num_heads_for_layer(self, layer_idx: int) -> int:
        if self.layer_types[layer_idx] == SLIDING_ATTENTION:
            return self.num_sliding_attention_heads
        return self.num_attention_heads

    def is_sliding(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == SLIDING_ATTENTION

    def is_moe(self, layer_idx: int) -> bool:
        return self.mlp_layer_types[layer_idx] == "sparse"

    def rotary_dim(self, layer_type: str) -> int:
        """Return the number of head dims that RoPE rotates in a layer type.

        Example:
            >>> cfg.rotary_dim("full_attention")
            64
        """
        factor = self.rope_parameters[layer_type].get("partial_rotary_factor", 1.0)
        return int(self.head_dim * factor)

    @classmethod
    def from_configs(
        cls, hf_config: Any, neuron_config: NeuronConfig | None = None
    ) -> "Step3p7Config":
        """Build the config from an HF config in any of the three forms.

        Args:
            hf_config: A path to ``config.json``, its dict, or a
                ``PretrainedConfig`` (top level or text config).
            neuron_config: The Neuron config of the engine, or None.

        Example:
            >>> cfg = Step3p7Config.from_configs("/path/to/config.json")
            >>> cfg.num_sliding_attention_heads
            96
        """
        text = _text_config_dict(hf_config)
        dtype = text.get("torch_dtype") or text.get("dtype") or torch.bfloat16
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        return cls(
            **_parse_text_dict(text), torch_dtype=dtype, neuron_config=neuron_config
        )


def _text_config_dict(hf_config: Any) -> dict:
    """Return the text config as a plain dict."""
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            hf_config = json.load(f)
    if isinstance(hf_config, dict):
        return dict(hf_config.get("text_config", hf_config))
    text = getattr(hf_config, "text_config", None) or hf_config
    out = text.to_dict()
    # A heterogeneous transformers config leaves the per-layer attributes out
    # of to_dict(). The global value of each one is in the instance dict.
    for name, value in vars(text).items():
        if not name.startswith("_") and name not in out:
            out[name] = value
    for name in ("torch_dtype", "dtype"):
        value = out.get(name) or getattr(hf_config, name, None)
        if value is not None:
            out[name] = value
    if getattr(hf_config, "quantization_config", None) is not None:
        out["quantization_config"] = hf_config.quantization_config
    return out


def _first(d: dict, *names, default=None):
    for name in names:
        if d.get(name) is not None:
            return d[name]
    return default


def _parse_text_dict(d: dict) -> dict:
    n_layers = d["num_hidden_layers"]
    num_heads = d["num_attention_heads"]
    layer_types = list(d["layer_types"])[:n_layers]
    return {
        "vocab_size": d["vocab_size"],
        "hidden_size": d["hidden_size"],
        "intermediate_size": d["intermediate_size"],
        "num_hidden_layers": n_layers,
        "num_attention_heads": num_heads,
        "num_sliding_attention_heads": _sliding_heads(d, num_heads),
        "num_key_value_heads": _first(d, "num_key_value_heads", "num_attention_groups"),
        "head_dim": _first(d, "head_dim", default=d["hidden_size"] // num_heads),
        "rms_norm_eps": _first(d, "rms_norm_eps", default=1e-5),
        "sliding_window": d["sliding_window"],
        "query_pre_attn_scalar": _first(
            d, "query_pre_attn_scalar", "head_dim", default=128
        ),
        "layer_types": layer_types,
        "mlp_layer_types": _mlp_layer_types(d, n_layers),
        "n_routed_experts": _first(d, "n_routed_experts", "moe_num_experts"),
        "num_experts_per_tok": _first(d, "num_experts_per_tok", "moe_top_k"),
        "moe_intermediate_size": d["moe_intermediate_size"],
        "share_expert_dim": _first(d, "share_expert_dim", "share_expert_dims"),
        "moe_router_scaling_factor": _first(
            d, "moe_router_scaling_factor", default=1.0
        ),
        "swiglu_limits": _limits(d.get("swiglu_limits"), n_layers),
        "swiglu_limits_shared": _limits(d.get("swiglu_limits_shared"), n_layers),
        "rope_parameters": _rope_parameters(d, layer_types),
        "tie_word_embeddings": bool(d.get("tie_word_embeddings") or False),
        "use_head_wise_attn_gate": bool(
            _first(d, "use_head_wise_attn_gate", default=True)
        ),
        "use_moe_router_bias": bool(_first(d, "use_moe_router_bias", default=True)),
        "moe_router_activation": str(
            _first(d, "moe_router_activation", default="sigmoid")
        ),
        "sink": bool(d.get("sink") or False),
        "zero_centered": bool(_first(d, "zero_centered", default=True)),
        "use_qk_norm": bool(_first(d, "use_qk_norm", default=True)),
        "quantization_config": d.get("quantization_config"),
    }


def _sliding_heads(d: dict, num_heads: int) -> int:
    if d.get("num_sliding_attention_heads"):
        return d["num_sliding_attention_heads"]
    other = d.get("attention_other_setting") or {}
    return other.get("num_attention_heads", num_heads)


def _mlp_layer_types(d: dict, n_layers: int) -> list[str]:
    if d.get("mlp_layer_types"):
        return list(d["mlp_layer_types"])[:n_layers]
    enum = d.get("moe_layers_enum")
    if enum is None:
        return ["sparse"] * n_layers
    if isinstance(enum, str):
        enum = [int(i) for i in enum.split(",") if i.strip()]
    sparse = {int(i) for i in enum}
    return ["sparse" if i in sparse else "dense" for i in range(n_layers)]


def _limits(values, n_layers: int) -> list[float]:
    if not values:
        return [0.0] * n_layers
    return [float(v or 0.0) for v in list(values)[:n_layers]]


def _rope_parameters(d: dict, layer_types: list[str]) -> dict:
    """Return the RoPE parameters of each layer type.

    The raw form has a per-layer ``rope_theta`` list, a per-layer
    ``partial_rotary_factors`` list, one ``rope_scaling`` dict and the layer
    types that it covers (``yarn_only_types``). The transformers form has one
    dict for each layer type in ``rope_parameters``. When transformers 5 loads
    the remote config class of the checkpoint, it moves ``rope_scaling`` into
    a single flat ``rope_parameters`` dict (with the ``rope_theta`` list in
    it) and keeps the raw lists, so a flat dict counts as the scaling of the
    raw form.
    """
    params = d.get("rope_parameters")
    per_type = params if isinstance(params, dict) and FULL_ATTENTION in params else {}
    has_raw = d.get("rope_theta") is not None and (
        isinstance(d.get("rope_theta"), list)
        or d.get("rope_scaling")
        or d.get("yarn_only_types")
    )
    if per_type and not has_raw:
        return {k: dict(v) for k, v in per_type.items() if v is not None}
    thetas = d.get("rope_theta")
    factors = d.get("partial_rotary_factors")
    scaling = d.get("rope_scaling")
    if not scaling and isinstance(params, dict) and not per_type:
        scaling = {
            k: v
            for k, v in params.items()
            if k not in ("rope_theta", "partial_rotary_factor")
        }
    scaling = dict(scaling or {})
    if scaling.get("rope_type", scaling.get("type", "default")) == "default":
        scaling = {}
    scaled_types = d.get("yarn_only_types") or list(set(layer_types))
    out: dict[str, dict[str, Any]] = {}
    for i, layer_type in enumerate(layer_types):
        if layer_type in out:
            continue
        known = per_type.get(layer_type) or {}
        theta = thetas[i] if isinstance(thetas, list) else thetas
        if theta is None:
            theta = known["rope_theta"]
        if factors:
            factor = factors[i]
        else:
            factor = known.get("partial_rotary_factor", 1.0)
        entry = {
            "rope_type": "default",
            "rope_theta": float(theta),
            "partial_rotary_factor": float(factor),
        }
        if scaling and layer_type in scaled_types:
            entry.update(scaling)
            entry["rope_type"] = scaling.get("rope_type", scaling.get("type"))
        out[layer_type] = entry
    return out
