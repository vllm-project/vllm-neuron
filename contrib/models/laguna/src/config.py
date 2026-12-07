# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Laguna Config
=============

<-- MODEL-SPECIFIC: All fields in this config are Laguna-specific.
Laguna-M.1: 70 layers, 64 Q heads / 8 KV heads, head_dim=128, hidden=4096.
The first 3 layers use a dense MLP. The other 67 layers use a sigmoid-routed
MoE with 256 experts, top-16 routing and one shared expert.
Differences from Qwen3:
  - A softplus output gate (g_proj) multiplies the attention output.
  - YaRN RoPE. The cos/sin values include the YaRN attention factor.
  - The RoPE settings are keyed by layer type ("full_attention").
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

_ROPE_KEYS = (
    "rope_theta",
    "rope_type",
    "factor",
    "original_max_position_embeddings",
    "beta_fast",
    "beta_slow",
    "attention_factor",
    "mscale",
    "mscale_all_dim",
    "partial_rotary_factor",
    "truncate",
)


def full_attention_rope_parameters(config_dict: dict) -> dict:
    """Return the RoPE settings of the ``full_attention`` layers.

    Laguna keys ``rope_parameters`` by layer type. A flat ``rope_parameters``
    dict is also accepted.

    Example:
        >>> full_attention_rope_parameters(
        ...     {"rope_parameters": {"full_attention": {"rope_type": "yarn"}}}
        ... )
        {'rope_type': 'yarn'}
    """
    rope_parameters = config_dict.get("rope_parameters")
    if not isinstance(rope_parameters, dict):
        return {}
    params = rope_parameters.get("full_attention", rope_parameters)
    return dict(params) if isinstance(params, dict) else {}


def _flatten_rope_parameters(config_dict: dict) -> dict:
    """Copy the full-attention RoPE settings to top-level keys.

    Existing top-level keys win.
    """
    params = full_attention_rope_parameters(config_dict)
    out = dict(config_dict)
    for key in _ROPE_KEYS:
        if key in params and params[key] is not None:
            out.setdefault(key, params[key])
    return out


@dataclass
class LagunaConfig:
    # <-- MODEL-SPECIFIC: Laguna-M.1 architecture parameters
    vocab_size: int = 100352
    hidden_size: int = 4096
    intermediate_size: int = 16384
    num_hidden_layers: int = 70
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Attention output gate: "per-element" (g_proj output = heads * head_dim)
    # or "per-head" (g_proj output = heads). The value True means "per-head",
    # as in the transformers LagunaConfig.
    gating: bool | str = True
    layer_types: list[str] | None = None
    num_attention_heads_per_layer: list[int] | None = None

    # RoPE (flattened from rope_parameters["full_attention"])
    rope_theta: float = 500000.0
    rope_type: str = "default"
    factor: float | None = None
    original_max_position_embeddings: int | None = None
    beta_fast: float | None = None
    beta_slow: float | None = None
    attention_factor: float | None = None
    mscale: float | None = None
    mscale_all_dim: float | None = None
    partial_rotary_factor: float = 1.0
    truncate: bool = True

    # MoE
    mlp_layer_types: list[str] | None = None
    num_experts: int = 256
    num_experts_per_tok: int = 16
    moe_intermediate_size: int = 1024
    shared_expert_intermediate_size: int = 1024
    moe_routed_scaling_factor: float = 1.0
    moe_apply_router_weight_on_input: bool = False
    moe_router_logit_softcapping: float = 0.0

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["dense"] + ["sparse"] * (self.num_hidden_layers - 1)
        if self.num_attention_heads_per_layer is None:
            self.num_attention_heads_per_layer = [
                self.num_attention_heads
            ] * self.num_hidden_layers
        if self.partial_rotary_factor is None:
            self.partial_rotary_factor = 1.0
        if self.truncate is None:
            self.truncate = True
        if self.moe_router_logit_softcapping is None:
            self.moe_router_logit_softcapping = 0.0

    @property
    def gate_per_head(self) -> bool:
        """True when g_proj gives one gate per head (``gating`` True or "per-head")."""
        return self.gating is True or self.gating == "per-head"

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from an HF config (object, dict or config.json path).

        Example:
            >>> cfg = LagunaConfig.from_configs({"hidden_size": 256, "head_dim": 64})
            >>> cfg.hidden_size
            256
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            dtype = getattr(hf_config, "torch_dtype", None) or getattr(
                hf_config, "dtype", None
            )
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)

        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = _flatten_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
