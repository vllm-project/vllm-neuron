# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Solar-Open Config
=================

<-- MODEL-SPECIFIC: All fields in this config are Solar-Open-specific.

Solar-Open is a decoder-only MoE model. Each layer has GQA attention with YaRN
RoPE and a MoE block. The MoE block has sigmoid routing with a selection bias,
routed experts, and one shared expert.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

SUPPORTED_ROPE_TYPES = ("default", "yarn")


@dataclass
class SolarOpenConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 196608
    hidden_size: int = 4096
    num_hidden_layers: int = 48
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int | None = 128
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    partial_rotary_factor: float = 1.0
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: MoE parameters
    moe_intermediate_size: int = 1280
    n_routed_experts: int = 128
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    n_group: int = 1
    topk_group: int = 1
    first_k_dense_replace: int = 0

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        self.rope_scaling = _normalize_rope_scaling(self.rope_scaling)

    @property
    def rope_type(self) -> str:
        """Return the RoPE type. The value is "default" when no scaling exists."""
        if self.rope_scaling is None:
            return "default"
        return self.rope_scaling["rope_type"]

    @property
    def shared_intermediate_size(self) -> int:
        """Return the intermediate size of the fused shared expert."""
        return self.moe_intermediate_size * self.n_shared_experts

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "SolarOpenConfig":
        """Build the config from an HF config, a dict, or a config.json path.

        Example::

            config = SolarOpenConfig.from_configs("/path/to/config.json")
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            dtype = getattr(hf_config, "dtype", None)
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)

        config_dict = hoist_rope_parameters(config_dict, SUPPORTED_ROPE_TYPES)
        field_names = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" not in filtered and config_dict.get("dtype") is not None:
            filtered["torch_dtype"] = config_dict["dtype"]
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if filtered.get("head_dim") is None:
            filtered.pop("head_dim", None)
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)


def _normalize_rope_scaling(rope_scaling: dict | None) -> dict | None:
    """Return the RoPE scaling dict with the "rope_type" key, or None.

    The checkpoint config.json uses the legacy "type" key. transformers 5 uses
    "rope_type". A "default" type gives None.
    """
    if not rope_scaling:
        return None
    scaling = dict(rope_scaling)
    rope_type = scaling.pop("type", None)
    scaling.setdefault("rope_type", rope_type or "default")
    scaling.pop("rope_theta", None)
    if scaling["rope_type"] == "default":
        return None
    return scaling
