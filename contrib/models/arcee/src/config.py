# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Arcee Config
============

<-- MODEL-SPECIFIC: All fields in this config are Arcee-specific.

Arcee (for example AFM-4.5B) is a Llama-style decoder with two differences:

- The MLP has no gate projection. It computes ``down(relu(up(x)) ** 2)``.
- RoPE uses YaRN scaling (``rope_scaling["rope_type"] == "yarn"``).

A transformers 5 config keeps the RoPE settings under ``rope_parameters``.
``hoist_rope_parameters`` of ``vllm_neuron.model.config_utils`` moves them to
the ``rope_theta`` and ``rope_scaling`` fields before the dataclass filters the
dict.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

SUPPORTED_ROPE_TYPES = ("default", "yarn")


@dataclass
class ArceeConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (AFM-4.5B defaults)
    vocab_size: int = 128005
    hidden_size: int = 2560
    intermediate_size: int = 18432
    num_hidden_layers: int = 36
    num_attention_heads: int = 20
    num_key_value_heads: int = 4
    head_dim: int | None = 128
    max_position_embeddings: int = 65536
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    hidden_act: str = "relu2"
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def rope_type(self) -> str:
        if not self.rope_scaling:
            return "default"
        return self.rope_scaling.get(
            "rope_type", self.rope_scaling.get("type", "default")
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if hasattr(hf_config, "torch_dtype") and hf_config.torch_dtype is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        config_dict = hoist_rope_parameters(config_dict, SUPPORTED_ROPE_TYPES)
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]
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
