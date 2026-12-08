# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Nemotron Config
===============

<-- MODEL-SPECIFIC: All fields in this config are Nemotron-specific.

Nemotron (for example nvidia/Minitron-8B-Base) differs from Llama in these items:

- LayerNorm1P: a LayerNorm with bias that scales by (1 + weight).
- Partial RoPE: RoPE applies to the first ``partial_rotary_factor * head_dim``
  dimensions of each head only.
- A non-gated MLP with squared ReLU (``relu2``): down(relu(up(x)) ** 2).
- An untied LM head.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class NemotronConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (defaults: Minitron-8B-Base)
    vocab_size: int = 256000
    hidden_size: int = 4096
    intermediate_size: int = 16384
    num_hidden_layers: int = 32
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int | None = 128
    max_position_embeddings: int = 4096
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 0.5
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
    def rotary_dim(self) -> int:
        # Same rule as HF NemotronRotaryEmbedding: int(head_dim * factor).
        return int(self.head_dim * self.partial_rotary_factor)

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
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

        # transformers >= 5 writes "dtype" in place of "torch_dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        # transformers >= 5 keeps partial_rotary_factor in rope_parameters.
        rope_parameters = config_dict.get("rope_parameters")
        if isinstance(rope_parameters, dict):
            if config_dict.get("partial_rotary_factor") is None:
                factor = rope_parameters.get("partial_rotary_factor")
                if factor is not None:
                    config_dict["partial_rotary_factor"] = factor
        config_dict = hoist_rope_parameters(config_dict)

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and (v is not None or k == "head_dim")
        }

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
