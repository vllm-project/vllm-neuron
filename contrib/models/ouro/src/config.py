# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Ouro Config
===========

<-- MODEL-SPECIFIC: All fields in this config are Ouro-specific.
Ouro-1.4B: 24 physical layers, 16 Q heads / 16 KV heads, head_dim=128,
hidden=2048. Key differences from Qwen3:
  - The model runs the same layer stack ``total_ut_steps`` times (a looped,
    "universal transformer" stack). Each step has its own KV cache.
  - Each decoder layer has four RMSNorms (a sandwich norm around attention
    and around the MLP).
  - An early-exit gate selects one of the step outputs for each token.
  - No QK-norm. Standard RoPE, rope_theta = 1_000_000.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class OuroConfig:
    # <-- MODEL-SPECIFIC: Ouro-1.4B architecture parameters
    vocab_size: int = 49152
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int | None = 128
    max_position_embeddings: int = 65536
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    hidden_act: str = "silu"
    # Number of passes over the layer stack.
    total_ut_steps: int = 4
    # Cumulative exit probability that selects the exit step of a token.
    # None selects the last step.
    early_exit_threshold: float | None = 1.0
    # A fixed exit step. When set, it overrides early_exit_threshold.
    early_exit_step: int | None = None

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ) -> "OuroConfig":
        """Build an ``OuroConfig`` from a HF config and a ``NeuronConfig``.

        Example:
            >>> cfg = OuroConfig.from_configs({"hidden_size": 2048})
            >>> cfg.total_ut_steps
            4
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if hasattr(hf_config, "torch_dtype") and hf_config.torch_dtype is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        config_dict = hoist_rope_parameters(config_dict)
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
