# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MiniCPM model configuration.

MiniCPM is a dense Llama-style decoder with three extra scale factors:

- ``scale_emb`` multiplies the token embeddings.
- ``scale_depth / sqrt(num_hidden_layers)`` multiplies each residual branch.
- ``hidden_size / dim_model_base`` divides the final hidden states before the
  LM head.

The defaults are the values of openbmb/MiniCPM-2B-sft-bf16.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class MiniCPMConfig:
    # Architecture parameters
    vocab_size: int = 122753
    hidden_size: int = 2304
    intermediate_size: int = 5760
    num_hidden_layers: int = 40
    num_attention_heads: int = 36
    num_key_value_heads: int = 36
    head_dim: int | None = None
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # MiniCPM scale factors
    scale_emb: float = 12.0
    dim_model_base: int = 256
    scale_depth: float = 1.4

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        # The HF config has no head_dim. HF MiniCPM uses hidden_size // heads.
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def residual_scale(self) -> float:
        """Return the multiplier of each residual branch."""
        return self.scale_depth / (self.num_hidden_layers**0.5)

    @property
    def logit_divisor(self) -> float:
        """Return the divisor of the final hidden states before the LM head."""
        return self.hidden_size / self.dim_model_base

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None
    ) -> "MiniCPMConfig":
        """Build the config from an HF config, a config dict or a config.json path.

        Example:
            >>> cfg = MiniCPMConfig.from_configs("/path/to/config.json")
            >>> cfg.head_dim
            64
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            # transformers >= 5 writes the dtype under "dtype" and can leave
            # "torch_dtype" as None. Read the attribute, which has the value.
            for attr in ("torch_dtype", "dtype"):
                value = getattr(hf_config, attr, None)
                if value is not None:
                    config_dict["torch_dtype"] = value
                    break
        else:
            config_dict = dict(hf_config)

        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and v is not None and k != "neuron_config"
        }

        if isinstance(filtered_dict.get("torch_dtype"), str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
