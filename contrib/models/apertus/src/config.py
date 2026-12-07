# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Apertus Config
==============

<-- MODEL-SPECIFIC: All fields in this config are Apertus-specific.
Apertus-8B: 32 layers, 32 Q heads / 8 KV heads, head_dim=128, hidden=4096.
Differences from Llama:
  - The MLP has no gate projection. It uses the xIELU activation with
    learned per-layer scalars (down(xielu(up(x)))).
  - Per-head QK-norm (q_norm / k_norm on head_dim) before RoPE.
  - The layer norms have the names attention_layernorm and feedforward_layernorm.
  - Llama3 RoPE scaling, rope_theta = 12_000_000.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

SUPPORTED_ROPE_TYPES = ("default", "llama3")


@dataclass
class ApertusConfig:
    # <-- MODEL-SPECIFIC: Apertus-8B architecture parameters
    vocab_size: int = 131072
    hidden_size: int = 4096
    intermediate_size: int = 21504
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 65536
    rms_norm_eps: float = 1e-5
    rope_theta: float = 12_000_000.0
    rope_scaling: dict | None = None
    hidden_act: str = "xielu"
    qk_norm: bool = True
    post_norm: bool = False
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
        """Return the RoPE type of the config (``"default"`` without scaling).

        Example::

            >>> ApertusConfig(rope_scaling={"rope_type": "llama3"}).rope_type
            'llama3'
        """
        scaling = self.rope_scaling or {}
        return scaling.get("rope_type", scaling.get("type", "default"))

    @property
    def rope_parameters(self) -> dict:
        """Return the RoPE settings in the transformers v5 layout.

        ``ApertusRotaryEmbedding`` reads this layout.

        Example::

            >>> ApertusConfig().rope_parameters["rope_theta"]
            12000000.0
        """
        params = dict(self.rope_scaling or {})
        params.pop("type", None)
        params.setdefault("rope_type", "default")
        params["rope_theta"] = self.rope_theta
        return params

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from an HF config, a ``config.json`` path or a dict.

        Example::

            >>> ApertusConfig.from_configs({"hidden_size": 1024}).head_dim
            32
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            dtype = getattr(hf_config, "dtype", None) or getattr(
                hf_config, "torch_dtype", None
            )
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)

        # transformers >= 5 writes "dtype". Older versions write "torch_dtype".
        if config_dict.get("torch_dtype") is None and "dtype" in config_dict:
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = hoist_rope_parameters(config_dict, SUPPORTED_ROPE_TYPES)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)
        elif isinstance(filtered_dict["torch_dtype"], str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
