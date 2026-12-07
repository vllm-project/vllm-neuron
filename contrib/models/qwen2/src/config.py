# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qwen2 Config
============

<-- MODEL-SPECIFIC: All fields in this config are Qwen2-specific.
Qwen2-7B-Instruct: 28 layers, 28 Q heads / 4 KV heads, head_dim=128, hidden=3584.
Differences from Qwen3:
  - Q, K and V projections have a bias. O projection and MLP have no bias.
  - No per-head QK-norm.
  - Standard RoPE (rotate_half), rope_theta = 1_000_000.
  - tie_word_embeddings = False.
  - No sliding window (use_sliding_window=False).
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

# The RoPE types that the implementation has. Qwen2RotaryEmbedding in
# model.py computes the plain (unscaled) RoPE tables only.
SUPPORTED_ROPE_TYPES = ("default",)


@dataclass
class Qwen2Config:
    # <-- MODEL-SPECIFIC: Qwen2-7B architecture parameters
    vocab_size: int = 152064
    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    head_dim: int | None = None
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    use_sliding_window: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def rope_type(self) -> str:
        """The RoPE type: ``default`` unless ``rope_scaling`` names another."""
        scaling = self.rope_scaling or {}
        return scaling.get("rope_type", scaling.get("type", "default"))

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

        # transformers >= 5 writes "dtype" instead of "torch_dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = hoist_rope_parameters(config_dict, SUPPORTED_ROPE_TYPES)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {
            k: v for k, v in config_dict.items() if k in field_names and v is not None
        }

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
