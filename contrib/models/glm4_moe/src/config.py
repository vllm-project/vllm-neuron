# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GLM-4.5 MoE Config
==================

<-- MODEL-SPECIFIC: All fields in this config are GLM-4.5 MoE specific.
Reference model: zai-org/GLM-4.5-Air.
  - 46 decoder layers. Layer 0 is dense. Layers 1..45 are MoE.
  - 96 Q heads / 8 KV heads, head_dim=128, hidden=4096.
  - QKV bias, no O-proj bias, no QK-norm.
  - Partial RoPE: the first half of each head (64 channels) rotates.
  - 128 routed experts, top-8, sigmoid router with a selection bias,
    1 shared expert.
  - The checkpoint also holds one multi-token prediction (MTP) layer
    (index 46). The model does not build or load it.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class Glm4MoeConfig:
    # <-- MODEL-SPECIFIC: GLM-4.5-Air architecture parameters
    vocab_size: int = 151552
    hidden_size: int = 4096
    intermediate_size: int = 10944
    moe_intermediate_size: int = 1408
    num_hidden_layers: int = 46
    num_attention_heads: int = 96
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 131072
    partial_rotary_factor: float = 0.5
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1_000_000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = True
    use_qk_norm: bool = False
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    n_shared_experts: int = 1
    first_k_dense_replace: int = 1
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    n_group: int = 1
    topk_group: int = 1
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def rotary_dim(self) -> int:
        """Number of channels in each head that RoPE rotates."""
        return int(self.head_dim * self.partial_rotary_factor)

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from a transformers config, a dict or a JSON path.

        Example::

            >>> cfg = Glm4MoeConfig.from_configs({"num_hidden_layers": 2}, None)
            >>> cfg.num_hidden_layers, cfg.rotary_dim
            (2, 64)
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

        # transformers >= 5 can keep partial_rotary_factor in rope_parameters.
        rope_parameters = config_dict.get("rope_parameters")
        if (
            isinstance(rope_parameters, dict)
            and "partial_rotary_factor" in rope_parameters
        ):
            config_dict.setdefault(
                "partial_rotary_factor", rope_parameters["partial_rotary_factor"]
            )
        config_dict = hoist_rope_parameters(config_dict)
        if "torch_dtype" not in config_dict and config_dict.get("dtype") is not None:
            config_dict["torch_dtype"] = config_dict["dtype"]

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
