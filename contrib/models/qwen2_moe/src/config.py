# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qwen2-MoE Config
================

<-- MODEL-SPECIFIC: All fields in this config are Qwen2-MoE-specific.
Qwen1.5-MoE-A2.7B: 24 layers, 16 Q heads / 16 KV heads, head_dim=128,
hidden=2048, 60 routed experts (top-4) and one gated shared expert.
Key differences from Qwen3:
  - Q, K and V projections have a bias. There is no QK-norm.
  - Each decoder layer has a sparse MoE block with a shared expert.
  - The shared expert output is scaled by sigmoid(shared_expert_gate(x)).
  - The router does a softmax over all experts, then a top-k. It does not
    normalize the top-k values (norm_topk_prob=False).
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class Qwen2MoeConfig:
    # <-- MODEL-SPECIFIC: Qwen1.5-MoE-A2.7B architecture parameters
    vocab_size: int = 151936
    hidden_size: int = 2048
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int | None = None
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: MoE parameters
    num_experts: int = 60
    num_experts_per_tok: int = 4
    moe_intermediate_size: int = 1408
    shared_expert_intermediate_size: int = 5632
    norm_topk_prob: bool = False
    decoder_sparse_step: int = 1
    mlp_only_layers: list[int] = field(default_factory=list)
    use_sliding_window: bool = False

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.mlp_only_layers is None:
            self.mlp_only_layers = []

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "Qwen2MoeConfig":
        """Build the config from an HF config and the Neuron config.

        Args:
            hf_config: A transformers config, a ``config.json`` dict, or the
                path of a ``config.json`` file.
            neuron_config: The Neuron config of the engine, or None.

        Returns:
            The model config. HF fields that the model does not use are dropped.

        Example:
            >>> cfg = Qwen2MoeConfig.from_configs({"hidden_size": 2048})
            >>> cfg.head_dim
            128
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            # transformers 5 names the field ``dtype``. Keep the torch dtype.
            dtype = getattr(hf_config, "dtype", None)
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)
        if "torch_dtype" not in config_dict and "dtype" in config_dict:
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if isinstance(filtered_dict.get("torch_dtype"), str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
