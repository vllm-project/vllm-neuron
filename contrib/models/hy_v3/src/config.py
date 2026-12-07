# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
HY-V3 config
============

<-- MODEL-SPECIFIC: All fields in this config are HY-V3-specific.
Hy3-preview-Base: 80 layers, 64 Q heads / 8 KV heads, head_dim=128, hidden=4096.
Layer 0 has a dense MLP. Layers 1-79 have a MoE block with 192 routed experts
(top-8, sigmoid router with an expert bias) and 1 shared expert.
The checkpoint also holds one multi-token prediction layer. The model in this
folder does not build it.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class HYV3Config:
    # <-- MODEL-SPECIFIC: Hy3-preview-Base architecture parameters
    vocab_size: int = 120832
    hidden_size: int = 4096
    intermediate_size: int = 13312
    moe_intermediate_size: int = 1536
    num_hidden_layers: int = 80
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-5
    rope_theta: float = 11158840.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: MoE parameters
    num_experts: int = 192
    num_experts_per_tok: int = 8
    num_shared_experts: int = 1
    router_scaling_factor: float = 2.826
    route_norm: bool = True
    moe_router_use_sigmoid: bool = True
    moe_router_enable_expert_bias: bool = True
    first_k_dense_replace: int = 1
    mlp_layer_types: list[str] | None = None

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.mlp_layer_types is None:
            self.mlp_layer_types = [
                "dense" if i < self.first_k_dense_replace else "sparse"
                for i in range(self.num_hidden_layers)
            ]
        if len(self.mlp_layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"mlp_layer_types has {len(self.mlp_layer_types)} entries, but "
                f"num_hidden_layers is {self.num_hidden_layers}. Give one entry "
                "for each decoder layer."
            )

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Return True when decoder layer ``layer_idx`` has a MoE block.

        Example:
            >>> HYV3Config().is_moe_layer(0)
            False
            >>> HYV3Config().is_moe_layer(1)
            True
        """
        return self.mlp_layer_types[layer_idx] == "sparse"

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build an ``HYV3Config`` from an HF config and a ``NeuronConfig``.

        ``hf_config`` can be a ``PretrainedConfig``, a dict, or a path to a
        ``config.json`` file.

        Example:
            >>> cfg = HYV3Config.from_configs({"num_hidden_layers": 2})
            >>> cfg.mlp_layer_types
            ['dense', 'sparse']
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

        # transformers >= 5 writes the dtype as "dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        # The HF config class calls the routed expert count num_local_experts.
        if "num_experts" not in config_dict and "num_local_experts" in config_dict:
            config_dict["num_experts"] = config_dict["num_local_experts"]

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
