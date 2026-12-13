# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
LFM2-MoE Config
===============

All fields in this config are LFM2-MoE-specific. LFM2-8B-A1B has 24 layers.
18 layers use a gated short convolution (ShortConv) mixer and 6 layers use GQA
attention. Layers 0 and 1 have a dense SwiGLU FFN. The other layers have a
sparse MoE FFN with 32 experts and top-4 routing.

Differences from a Qwen3-style decoder:
  - Hybrid mixer stack (``layer_types``). A conv layer keeps the last
    ``conv_L_cache - 1`` ``B * x`` values as state.
  - Sigmoid router with a routing-only expert bias (``use_expert_bias``).
  - The final norm is ``model.embedding_norm``.
  - Tied embeddings (no ``lm_head.weight`` in the checkpoint).
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

_DEFAULT_LAYER_TYPES = [
    "full_attention" if i in (2, 6, 10, 14, 18, 21) else "conv" for i in range(24)
]


@dataclass
class Lfm2MoeConfig:
    # LFM2-8B-A1B architecture parameters
    vocab_size: int = 65536
    hidden_size: int = 2048
    intermediate_size: int = 7168
    moe_intermediate_size: int = 1792
    num_hidden_layers: int = 24
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 128000
    norm_eps: float = 1e-5
    rope_theta: float = 1_000_000.0
    rope_scaling: dict | None = None
    conv_L_cache: int = 3
    conv_bias: bool = False
    layer_types: list[str] = field(default_factory=lambda: list(_DEFAULT_LAYER_TYPES))
    num_dense_layers: int = 2
    num_experts: int = 32
    num_experts_per_tok: int = 4
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    use_expert_bias: bool = True
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    def is_attention_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "full_attention"

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx >= self.num_dense_layers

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

        # The checkpoint config names the dtype "dtype". Older configs use
        # "torch_dtype".
        if "torch_dtype" not in config_dict and config_dict.get("dtype") is not None:
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
