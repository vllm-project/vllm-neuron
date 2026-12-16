# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiMo-V2 Config
==============

<-- MODEL-SPECIFIC: All fields in this config are MiMo-V2 specific.

MiMo-V2 (``MiMoV2ForCausalLM``) is a hybrid-attention MoE decoder:
- ``hybrid_layer_pattern``: 0 = full attention, 1 = sliding-window attention.
- ``moe_layer_freq``: 0 = dense MLP, 1 = routed MoE (sigmoid + noaux_tc).
- Q/K head_dim (192) differs from the V head_dim (128).
- Partial RoPE on the first ``int(head_dim * partial_rotary_factor)`` dims.
- Learned attention sinks on the sliding-window layers.

The defaults are the text decoder of XiaomiMiMo/MiMo-V2.5. ``from_configs``
reads every field from the checkpoint config. The vision and audio fields of
the config are not used.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class MiMoV2Config:
    vocab_size: int = 152576
    hidden_size: int = 4096
    intermediate_size: int = 16384
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 48
    num_attention_heads: int = 64
    num_key_value_heads: int = 4
    head_dim: int = 192
    v_head_dim: int = 128
    swa_num_attention_heads: int | None = None
    swa_num_key_value_heads: int | None = None
    swa_head_dim: int | None = None
    swa_v_head_dim: int | None = None
    partial_rotary_factor: float = 0.334
    rope_theta: float = 10000000.0
    swa_rope_theta: float = 10000.0
    sliding_window: int = 128
    hybrid_layer_pattern: list[int] = field(default_factory=list)
    moe_layer_freq: list[int] = field(default_factory=list)
    add_swa_attention_sink_bias: bool = False
    add_full_attention_sink_bias: bool = False
    attention_value_scale: float | None = None
    attention_bias: bool = False
    n_routed_experts: int = 256
    num_experts_per_tok: int = 8
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    routed_scaling_factor: float | None = None
    scoring_func: str = "sigmoid"
    topk_method: str = "noaux_tc"
    layernorm_epsilon: float = 1e-5
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.swa_num_attention_heads is None:
            self.swa_num_attention_heads = self.num_attention_heads
        if self.swa_num_key_value_heads is None:
            self.swa_num_key_value_heads = self.num_key_value_heads
        if self.swa_head_dim is None:
            self.swa_head_dim = self.head_dim
        if self.swa_v_head_dim is None:
            self.swa_v_head_dim = self.v_head_dim
        if not self.hybrid_layer_pattern:
            self.hybrid_layer_pattern = [0] * self.num_hidden_layers
        if not self.moe_layer_freq:
            self.moe_layer_freq = [1] * self.num_hidden_layers
        if self.routed_scaling_factor is None:
            self.routed_scaling_factor = 1.0

    def is_swa_layer(self, layer_idx: int) -> bool:
        """Return True if the layer uses sliding-window attention."""
        return self.hybrid_layer_pattern[layer_idx] == 1

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Return True if the layer uses the routed MoE block."""
        return bool(self.moe_layer_freq[layer_idx])

    def rope_dim(self, layer_idx: int) -> int:
        """Return the number of head dims that RoPE rotates in this layer."""
        head_dim = self.swa_head_dim if self.is_swa_layer(layer_idx) else self.head_dim
        return int(head_dim * self.partial_rotary_factor)

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if getattr(hf_config, "torch_dtype", None) is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        # Newer transformers moves rope_theta (and can move the partial
        # rotary factor) into rope_parameters.
        rope_params = config_dict.get("rope_parameters") or {}
        for key in ("rope_theta", "partial_rotary_factor"):
            if key not in config_dict and key in rope_params:
                config_dict[key] = rope_params[key]
        if "dtype" in config_dict and "torch_dtype" not in config_dict:
            config_dict["torch_dtype"] = config_dict["dtype"]

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if filtered.get("torch_dtype") is None:
            filtered["torch_dtype"] = torch.bfloat16
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
