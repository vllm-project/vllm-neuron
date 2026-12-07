# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
LFM2 Config
===========

<-- MODEL-SPECIFIC: All fields in this config are LFM2-specific.
LFM2-1.2B: 16 layers (10 short-conv layers, 6 attention layers), hidden 2048,
32 Q heads / 8 KV heads, head_dim 64, tied embeddings.

Key differences from Qwen3 (``vllm_neuron/model/qwen3``):
  - The layer stack is hybrid. ``layer_types`` gives "conv" or "full_attention"
    for each layer.
  - A conv layer is a gated depthwise causal convolution (kernel size
    ``conv_L_cache``). It keeps state across forward passes.
  - The MLP width comes from ``intermediate_size`` after an adjustment
    (``block_auto_adjust_ff_dim``, ``block_ffn_dim_multiplier``,
    ``block_multiple_of``).
  - The norm epsilon is ``norm_eps``.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

CONV_LAYER = "conv"
ATTENTION_LAYER = "full_attention"


def effective_intermediate_size(
    intermediate_size: int,
    block_auto_adjust_ff_dim: bool,
    block_ffn_dim_multiplier: float | None,
    block_multiple_of: int,
) -> int:
    """Return the MLP width that the HF ``Lfm2MLP`` builds.

    Example:
        >>> effective_intermediate_size(12288, True, 1.0, 256)
        8192
    """
    size = intermediate_size
    if block_auto_adjust_ff_dim:
        size = int(2 * size / 3)
        if block_ffn_dim_multiplier is not None:
            size = int(block_ffn_dim_multiplier * size)
            size = block_multiple_of * (
                (size + block_multiple_of - 1) // block_multiple_of
            )
    return size


def resolve_layer_types(
    layer_types: list[str] | None,
    full_attn_idxs: list[int] | None,
    num_hidden_layers: int,
) -> list[str]:
    """Return the layer type of each layer, with the HF default rules.

    Example:
        >>> resolve_layer_types(None, [1], 3)
        ['conv', 'full_attention', 'conv']
    """
    if layer_types is None:
        if full_attn_idxs is None:
            full_attn_idxs = list(range(num_hidden_layers))
        layer_types = [
            ATTENTION_LAYER if i in full_attn_idxs else CONV_LAYER
            for i in range(num_hidden_layers)
        ]
    layer_types = list(layer_types)
    if len(layer_types) != num_hidden_layers:
        raise ValueError(
            f"layer_types has {len(layer_types)} entries, but num_hidden_layers is "
            f"{num_hidden_layers}. Give one layer type for each layer."
        )
    unknown = sorted(set(layer_types) - {CONV_LAYER, ATTENTION_LAYER})
    if unknown:
        raise ValueError(
            f"Layer types {unknown} are not supported. Use "
            f"'{CONV_LAYER}' or '{ATTENTION_LAYER}'."
        )
    return layer_types


@dataclass
class Lfm2Config:
    # <-- MODEL-SPECIFIC: LFM2-1.2B architecture parameters
    vocab_size: int = 65536
    hidden_size: int = 2048
    intermediate_size: int = 12288
    num_hidden_layers: int = 16
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 128_000
    norm_eps: float = 1e-5
    rope_theta: float = 1_000_000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = True
    conv_bias: bool = False
    conv_L_cache: int = 3
    block_multiple_of: int = 256
    block_ffn_dim_multiplier: float | None = 1.0
    block_auto_adjust_ff_dim: bool = True
    full_attn_idxs: list[int] | None = None
    layer_types: list[str] | None = None
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        self.layer_types = resolve_layer_types(
            self.layer_types, self.full_attn_idxs, self.num_hidden_layers
        )

    @property
    def mlp_intermediate_size(self) -> int:
        return effective_intermediate_size(
            self.intermediate_size,
            self.block_auto_adjust_ff_dim,
            self.block_ffn_dim_multiplier,
            self.block_multiple_of,
        )

    @property
    def conv_layer_indices(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == CONV_LAYER]

    @property
    def attention_layer_indices(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == ATTENTION_LAYER]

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

        # Older LFM2 configs use these legacy key names. HF maps them the same way.
        if "block_ff_dim" in config_dict:
            config_dict["intermediate_size"] = config_dict["block_ff_dim"]
        if "tie_embedding" in config_dict:
            config_dict["tie_word_embeddings"] = config_dict["tie_embedding"]
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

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
