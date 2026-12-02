# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
ERNIE 4.5 MoE Config
====================

<-- MODEL-SPECIFIC: All fields in this config are ERNIE 4.5 MoE fields.

ERNIE 4.5 MoE (``model_type`` ``ernie4_5_moe``) is a GQA decoder with these
differences from Llama:

- Interleaved RoPE (rotary pairs are adjacent channels, not the two halves).
- The first ``moe_layer_start_index`` layers use a dense MLP. The other
  layers use a sparse MoE block with shared experts.
- The router uses softmax, a per-expert correction bias for top-k selection
  only, and a renormalization of the selected weights.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class Ernie45MoeConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (ERNIE-4.5-21B-A3B defaults)
    vocab_size: int = 103424
    hidden_size: int = 2560
    intermediate_size: int = 12288
    num_hidden_layers: int = 28
    num_attention_heads: int = 20
    num_key_value_heads: int = 4
    head_dim: int | None = 128
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    tie_word_embeddings: bool = True
    use_bias: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: MoE parameters (HF names)
    moe_num_experts: int = 64
    moe_k: int = 6
    moe_intermediate_size: int = 1536
    moe_num_shared_experts: int = 2
    moe_layer_start_index: int = 1
    moe_layer_end_index: int = -1
    moe_layer_interval: int = 1
    moe_norm_min: float = 1e-12

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        # HF uses -1 to mean "the last layer".
        if self.moe_layer_end_index is None or self.moe_layer_end_index < 0:
            self.moe_layer_end_index = self.num_hidden_layers - 1

    @property
    def shared_intermediate_size(self) -> int:
        """Return the intermediate size of the fused shared-expert MLP."""
        return self.moe_intermediate_size * self.moe_num_shared_experts

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Return True when the layer uses the sparse MoE block.

        This is the rule of ``Ernie4_5_MoeDecoderLayer`` in HF transformers.

        Example:
            >>> Ernie45MoeConfig().is_moe_layer(0)
            False
            >>> Ernie45MoeConfig().is_moe_layer(1)
            True
        """
        return (
            (layer_idx + 1) % self.moe_layer_interval == 0
            and self.moe_layer_start_index <= layer_idx <= self.moe_layer_end_index
            and self.moe_num_experts > 0
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            hf_dtype = getattr(hf_config, "torch_dtype", None) or getattr(
                hf_config, "dtype", None
            )
            if hf_dtype is not None:
                config_dict["torch_dtype"] = hf_dtype
        else:
            config_dict = dict(hf_config)

        config_dict = hoist_rope_parameters(config_dict)
        # transformers >= 5 writes "dtype" in place of "torch_dtype".
        if config_dict.get("torch_dtype") is None and "dtype" in config_dict:
            config_dict["torch_dtype"] = config_dict["dtype"]

        # Some ERNIE variants store one value per modality in a list. The
        # text-only model uses the first entry.
        for key in (
            "moe_layer_start_index",
            "moe_layer_end_index",
            "moe_intermediate_size",
            "moe_num_experts",
        ):
            if isinstance(config_dict.get(key), (list, tuple)):
                config_dict[key] = config_dict[key][0]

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
