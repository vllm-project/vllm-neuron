# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
StableLM Config
===============

<-- MODEL-SPECIFIC: All fields in this config are StableLM-specific.

StableLM (``StableLmForCausalLM``) is a dense decoder. It differs from Llama
in three ways:

- Full LayerNorm with a weight and a bias, in place of RMSNorm.
- Partial rotary: RoPE applies to the first ``partial_rotary_factor *
  head_dim`` channels of each head only.
- Optional flags (``use_qkv_bias``, ``qk_layernorm``,
  ``use_parallel_residual``). The stablelm-3b-4e1t checkpoint sets all three
  to False, and the factory refuses each of them.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class StableLmConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (stablelm-3b-4e1t defaults)
    vocab_size: int = 50304
    hidden_size: int = 2560
    intermediate_size: int = 6912
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: int | None = None
    max_position_embeddings: int = 4096
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 0.25
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    use_qkv_bias: bool = False
    qk_layernorm: bool = False
    use_parallel_residual: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def rotary_dim(self) -> int:
        """Return the number of rotary channels in each head.

        HF StableLM uses ``int(head_dim * partial_rotary_factor)``.

        Example::

            >>> StableLmConfig().rotary_dim
            20
        """
        return int(self.head_dim * self.partial_rotary_factor)

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from an HF config, a ``config.json`` path or a dict.

        Example::

            >>> StableLmConfig.from_configs("config.json").head_dim
            80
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

        # transformers >= 5 keeps partial_rotary_factor in rope_parameters.
        # hoist_rope_parameters does not move it, so read it here. A top-level
        # key wins, as in hoist_rope_parameters.
        rope_parameters = config_dict.get("rope_parameters")
        if (
            isinstance(rope_parameters, dict)
            and config_dict.get("partial_rotary_factor") is None
            and rope_parameters.get("partial_rotary_factor") is not None
        ):
            config_dict = dict(config_dict)
            config_dict["partial_rotary_factor"] = rope_parameters[
                "partial_rotary_factor"
            ]

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and not (k == "head_dim" and v is None)
        }
        if filtered_dict.get("partial_rotary_factor") is None:
            filtered_dict.pop("partial_rotary_factor", None)

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
