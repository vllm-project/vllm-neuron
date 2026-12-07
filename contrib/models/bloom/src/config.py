# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Bloom Config
============

<-- MODEL-SPECIFIC: All fields in this config are Bloom-specific.

Bloom uses ALiBi position bias (no RoPE), full LayerNorm with bias, a
LayerNorm after the word embeddings, a non-gated GELU MLP with bias, a fused
QKV projection with bias, and tied word embeddings.

The HF config uses ``n_embed``/``hidden_size``, ``n_layer`` and ``n_head``.
This config reads each name and stores it under the standard name.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# Map the HF Bloom names to the standard names of this config. The HF
# BloomConfig accepts more than one name for the same value.
_BLOOM_KEY_ALIASES = {
    "n_embed": "hidden_size",
    "n_layer": "num_hidden_layers",
    "n_head": "num_attention_heads",
}


@dataclass
class BloomConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (bigscience/bloom-560m defaults)
    vocab_size: int = 250880
    hidden_size: int = 1024
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    layer_norm_epsilon: float = 1e-5
    apply_residual_connection_post_layernorm: bool = False
    tie_word_embeddings: bool = True

    # The model computes in bfloat16. The published checkpoints store float16
    # values, and the loader casts each value to bfloat16. This is a dtype
    # cast, not a quantization.
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def intermediate_size(self) -> int:
        # Bloom has no intermediate_size field. The MLP width is 4 * hidden.
        return 4 * self.hidden_size

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
        else:
            config_dict = dict(hf_config)

        config_dict = dict(config_dict)
        for alias, name in _BLOOM_KEY_ALIASES.items():
            if alias in config_dict and config_dict[alias] is not None:
                config_dict.setdefault(name, config_dict[alias])

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        # Do not copy torch_dtype from the HF config. The checkpoint dtype is
        # float16 or absent, and this model computes in bfloat16 only.
        filtered_dict = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and k != "torch_dtype"
        }

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
