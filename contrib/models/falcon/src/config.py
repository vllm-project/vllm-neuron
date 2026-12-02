# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Falcon Config
=============

The model config of the Falcon "new decoder architecture" (Falcon-40B and
Falcon-180B). That architecture has grouped QKV weights, two parallel
LayerNorms in each layer, rotary position embeddings and no linear bias.
``factory.py`` rejects the other Falcon layouts.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class FalconConfig:
    # Architecture parameters. The defaults are the Falcon-40B values.
    vocab_size: int = 65024
    hidden_size: int = 8192
    # None gives 4 * hidden_size. This is the HF FalconConfig default.
    ffn_hidden_size: int | None = None
    num_hidden_layers: int = 60
    num_attention_heads: int = 128
    # None gives num_attention_heads. This is the HF FalconConfig default.
    num_kv_heads: int | None = 8
    max_position_embeddings: int = 2048
    layer_norm_epsilon: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    activation: str = "gelu"
    new_decoder_architecture: bool = True
    parallel_attn: bool = True
    alibi: bool = False
    bias: bool = False
    num_ln_in_parallel_attn: int | None = None
    # HF FalconConfig keeps the PretrainedConfig default (True). HF then ties
    # lm_head.weight to transformer.word_embeddings.weight.
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_attention_heads
        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = 4 * self.hidden_size
        if self.num_ln_in_parallel_attn is None and self.new_decoder_architecture:
            self.num_ln_in_parallel_attn = 2

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def intermediate_size(self) -> int:
        return self.ffn_hidden_size

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from an HF config, a config.json path or a dict."""
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            # transformers 5 names the field ``dtype``. ``torch_dtype`` is its
            # deprecated alias, and to_dict() can give it as None.
            dtype = getattr(hf_config, "dtype", None)
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)

        # Old Falcon configs use n_head and n_head_kv. HF maps them to the
        # current names, so do the same for a raw JSON dict.
        if "n_head" in config_dict:
            config_dict.setdefault("num_attention_heads", config_dict["n_head"])
        if "n_head_kv" in config_dict:
            config_dict.setdefault("num_kv_heads", config_dict["n_head_kv"])
        if config_dict.get("torch_dtype") is None and "dtype" in config_dict:
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and not (k == "torch_dtype" and v is None)
        }

        if isinstance(filtered_dict.get("torch_dtype"), str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
