# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
OPT Config
==========

<-- MODEL-SPECIFIC: All fields in this config are OPT-specific.

OPT uses learned absolute position embeddings with an offset of 2, a
pre-LayerNorm decoder with bias, biased Q/K/V/O projections and a biased
fc1 -> ReLU -> fc2 feed-forward block.
"""

import json
import logging
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

logger = logging.getLogger(__name__)

# OPT stores position embedding row ``position + 2``. The first two rows are
# a legacy padding offset of the fairseq implementation.
OPT_POSITION_OFFSET = 2


@dataclass
class OPTConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (defaults are facebook/opt-125m)
    vocab_size: int = 50272
    hidden_size: int = 768
    ffn_dim: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    max_position_embeddings: int = 2048
    word_embed_proj_dim: int = 768
    do_layer_norm_before: bool = True
    enable_bias: bool = True
    layer_norm_elementwise_affine: bool = True
    activation_function: str = "relu"
    tie_word_embeddings: bool = True
    layer_norm_eps: float = 1e-5
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_heads(self) -> int:
        # OPT uses multi-head attention: one KV head for each query head.
        return self.num_attention_heads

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

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        # The Neuron kernels support bfloat16 activations and weights. The
        # facebook/opt checkpoints are float16, so cast them to bfloat16 at load.
        source_dtype = config_dict.get("torch_dtype")
        if source_dtype not in (None, torch.bfloat16, "bfloat16"):
            logger.info(
                "OPT checkpoint dtype is %s. Run the model in bfloat16.", source_dtype
            )
        filtered_dict["torch_dtype"] = torch.bfloat16

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
