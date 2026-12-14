# SPDX-License-Identifier: Apache-2.0
"""Model config of the Ergo Neuron implementation, read from the checkpoint ``config.json``."""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class ErgoNeuronConfig:
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    global_attention_every_n_layers: int = 4
    local_attention_window: int = 512
    num_experts: int = 256
    num_experts_per_tok: int = 8
    num_dense_blocks: int = 1
    first_dense_intermediate_size: int = 32768
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    moe_routed_scaling_factor: float = 2.8284271247461903
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    neuron_config: NeuronConfig | None = None

    def is_local_layer(self, i: int) -> bool:
        return (i + 1) % self.global_attention_every_n_layers != 0

    def is_moe_layer(self, i: int) -> bool:
        return self.num_experts > 0 and i >= self.num_dense_blocks

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig = None):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                d = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            d = hf_config.to_dict()
        else:
            d = dict(hf_config)
        names = set(cls.__dataclass_fields__)
        f = {k: v for k, v in d.items() if k in names and k != "torch_dtype"}
        f["torch_dtype"] = torch.bfloat16
        if neuron_config is not None:
            f["neuron_config"] = neuron_config
        return cls(**f)
