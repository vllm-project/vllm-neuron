# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GraniteMoe model config.

Reference checkpoint: ``ibm-granite/granite-3.0-1b-a400m-base``.
24 layers, 16 Q heads and 8 KV heads, head_dim 64, hidden size 1024.
32 experts (top-8, intermediate size 512) in each layer.

GraniteMoe is a Llama-style decoder with a sparse MoE feed-forward block. It
adds four scalar multipliers to the Llama data flow:

- ``embedding_multiplier`` multiplies the token embedding output.
- ``attention_multiplier`` is the softmax scale of the attention.
- ``residual_multiplier`` multiplies each block output before the residual add.
- ``logits_scaling`` divides the LM head output.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class GraniteMoeConfig:
    # Architecture parameters. The defaults are the values of
    # ibm-granite/granite-3.0-1b-a400m-base.
    vocab_size: int = 49152
    hidden_size: int = 1024
    intermediate_size: int = 512  # per expert
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # MoE parameters
    num_local_experts: int = 32
    num_experts_per_tok: int = 8

    # Granite scalar multipliers
    embedding_multiplier: float = 12.0
    attention_multiplier: float = 0.015625
    residual_multiplier: float = 0.22
    logits_scaling: float = 6.0

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from an HF config (object, dict or JSON path).

        The checkpoint stores FP32 weights and its config has no
        ``torch_dtype``. The implementation computes in bfloat16, so this
        method always sets ``torch_dtype`` to bfloat16, and the weight load
        casts each tensor. The factory refuses a vLLM model dtype other than
        bfloat16.

        Example:
            >>> GraniteMoeConfig.from_configs({"hidden_size": 1024}).torch_dtype
            torch.bfloat16
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
        else:
            config_dict = dict(hf_config)

        # transformers 5 keeps rope_theta in rope_parameters.
        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}
        filtered_dict["torch_dtype"] = torch.bfloat16

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
