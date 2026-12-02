# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
IQuest Loop Coder Config
========================

<-- MODEL-SPECIFIC: All fields in this config are IQuest Loop Coder fields.

IQuest Loop Coder is a Llama-style dense decoder that runs the same layer
stack ``loop_num`` times. Loop 0 is a standard causal pass. Each later loop
mixes a global attention over the loop-0 KV with a local attention over a
window of ``loop_window_size`` tokens. A per-layer sigmoid gate on the query
controls the mix.
"""

import json
from dataclasses import dataclass
from typing import Any

import torch

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class IQuestLoopCoderConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 76800
    hidden_size: int = 5120
    intermediate_size: int = 27648
    num_hidden_layers: int = 80
    num_attention_heads: int = 40
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: Loop parameters
    loop_num: int = 2
    loop_window_size: int = 64

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(cls, hf_config: Any, neuron_config: NeuronConfig | None = None):
        """Build the config from a HuggingFace config, a dict, or a JSON path.

        Args:
            hf_config: A config object with ``to_dict()``, a dict, or a path to
                a ``config.json`` file.
            neuron_config: The Neuron framework config.

        Returns:
            IQuestLoopCoderConfig: The model config.

        Example::

            >>> cfg = IQuestLoopCoderConfig.from_configs({"loop_num": 2})
            >>> cfg.loop_window_size
            64
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, dict):
            config_dict = dict(hf_config)
        else:
            config_dict = hf_config.to_dict()
            torch_dtype = getattr(hf_config, "torch_dtype", None)
            if torch_dtype is not None:
                config_dict["torch_dtype"] = torch_dtype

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
