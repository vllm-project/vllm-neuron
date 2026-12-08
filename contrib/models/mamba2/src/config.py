# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Mamba-2 Config
==============

<-- MODEL-SPECIFIC: All fields in this config are Mamba-2 fields.

The field names are the names of the HuggingFace ``Mamba2Config``. The
defaults are the values of Mamba-Codestral-7B-v0.1.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class Mamba2Config:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 32768
    hidden_size: int = 4096
    num_hidden_layers: int = 64
    expand: int = 2
    num_heads: int = 128
    head_dim: int = 64
    n_groups: int = 8
    state_size: int = 128
    conv_kernel: int = 4
    use_conv_bias: bool = True
    use_bias: bool = False
    layer_norm_epsilon: float = 1e-5
    residual_in_fp32: bool = True
    tie_word_embeddings: bool = False
    time_step_limit: tuple[float, float] = (0.0, float("inf"))
    hidden_act: str = "silu"
    # The dtype of the weights and of the activations between the layers.
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    @property
    def intermediate_size(self) -> int:
        """Width of the SSM input ``x`` and of the gate ``z``."""
        return self.num_heads * self.head_dim

    @property
    def conv_dim(self) -> int:
        """Channels of the causal convolution: ``x``, ``B`` and ``C``."""
        return self.intermediate_size + 2 * self.n_groups * self.state_size

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None
    ) -> "Mamba2Config":
        """Build the config from a HF config, a ``config.json`` path or a dict.

        The serving dtype is BF16, whatever ``torch_dtype`` the checkpoint
        declares (the factory refuses other dtypes).
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
        else:
            config_dict = dict(hf_config)

        field_names = set(cls.__dataclass_fields__)
        values = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and k not in ("torch_dtype", "neuron_config")
        }
        if "time_step_limit" in values:
            values["time_step_limit"] = tuple(
                float(v) for v in values["time_step_limit"]
            )
        values["torch_dtype"] = torch.bfloat16
        if neuron_config is not None:
            values["neuron_config"] = neuron_config
        return cls(**values)
