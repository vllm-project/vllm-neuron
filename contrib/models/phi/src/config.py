# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Phi Config
==========

<-- MODEL-SPECIFIC: All fields in this config are Phi-specific.

Phi (for example microsoft/phi-2) differs from Llama in these items:

- Each decoder layer has one LayerNorm (with bias) and a parallel residual:
  ``h = x + attn(ln(x)) + mlp(ln(x))``.
- RoPE applies to the first ``partial_rotary_factor * head_dim`` channels only.
- The MLP is not gated: ``fc2(gelu_tanh(fc1(x)))``. All projections have a bias.
- The LM head is not tied to the embedding and has a bias.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

# The checkpoint of microsoft/phi-2 is float16. The model computes in bfloat16,
# the dtype of the plugin's NKI kernels on this path, and the loader casts each
# float16 weight to bfloat16. This is a dtype cast and not a quantization.
PHI_COMPUTE_DTYPE = torch.bfloat16


@dataclass
class PhiConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (defaults match microsoft/phi-2)
    vocab_size: int = 51200
    hidden_size: int = 2560
    intermediate_size: int = 10240
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    max_position_embeddings: int = 2048
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 0.4
    hidden_act: str = "gelu_new"
    rope_scaling: dict | None = None
    qk_layernorm: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = PHI_COMPUTE_DTYPE

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        # Phi always computes in bfloat16. See PHI_COMPUTE_DTYPE.
        self.torch_dtype = PHI_COMPUTE_DTYPE

    @property
    def rotary_dim(self) -> int:
        """Return the number of head channels that RoPE rotates.

        Example::

            >>> PhiConfig().rotary_dim
            32
        """
        return int(self.head_dim * self.partial_rotary_factor)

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

        # transformers >= 5 keeps partial_rotary_factor in rope_parameters.
        # The rope_parameters value wins. The HF PhiConfig class also sets a
        # top-level attribute with the class default (0.5), and to_dict()
        # writes that attribute even when rope_parameters holds the real value.
        rope_parameters = config_dict.get("rope_parameters")
        if (
            isinstance(rope_parameters, dict)
            and rope_parameters.get("partial_rotary_factor") is not None
        ):
            config_dict["partial_rotary_factor"] = rope_parameters[
                "partial_rotary_factor"
            ]

        # transformers >= 5 also writes a top-level rope_theta of None. Drop it,
        # so that hoist_rope_parameters takes the value of rope_parameters.
        if config_dict.get("rope_theta") is None:
            config_dict = {k: v for k, v in config_dict.items() if k != "rope_theta"}
        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        # torch_dtype is not read from the checkpoint. See PHI_COMPUTE_DTYPE.
        filtered_dict = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and k not in ("torch_dtype", "neuron_config")
        }
        # Keep the dataclass defaults for keys that the checkpoint sets to null.
        filtered_dict = {
            k: v
            for k, v in filtered_dict.items()
            if v is not None or k in ("num_key_value_heads", "head_dim")
        }

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
