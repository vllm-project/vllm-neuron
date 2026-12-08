# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
TeleChat2 Config
================

<-- MODEL-SPECIFIC: All fields in this config are TeleChat2-specific.
TeleChat2-35B: 64 layers, 48 Q heads / 48 KV heads (MHA), head_dim=128,
hidden=6144, ffn=20480, vocab=131072.

The checkpoint uses Megatron-style field names. This config maps them to the
names that the rest of the model code uses:

  - ``n_layer``            -> ``num_hidden_layers``
  - ``n_head``             -> ``num_attention_heads``
  - ``ffn_hidden_size``    -> ``intermediate_size``
  - ``layer_norm_epsilon`` -> ``rms_norm_eps``

The checkpoint has no ``torch_dtype``. The config then uses bfloat16.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# Megatron-style checkpoint field -> config field.
_FIELD_ALIASES = {
    "n_layer": "num_hidden_layers",
    "n_head": "num_attention_heads",
    "ffn_hidden_size": "intermediate_size",
    "layer_norm_epsilon": "rms_norm_eps",
}


@dataclass
class TeleChat2Config:
    # <-- MODEL-SPECIFIC: TeleChat2-35B architecture parameters
    vocab_size: int = 131072
    hidden_size: int = 6144
    intermediate_size: int = 20480
    num_hidden_layers: int = 64
    num_attention_heads: int = 48
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    rms_norm_eps: float = 1e-5
    # The checkpoint does not store the RoPE base. The HF code uses 10000.
    rope_theta: float = 10000.0
    # The HF RoPE adds NTK scaling for a sequence longer than this value.
    training_seqlen: int = 8192
    base_seqlen: int = 8192
    tie_word_embeddings: bool = False
    embed_layernorm: bool = False
    apply_residual_connection_post_layernorm: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.torch_dtype is None:
            self.torch_dtype = torch.bfloat16

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | str | dict,
        neuron_config: NeuronConfig | None = None,
    ) -> "TeleChat2Config":
        """Build a TeleChat2Config from an HF config and a NeuronConfig.

        Args:
            hf_config: A ``PretrainedConfig``, a path to ``config.json``, or a
                config dict.
            neuron_config: The Neuron framework config, or None.

        Returns:
            The TeleChat2Config with the Megatron-style fields mapped.

        Example:
            >>> cfg = TeleChat2Config.from_configs(
            ...     {"n_layer": 2, "n_head": 4, "hidden_size": 512}
            ... )
            >>> cfg.num_hidden_layers, cfg.head_dim
            (2, 128)
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if getattr(hf_config, "torch_dtype", None) is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        for src, dst in _FIELD_ALIASES.items():
            if src in config_dict and config_dict[src] is not None:
                config_dict[dst] = config_dict[src]

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if isinstance(filtered_dict.get("torch_dtype"), str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
