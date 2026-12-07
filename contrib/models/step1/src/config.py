# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Step1 Config
============

<-- MODEL-SPECIFIC: All fields in this config are Step1-specific.

Step1 (``model_type: step1``, for example the LLM of Step-Audio-EditX) is a
dense GQA decoder. It has no RoPE. Its attention uses a square-root ALiBi bias:
``bias[h, i, j] = -slope[h] * sqrt(i - j)``. The HF config calls the KV head
count ``num_attention_groups`` and the context length ``max_seq_len``. This
config maps these names to the standard names.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class Step1Config:
    # <-- MODEL-SPECIFIC: Architecture parameters (Step-Audio-EditX values)
    vocab_size: int = 74752
    hidden_size: int = 3072
    intermediate_size: int = 8192
    num_hidden_layers: int = 32
    num_attention_heads: int = 48
    num_key_value_heads: int = 4
    head_dim: int | None = None
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        # HF Step1 gets head_dim from hidden_size and the head count.
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Map an HF Step1 config to a ``Step1Config``.

        Args:
            hf_config: A ``PretrainedConfig``, a dict of ``config.json``, or the
                path of a ``config.json`` file.
            neuron_config: The Neuron config of the engine, or None.

        Returns:
            The ``Step1Config``.

        Example:
            >>> cfg = Step1Config.from_configs({"num_attention_groups": 4})
            >>> cfg.num_key_value_heads
            4
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            # transformers 5 calls the field ``dtype``; older releases call it
            # ``torch_dtype``.
            dtype = getattr(hf_config, "dtype", None)
            if dtype is None:
                dtype = getattr(hf_config, "torch_dtype", None)
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)

        # <-- MODEL-SPECIFIC: HF Step1 field names -> standard field names.
        if "num_attention_groups" in config_dict:
            config_dict["num_key_value_heads"] = config_dict["num_attention_groups"]
        if "max_seq_len" in config_dict:
            config_dict["max_position_embeddings"] = config_dict["max_seq_len"]
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}
        # HF Step1 has no head_dim field. Do not take a stale value.
        filtered_dict.pop("head_dim", None)

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
