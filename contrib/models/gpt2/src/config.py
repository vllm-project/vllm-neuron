# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GPT-2 Config
============

<-- MODEL-SPECIFIC: All fields in this config are GPT-2-specific.

GPT-2 uses the HF field names ``n_embd``, ``n_layer``, ``n_head``, ``n_inner``
and ``n_positions``. This config maps them to the names that the Neuron model
code uses.

The HF checkpoint of ``openai-community/gpt2`` stores ``float32`` weights. The
model runs in the vLLM model dtype (bfloat16). The loader casts each weight
once at load time.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# HF GPT-2 name -> Neuron config name.
_HF_FIELD_MAP = {
    "n_embd": "hidden_size",
    "n_layer": "num_hidden_layers",
    "n_head": "num_attention_heads",
    "n_inner": "intermediate_size",
    "n_positions": "max_position_embeddings",
    "activation_function": "hidden_act",
}


def runtime_dtype(default: torch.dtype) -> torch.dtype:
    """Return the vLLM model dtype, or ``default`` outside a vLLM config scope.

    Example:
        >>> runtime_dtype(torch.bfloat16)  # no engine is being built
        torch.bfloat16
    """
    try:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        model_config = vllm_config.model_config if vllm_config else None
        dtype = getattr(model_config, "dtype", None) if model_config else None
    except Exception:
        dtype = None
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype, None)
    return dtype if isinstance(dtype, torch.dtype) else default


@dataclass
class GPT2Config:
    # <-- MODEL-SPECIFIC: Architecture parameters (openai-community/gpt2)
    vocab_size: int = 50257
    hidden_size: int = 768
    intermediate_size: int | None = None
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    head_dim: int | None = None
    max_position_embeddings: int = 1024
    layer_norm_epsilon: float = 1e-5
    hidden_act: str = "gelu_new"
    scale_attn_weights: bool = True
    scale_attn_by_inverse_layer_idx: bool = False
    reorder_and_upcast_attn: bool = False
    add_cross_attention: bool = False
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.intermediate_size is None:
            # HF GPT-2 uses 4 * n_embd when n_inner is None.
            self.intermediate_size = 4 * self.hidden_size

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "GPT2Config":
        """Build the config from an HF config, a config dict or a config.json path.

        Example:
            >>> cfg = GPT2Config.from_configs({"n_embd": 64, "n_head": 4})
            >>> cfg.hidden_size, cfg.head_dim, cfg.intermediate_size
            (64, 16, 256)
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
        else:
            config_dict = dict(hf_config)

        for hf_name, name in _HF_FIELD_MAP.items():
            if config_dict.get(name) is None and hf_name in config_dict:
                config_dict[name] = config_dict[hf_name]

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        # The checkpoint dtype (float32) is not the compute dtype. Use the vLLM
        # model dtype, and use bfloat16 outside a vLLM config scope.
        filtered_dict["torch_dtype"] = runtime_dtype(torch.bfloat16)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
