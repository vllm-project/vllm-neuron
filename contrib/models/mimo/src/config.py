# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiMo Config
===========

<-- MODEL-SPECIFIC: All fields in this config are MiMo-specific.

MiMo (XiaomiMiMo/MiMo-7B-RL) is a Qwen2 decoder stack:
- Bias on the Q, K and V projections. No bias on the O projection or the MLP.
- Full causal attention in every layer (``use_sliding_window`` is false).
- Untied LM head.

The checkpoint also has ``num_nextn_predict_layers`` multi-token prediction
(MTP) layers under ``model.mtp_layers.*``. The forward of the HF
``MiMoForCausalLM`` does not call them, and this implementation does not load
them.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class MiMoConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (MiMo-7B defaults)
    vocab_size: int = 151680
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = 128
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_theta: float = 640000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    attention_bias: bool = True
    use_sliding_window: bool = False
    num_nextn_predict_layers: int = 0
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from an HF config, a ``config.json`` path or a dict.

        Example:
            >>> cfg = MiMoConfig.from_configs("/path/to/MiMo-7B-RL/config.json")
            >>> cfg.num_key_value_heads
            8
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            # transformers >= 5 keeps the dtype in ``dtype``. Older versions
            # use ``torch_dtype``.
            for attr in ("torch_dtype", "dtype"):
                value = getattr(hf_config, attr, None)
                if value is not None:
                    config_dict["torch_dtype"] = value
                    break
        else:
            config_dict = dict(hf_config)

        if config_dict.get("torch_dtype") is None and "dtype" in config_dict:
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)
        elif isinstance(filtered_dict["torch_dtype"], str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
