# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
HunYuan Dense V1 Config
=======================

<-- MODEL-SPECIFIC: All fields in this config are HunYuan-Dense-V1-specific.
Hunyuan-7B-Instruct: 32 layers, 32 Q heads / 8 KV heads, head_dim=128, hidden=4096.
Key differences from Qwen3:
  - QK-norm (query_layernorm / key_layernorm) applies AFTER RoPE
  - Dynamic NTK-alpha RoPE: base = rope_theta * alpha ** (head_dim / (head_dim - 2))
  - tie_word_embeddings = True (the checkpoint has no lm_head.weight)
  - vocab_size = 128167, which does not divide by the TP degree
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _rope_alpha(rope_scaling: dict | None) -> float | None:
    """Return the NTK alpha of a dynamic RoPE config, or None.

    Example::

        >>> _rope_alpha({"type": "dynamic", "alpha": 1000.0})
        1000.0
        >>> _rope_alpha(None) is None
        True
    """
    if not isinstance(rope_scaling, dict):
        return None
    rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
    if rope_type != "dynamic":
        return None
    alpha = rope_scaling.get("alpha")
    return float(alpha) if alpha else None


@dataclass
class HunYuanDenseV1Config:
    # <-- MODEL-SPECIFIC: Hunyuan-7B-Instruct architecture parameters
    vocab_size: int = 128167
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = 128
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    rope_alpha: float | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    mlp_bias: bool = False
    use_qk_norm: bool = True
    use_cla: bool = False
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.rope_alpha is None:
            self.rope_alpha = _rope_alpha(self.rope_scaling)

    @property
    def rope_base(self) -> float:
        """Return the effective RoPE base after the NTK-alpha scale."""
        if self.rope_alpha is None:
            return float(self.rope_theta)
        return self.rope_theta * self.rope_alpha ** (
            self.head_dim / (self.head_dim - 2)
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if getattr(hf_config, "torch_dtype", None) is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        config_dict = hoist_rope_parameters(config_dict, ("default", "dynamic"))
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}
        # The config sets head_dim. Keep the derived value when the key is null.
        if filtered_dict.get("head_dim") is None:
            filtered_dict.pop("head_dim", None)

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
