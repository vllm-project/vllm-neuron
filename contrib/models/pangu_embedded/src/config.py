# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
PanguEmbedded Config
====================

<-- MODEL-SPECIFIC: All fields in this config are PanguEmbedded-specific.

openPangu-Embedded (for example openPangu-Embedded-7B-V1.1) has the Llama
decoder. Its config differs from the Llama config in these places:

- One flag, ``bias``, adds a bias to the Q, K, V and O projections. vLLM's
  own PanguEmbedded model reads ``attention_bias or bias`` for the Q/K/V and
  the O bias, and ``qkv_bias`` (when the config has it) for the Q/K/V bias
  alone. This config keeps the same rule. The MLP has no bias.
- There is no ``head_dim`` field. The head dimension is
  ``hidden_size // num_attention_heads``.
- ``rope_theta`` is a top-level field, and RoPE is the default (rotate_half)
  type with no scaling.
- The model type and the remote-code ``auto_map``, which this config ignores.

A transformers 5 config can keep the RoPE settings under ``rope_parameters``.
``hoist_rope_parameters`` of ``vllm_neuron.model.config_utils`` moves them to
the ``rope_theta`` and ``rope_scaling`` fields before the dataclass filters the
dict.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

SUPPORTED_ROPE_TYPES = ("default",)


def config_to_dict(hf_config: PretrainedConfig | dict | str) -> dict:
    """Return the HF config as a plain dict, with the torch dtype kept.

    Args:
        hf_config: An HF config object, a dict, or a path to ``config.json``.

    Returns:
        A new dict. ``torch_dtype`` holds the dtype of the config object when it
        has one.
    """
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            return json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        config_dict = hf_config.to_dict()
        for key in ("torch_dtype", "dtype"):
            value = getattr(hf_config, key, None)
            if value is not None:
                config_dict["torch_dtype"] = value
                break
        return config_dict
    return dict(hf_config)


@dataclass
class PanguEmbeddedConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (openPangu-Embedded-7B-V1.1
    # defaults)
    vocab_size: int = 153376
    hidden_size: int = 4096
    intermediate_size: int = 12800
    num_hidden_layers: int = 34
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_theta: float = 16000000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    # Bias of the Q, K and V projections, and of the O projection.
    qkv_bias: bool = True
    o_bias: bool = True
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        self.rope_theta = float(self.rope_theta)

    @property
    def rope_type(self) -> str:
        """Return the RoPE type of ``rope_scaling``, or ``"default"``."""
        if not self.rope_scaling:
            return "default"
        return self.rope_scaling.get(
            "rope_type", self.rope_scaling.get("type", "default")
        )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "PanguEmbeddedConfig":
        """Build the config from an HF config object, a dict or a ``config.json`` path.

        Example:
            >>> cfg = PanguEmbeddedConfig.from_configs({
            ...     "hidden_size": 4096, "num_attention_heads": 32,
            ...     "num_key_value_heads": 8, "rope_theta": 16000000.0,
            ...     "bias": True, "torch_dtype": "bfloat16"})
            >>> cfg.head_dim, cfg.qkv_bias, cfg.o_bias
            (128, True, True)
        """
        config_dict = hoist_rope_parameters(
            config_to_dict(hf_config), SUPPORTED_ROPE_TYPES
        )
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        # <-- MODEL-SPECIFIC: the bias rule of vLLM's PanguEmbedded model.
        attention_bias = bool(
            config_dict.get("attention_bias") or config_dict.get("bias")
        )
        qkv_bias = config_dict.get("qkv_bias")
        config_dict["o_bias"] = attention_bias
        config_dict["qkv_bias"] = attention_bias if qkv_bias is None else bool(qkv_bias)
        config_dict["mlp_bias"] = bool(config_dict.get("mlp_bias", False))

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        # Keep only the scaling settings; transformers 5 also copies
        # rope_theta into this dict.
        if filtered_dict.get("rope_scaling"):
            filtered_dict["rope_scaling"] = {
                k: v
                for k, v in filtered_dict["rope_scaling"].items()
                if k != "rope_theta"
            }

        if isinstance(filtered_dict.get("torch_dtype"), str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
