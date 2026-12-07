# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""SmolVLM text decoder config.

The HF ``SmolVLMConfig`` nests a Llama ``text_config`` and a SigLIP
``vision_config``. This folder serves the text decoder only, so the config
keeps the ``text_config`` fields and the top-level ``tie_word_embeddings``.

The checkpoint stores FP32 weights. The Neuron model computes in BF16, so
``torch_dtype`` stays at BF16 and the loader casts each weight one time.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(hf_sub_config) -> dict:
    if isinstance(hf_sub_config, PretrainedConfig):
        return hf_sub_config.to_dict()
    if isinstance(hf_sub_config, dict):
        return dict(hf_sub_config)
    if hf_sub_config is None:
        return {}
    raise TypeError(f"Unsupported config type: {type(hf_sub_config)}")


@dataclass
class SmolVLMTextConfig:
    """Text decoder config (Llama). Defaults are from SmolVLM2-2.2B-Instruct.

    The checkpoint config does not set ``num_attention_heads`` or
    ``num_key_value_heads``. The HF Llama defaults then apply: 32 and 32.
    """

    head_dim: int = 64
    hidden_act: str = "silu"
    hidden_size: int = 2048
    intermediate_size: int = 8192
    max_position_embeddings: int = 8192
    num_attention_heads: int = 32
    num_hidden_layers: int = 24
    num_key_value_heads: int | None = None
    rms_norm_eps: float = 1e-5
    rope_theta: float = 130000.0
    rope_scaling: dict | None = None
    vocab_size: int = 49280
    attention_bias: bool = False
    mlp_bias: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for the SmolVLM "
                "text decoder. Use a checkpoint with hidden_act 'silu'."
            )
        if self.attention_bias or self.mlp_bias:
            raise ValueError(
                "The SmolVLM text decoder has no bias support. Use a checkpoint "
                "with attention_bias=False and mlp_bias=False."
            )
        if self.rope_scaling is not None:
            rope_type = self.rope_scaling.get("rope_type", "default")
            if rope_type != "default":
                raise ValueError(
                    f"rope_type {rope_type!r} is not supported for the SmolVLM "
                    "text decoder. Use a checkpoint with the default RoPE."
                )

    @classmethod
    def from_hf_config(cls, hf_text_config, neuron_config: NeuronConfig = None):
        """Build the text config from the HF ``text_config``.

        Keep only the fields of the dataclass. The compute dtype stays at the
        dataclass default (BF16), because the checkpoint dtype is FP32.
        """
        config_dict = hoist_rope_parameters(_to_dict(hf_text_config))
        field_names = {f.name for f in fields(cls)} - {"torch_dtype", "neuron_config"}
        filtered = {
            k: v for k, v in config_dict.items() if k in field_names and v is not None
        }
        return cls(**filtered, neuron_config=neuron_config)


@dataclass
class SmolVLMConfig:
    """Top-level SmolVLM config for the text decoder."""

    text_config: SmolVLMTextConfig
    tie_word_embeddings: bool = False

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig = None,
    ) -> "SmolVLMConfig":
        """Build the config from an HF config and the text neuron config.

        Args:
            hf_config: An HF PretrainedConfig, a config dict, a config.json
                path, or a checkpoint directory.
            neuron_config: The NeuronConfig of the text decoder.

        Returns:
            The SmolVLMConfig.

        Example:
            >>> cfg = SmolVLMConfig.from_configs({"text_config": {}})
            >>> cfg.text_config.num_key_value_heads
            32
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        if not isinstance(hf_config, (dict, PretrainedConfig)):
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        text_config = SmolVLMTextConfig.from_hf_config(
            _get(hf_config, "text_config"), neuron_config
        )
        return cls(
            text_config=text_config,
            tie_word_embeddings=bool(_get(hf_config, "tie_word_embeddings", False)),
        )
