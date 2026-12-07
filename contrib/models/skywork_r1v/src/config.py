# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Skywork-R1V Config
==================

Nested multimodal config. The top-level SkyworkR1VConfig holds a
SkyworkR1VTextConfig (Qwen2 decoder) and a SkyworkR1VVisionConfig
(InternViT-style encoder). Each sub-config has its own NeuronConfig.

The HF config.json keeps the text config in ``llm_config``. vLLM also
exposes the same object as ``text_config``. This module accepts either name.
This module does not import transformers. It reads the HF config with duck
typing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import Any

import torch

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig


def _as_dict(sub_config: Any) -> dict:
    """Return a plain dict for an HF sub-config, a dict, or a namespace."""
    if isinstance(sub_config, dict):
        return dict(sub_config)
    if hasattr(sub_config, "to_dict"):
        config_dict = sub_config.to_dict()
        dtype = getattr(sub_config, "torch_dtype", None)
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    if hasattr(sub_config, "__dict__"):
        return dict(vars(sub_config))
    raise TypeError(
        f"Config type {type(sub_config)} is not supported. Supply a dict or an "
        "object with to_dict()."
    )


def _from_hf_sub_config(cls, hf_sub_config: Any, neuron_config: Any = None):
    """Build a sub-config dataclass from an HF sub-config.

    Keep only the fields of the dataclass. Convert a dtype string to a torch
    dtype. Attach the neuron_config.
    """
    config_dict = _as_dict(hf_sub_config)
    field_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in config_dict.items() if k in field_names}

    # HF config.json can use "dtype" in place of "torch_dtype".
    if "torch_dtype" in field_names and filtered.get("torch_dtype") is None:
        if config_dict.get("dtype") is not None:
            filtered["torch_dtype"] = config_dict["dtype"]
        else:
            filtered.pop("torch_dtype", None)
    if isinstance(filtered.get("torch_dtype"), str):
        filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])

    # New HF versions keep rope_theta (and the RoPE type) in rope_parameters.
    rope_parameters = config_dict.get("rope_parameters") or {}
    if "rope_theta" in field_names and "rope_theta" not in filtered:
        if "rope_theta" in rope_parameters:
            filtered["rope_theta"] = rope_parameters["rope_theta"]
    if "rope_scaling" in field_names and not filtered.get("rope_scaling"):
        if rope_parameters.get("rope_type", "default") != "default":
            filtered["rope_scaling"] = dict(rope_parameters)

    if neuron_config is not None:
        filtered["neuron_config"] = neuron_config
    return cls(**filtered)


@dataclass
class SkyworkR1VTextConfig:
    """Qwen2 text decoder config. Defaults are from Skywork-R1V-38B."""

    hidden_size: int = 5120
    intermediate_size: int = 27648
    num_hidden_layers: int = 64
    num_attention_heads: int = 40
    num_key_value_heads: int = 8
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    use_sliding_window: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    vocab_size: int = 152064
    bos_token_id: int | None = None
    eos_token_id: int | None = None

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

    @classmethod
    def from_hf_config(cls, hf_text_config: Any, neuron_config: Any = None):
        """Build the text config from the llm_config sub-object."""
        return _from_hf_sub_config(cls, hf_text_config, neuron_config)


@dataclass
class SkyworkR1VVisionConfig:
    """InternViT-style vision config. Defaults are from Skywork-R1V-38B."""

    hidden_size: int = 3200
    intermediate_size: int = 12800
    num_hidden_layers: int = 45
    num_attention_heads: int = 25
    num_channels: int = 3
    image_size: int = 448
    patch_size: int = 14
    hidden_act: str = "gelu"
    norm_type: str = "rms_norm"
    layer_norm_eps: float = 1e-6
    qk_normalization: bool = True
    qkv_bias: bool = False

    # Top-level fields that the encoder needs.
    downsample_ratio: float = 0.5
    ps_version: str = "v2"
    select_layer: int = -1
    llm_hidden_size: int = 5120

    neuron_config: EncoderNeuronConfig | None = None

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_size**2

    @property
    def merge_unit(self) -> int:
        return int(1 / self.downsample_ratio) ** 2

    @property
    def tokens_per_tile(self) -> int:
        return self.num_patches // self.merge_unit

    @classmethod
    def from_hf_config(cls, hf_vision_config: Any, neuron_config: Any = None):
        """Build the vision config from the vision_config sub-object."""
        return _from_hf_sub_config(cls, hf_vision_config, neuron_config)


@dataclass
class SkyworkR1VConfig:
    """Top-level multimodal config with the text and vision sub-configs."""

    text_config: SkyworkR1VTextConfig | None = None
    vision_config: SkyworkR1VVisionConfig | None = None
    tie_word_embeddings: bool = False

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "SkyworkR1VConfig":
        """Split the HF config and build the nested vllm-neuron config.

        Args:
            hf_config: HF config object, dict, or path to config.json.
            text_neuron_config: NeuronConfig for the text decoder.
            encoder_neuron_config: EncoderNeuronConfig for the vision encoder.
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                hf_config = json.load(f)
        top_level = _as_dict(hf_config)

        if isinstance(hf_config, dict):
            hf_text = hf_config.get("llm_config") or hf_config.get("text_config")
            hf_vision = hf_config["vision_config"]
        else:
            hf_text = getattr(hf_config, "llm_config", None) or getattr(
                hf_config, "text_config"
            )
            hf_vision = hf_config.vision_config
        if hf_text is None:
            raise ValueError(
                "The HF config has no llm_config. Supply a Skywork-R1V config.json."
            )

        text_config = SkyworkR1VTextConfig.from_hf_config(hf_text, text_neuron_config)
        vision_config = SkyworkR1VVisionConfig.from_hf_config(
            hf_vision, encoder_neuron_config
        )

        # Skywork-R1V forces the image size at the top level.
        force_image_size = top_level.get("force_image_size")
        if force_image_size:
            vision_config.image_size = force_image_size
        vision_config.downsample_ratio = top_level.get("downsample_ratio", 0.5)
        vision_config.ps_version = top_level.get("ps_version", "v2")
        vision_config.select_layer = top_level.get("select_layer", -1)
        vision_config.llm_hidden_size = text_config.hidden_size

        # The top-level flag controls the LM head.
        tie_word_embeddings = top_level.get(
            "tie_word_embeddings", text_config.tie_word_embeddings
        )
        text_config.tie_word_embeddings = bool(tie_word_embeddings)

        return cls(
            text_config=text_config,
            vision_config=vision_config,
            tie_word_embeddings=bool(tie_word_embeddings),
        )
