# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mage-VL config.

The top-level ``MageVLConfig`` holds a text config and a vision config, each
with its own NeuronConfig. The fields come from the nested ``text_config`` and
``vision_config`` objects of the HuggingFace ``config.json``. The text decoder
is a dense Qwen3 decoder with 1D RoPE; the vision tower is a ViT with a 3D
RoPE and a 2 x 2 patch merger.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig


def _config_dict(hf_sub_config: Any) -> dict:
    """Return an HF config object or a config dict as a plain dict.

    The dtype goes to ``torch_dtype``: transformers 5 keeps it under
    ``dtype``, older configs under ``torch_dtype``.
    """
    if isinstance(hf_sub_config, PretrainedConfig):
        config_dict = hf_sub_config.to_dict()
        dtype = getattr(hf_sub_config, "dtype", None)
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
    elif isinstance(hf_sub_config, dict):
        config_dict = dict(hf_sub_config)
    else:
        raise TypeError(
            f"Config type {type(hf_sub_config)} is not supported. Use a "
            "PretrainedConfig or a dict."
        )
    if config_dict.get("torch_dtype") is None and "dtype" in config_dict:
        config_dict["torch_dtype"] = config_dict["dtype"]
    if isinstance(config_dict.get("torch_dtype"), str):
        config_dict["torch_dtype"] = getattr(torch, config_dict["torch_dtype"])
    return config_dict


def _from_sub_config(cls, config_dict: dict, neuron_config=None):
    """Build the dataclass ``cls`` from the fields of ``config_dict`` that it has.

    Adapted from ``_from_hf_sub_config`` in
    ``vllm_neuron/model/qwen3_vl/config.py`` of vLLM Neuron 0.32.0.1.3.0.
    """
    names = {f.name for f in fields(cls)}
    kwargs = {k: v for k, v in config_dict.items() if k in names and v is not None}
    if neuron_config is not None:
        kwargs["neuron_config"] = neuron_config
    return cls(**kwargs)


@dataclass
class MageVLTextConfig:
    """Text decoder config from ``hf_config.text_config`` (a Qwen3 config).

    The defaults are those of the ``microsoft/Mage-VL`` checkpoint.
    """

    attention_bias: bool = False
    head_dim: int = 128
    hidden_act: str = "silu"
    hidden_size: int = 2560
    intermediate_size: int = 9728
    max_position_embeddings: int = 262144
    num_attention_heads: int = 32
    num_hidden_layers: int = 36
    num_key_value_heads: int = 8
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    rope_scaling: dict | None = None
    use_sliding_window: bool = False
    sliding_window: int | None = None
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    vocab_size: int = 151936

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

    @property
    def rope_type(self) -> str:
        """Return the RoPE type of the config. ``default`` is plain 1D RoPE."""
        scaling = self.rope_scaling or {}
        return scaling.get("rope_type", scaling.get("type", "default"))

    @classmethod
    def from_hf_config(
        cls, hf_text_config: Any, neuron_config: NeuronConfig | None = None
    ) -> MageVLTextConfig:
        """Build the text config from the ``text_config`` of the HF config.

        ``hoist_rope_parameters`` moves ``rope_theta`` and a non-default RoPE
        type out of the transformers 5 ``rope_parameters``.
        """
        config_dict = hoist_rope_parameters(_config_dict(hf_text_config))
        return _from_sub_config(cls, config_dict, neuron_config)


@dataclass
class MageVLVisionConfig:
    """Vision tower config from ``hf_config.vision_config``.

    The field names are those of the HuggingFace Mage-VL vision config, and
    the defaults are those of the ``microsoft/Mage-VL`` checkpoint.
    """

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    num_hidden_layers: int = 24
    num_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 1
    spatial_merge_size: int = 2
    out_hidden_size: int = 2560
    rope_theta: float = 10000.0
    layer_norm_eps: float = 1e-6
    layer_norm_type: str = "layer_norm"
    hidden_act: str = "gelu"
    use_head: bool = False
    use_patch_position_encoding: bool = False

    neuron_config: EncoderNeuronConfig | None = None

    def __post_init__(self):
        # Another layout would load without an error and give wrong output, so
        # stop at config time.
        if self.layer_norm_type != "layer_norm":
            raise ValueError(
                f"The vision layer_norm_type {self.layer_norm_type!r} is not "
                "supported. Mage-VL on Neuron implements 'layer_norm'."
            )
        if self.use_head:
            raise ValueError(
                "The vision config sets use_head. Mage-VL on Neuron implements "
                "the vision tower without the pooling head."
            )
        if self.use_patch_position_encoding:
            raise ValueError(
                "The vision config sets use_patch_position_encoding. Mage-VL on "
                "Neuron implements the merger without position embeddings."
            )
        if self.temporal_patch_size != 1:
            raise ValueError(
                f"The vision temporal_patch_size {self.temporal_patch_size} is not "
                "supported. Mage-VL on Neuron implements temporal_patch_size 1."
            )
        if self.hidden_act != "gelu":
            raise ValueError(
                f"The vision hidden_act {self.hidden_act!r} is not supported. "
                "Mage-VL on Neuron implements the exact 'gelu'."
            )

    @property
    def head_dim(self) -> int:
        """Return the dimension of one vision attention head."""
        return self.hidden_size // self.num_attention_heads

    @property
    def patch_dim(self) -> int:
        """Return the number of pixel values in one flattened patch."""
        return (
            self.num_channels
            * self.temporal_patch_size
            * self.patch_size
            * self.patch_size
        )

    @classmethod
    def from_hf_config(
        cls,
        hf_vision_config: Any,
        neuron_config: EncoderNeuronConfig | None = None,
    ) -> MageVLVisionConfig:
        """Build the vision config from the ``vision_config`` of the HF config."""
        return _from_sub_config(cls, _config_dict(hf_vision_config), neuron_config)


@dataclass
class MageVLConfig:
    """Top-level config with a text sub-config and a vision sub-config."""

    text_config: MageVLTextConfig | None = None
    vision_config: MageVLVisionConfig | None = None

    image_token_id: int = 151655
    video_token_id: int = 151656
    vision_start_token_id: int = 151652
    vision_end_token_id: int = 151653
    tie_word_embeddings: bool = False

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> MageVLConfig:
        """Build the config from the HF config.

        Args:
            hf_config: The HF ``PretrainedConfig``, the ``config.json`` dict, or
                the path of a ``config.json`` file.
            text_neuron_config: The NeuronConfig of the text decoder.
            encoder_neuron_config: The EncoderNeuronConfig of the vision tower.

        Example:
            >>> cfg = MageVLConfig.from_configs("config.json")  # doctest: +SKIP
            >>> cfg.text_config.num_hidden_layers, cfg.vision_config.patch_size
            (36, 16)
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                hf_config = json.load(f)
        if isinstance(hf_config, PretrainedConfig):
            hf_text = hf_config.text_config
            hf_vision = hf_config.vision_config
            top_level = hf_config.to_dict()
        elif isinstance(hf_config, dict):
            hf_text = hf_config["text_config"]
            hf_vision = hf_config["vision_config"]
            top_level = hf_config
        else:
            raise TypeError(
                f"hf_config type {type(hf_config)} is not supported. Use a "
                "PretrainedConfig, a dict, or a config.json path."
            )

        text_config = MageVLTextConfig.from_hf_config(hf_text, text_neuron_config)
        vision_config = MageVLVisionConfig.from_hf_config(
            hf_vision, encoder_neuron_config
        )
        # config.json keeps tie_word_embeddings at the top level. The weight
        # mapping reads it from the text config.
        tie = top_level.get("tie_word_embeddings")
        if tie is None:
            tie = text_config.tie_word_embeddings
        text_config.tie_word_embeddings = bool(tie)

        defaults = {f.name: f.default for f in fields(cls)}
        token_ids = {
            name: top_level.get(name) or defaults[name]
            for name in (
                "image_token_id",
                "video_token_id",
                "vision_start_token_id",
                "vision_end_token_id",
            )
        }
        return cls(
            text_config=text_config,
            vision_config=vision_config,
            tie_word_embeddings=bool(tie),
            **token_ids,
        )
