# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Idefics3 config.

The top-level ``Idefics3Config`` holds the Llama text config and the SigLIP
vision config. The text decoder has a ``NeuronConfig`` and the vision encoder
an ``EncoderNeuronConfig``.

The fields come from the HuggingFace Idefics3 ``config.json``, which has a
nested ``text_config`` and a nested ``vision_config``.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .llama_text import LlamaTextConfig

#: The vision activation that the encoder MLP implements.
SUPPORTED_VISION_ACT = "gelu_pytorch_tanh"


def _to_dict(sub_config) -> dict:
    if isinstance(sub_config, PretrainedConfig):
        config_dict = sub_config.to_dict()
        dtype = getattr(sub_config, "torch_dtype", None)
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    if isinstance(sub_config, dict):
        return dict(sub_config)
    raise TypeError(
        f"Sub-config type {type(sub_config)} is not supported. "
        "Supply a PretrainedConfig or a dict."
    )


def build_text_config(
    hf_text_config: PretrainedConfig | dict,
    neuron_config: NeuronConfig | None = None,
    tie_word_embeddings: bool = False,
    torch_dtype: torch.dtype | str | None = None,
) -> LlamaTextConfig:
    """Build the Llama text config from ``hf_config.text_config``.

    The 8B checkpoint has no ``head_dim`` field, so ``head_dim`` is the hidden
    size divided by the head count. The top-level config owns
    ``tie_word_embeddings`` and the checkpoint dtype.
    """
    config_dict = _to_dict(hf_text_config)
    if config_dict.get("head_dim") is None:
        config_dict["head_dim"] = (
            config_dict["hidden_size"] // config_dict["num_attention_heads"]
        )
    if config_dict.get("torch_dtype") is None:
        config_dict["torch_dtype"] = (
            config_dict.get("dtype") or torch_dtype or torch.bfloat16
        )
    config_dict["tie_word_embeddings"] = tie_word_embeddings
    return LlamaTextConfig.from_configs(config_dict, neuron_config)


@dataclass
class Idefics3VisionConfig:
    """Vision encoder config from ``hf_config.vision_config``.

    The fields match the HuggingFace ``Idefics3VisionConfig``. The defaults
    come from the Idefics3-8B-Llama3 checkpoint.
    """

    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int = 364
    patch_size: int = 14
    hidden_act: str = SUPPORTED_VISION_ACT
    layer_norm_eps: float = 1e-6
    # Width of the connector output, which is the text hidden size.
    out_hidden_size: int = 4096
    scale_factor: int = 2

    neuron_config: EncoderNeuronConfig | None = None

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.num_patches_per_side**2

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def merged_tokens_per_tile(self) -> int:
        return self.num_patches // (self.scale_factor**2)

    def validate(self) -> None:
        """Reject the vision geometries that the encoder does not implement."""
        if self.hidden_act != SUPPORTED_VISION_ACT:
            raise ValueError(
                f"Vision hidden_act {self.hidden_act!r} is not supported. The "
                f"vision MLP implements {SUPPORTED_VISION_ACT!r} only."
            )
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"Vision image_size ({self.image_size}) is not a multiple of "
                f"patch_size ({self.patch_size})."
            )
        if self.num_patches_per_side % self.scale_factor != 0:
            raise ValueError(
                f"The patch grid ({self.num_patches_per_side} per side) is not a "
                f"multiple of scale_factor ({self.scale_factor}), so the pixel "
                "shuffle cannot merge it."
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"Vision hidden_size ({self.hidden_size}) is not a multiple of "
                f"num_attention_heads ({self.num_attention_heads})."
            )

    @classmethod
    def from_hf_config(
        cls,
        hf_vision_config: PretrainedConfig | dict,
        neuron_config: EncoderNeuronConfig | None = None,
        out_hidden_size: int = 4096,
        scale_factor: int = 2,
    ) -> "Idefics3VisionConfig":
        """Build the vision config from the ``vision_config`` sub-object."""
        config_dict = _to_dict(hf_vision_config)
        names = {
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_channels",
            "image_size",
            "patch_size",
            "hidden_act",
            "layer_norm_eps",
        }
        filtered = {k: v for k, v in config_dict.items() if k in names}
        config = cls(
            **filtered,
            out_hidden_size=out_hidden_size,
            scale_factor=scale_factor,
            neuron_config=neuron_config,
        )
        config.validate()
        return config


@dataclass
class Idefics3Config:
    """Top-level multimodal config. It holds the text and vision sub-configs."""

    text_config: LlamaTextConfig | None = None
    vision_config: Idefics3VisionConfig | None = None

    image_token_id: int = 128257
    scale_factor: int = 2
    tie_word_embeddings: bool = False

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "Idefics3Config":
        """Split the HF config and build the nested config.

        Args:
            hf_config: HuggingFace ``PretrainedConfig``, a path to
                ``config.json``, or a dict. It must have a nested
                ``text_config`` and ``vision_config``.
            text_neuron_config: NeuronConfig for the text decoder.
            encoder_neuron_config: EncoderNeuronConfig for the vision encoder.

        Raises:
            ValueError: For a text or vision feature that the model does not
                implement.
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                top_level = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            top_level = hf_config.to_dict()
            top_level["text_config"] = hf_config.text_config
            top_level["vision_config"] = hf_config.vision_config
            dtype = getattr(hf_config, "torch_dtype", None)
            if dtype is not None:
                top_level["torch_dtype"] = dtype
        elif isinstance(hf_config, dict):
            top_level = hf_config
        else:
            raise TypeError(
                f"hf_config type {type(hf_config)} is not supported. "
                "Supply a PretrainedConfig, a dict, or a path to config.json."
            )

        tie_word_embeddings = bool(top_level.get("tie_word_embeddings", False))
        scale_factor = int(top_level.get("scale_factor", 2))
        text_config = build_text_config(
            top_level["text_config"],
            text_neuron_config,
            tie_word_embeddings,
            top_level.get("torch_dtype") or top_level.get("dtype"),
        )
        vision_config = Idefics3VisionConfig.from_hf_config(
            top_level["vision_config"],
            encoder_neuron_config,
            out_hidden_size=text_config.hidden_size,
            scale_factor=scale_factor,
        )
        return cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=int(top_level.get("image_token_id", 128257)),
            scale_factor=scale_factor,
            tie_word_embeddings=tie_word_embeddings,
        )
