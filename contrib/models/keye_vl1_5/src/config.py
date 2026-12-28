# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Keye-VL-1.5 config.

The HuggingFace ``config.json`` of Keye-VL-1.5 keeps the text decoder fields at
the top level and the SigLIP vision fields in ``vision_config``. This module
maps the two parts into three dataclasses:

- ``KeyeVL1_5TextConfig``: the Qwen3 text decoder (GQA, QK RMSNorm, SwiGLU
  MLP) with the 3D M-RoPE of Keye-VL-1.5 (chunked T/H/W frequency sections).
- ``KeyeVL1_5VisionConfig``: the SigLIP vision encoder and the ``mlp_AR``
  projector.
- ``KeyeVL1_5Config``: both parts and the special token ids.

The checkpoint gives the text RoPE as ``rope_theta`` and ``rope_scaling``
(``{"type": "mrope", "mrope_section": [16, 24, 24]}``). transformers 5 can move
both values into ``rope_parameters``. ``text_rope_parameters`` reads either
form.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

#: The Keye image processor packs one frame into each patch. ``vision_config``
#: gives ``temporal_patch_size`` 2 (a video setting), but the patch embedding
#: weight and the image pixels use 1.
TEMPORAL_PATCH_SIZE = 1


def _to_dict(config: Any) -> dict:
    """Return a plain dict for a PretrainedConfig, a dict, or None."""
    if config is None:
        return {}
    if isinstance(config, PretrainedConfig):
        return config.to_dict()
    if isinstance(config, dict):
        return dict(config)
    raise TypeError(
        f"Config type {type(config).__name__} is not supported. "
        "Supply a PretrainedConfig or a dict."
    )


def _dtype(value: Any) -> torch.dtype:
    """Return the torch dtype of a config dtype value (a string or a dtype)."""
    if value is None:
        return torch.bfloat16
    if isinstance(value, torch.dtype):
        return value
    return getattr(torch, str(value).replace("torch.", ""))


def text_rope_parameters(top_level: dict) -> dict:
    """Return the text RoPE parameters of a Keye-VL-1.5 config dict.

    Args:
        top_level: The top-level HF config dict.

    Returns:
        A dict with ``rope_type``, ``rope_theta`` and ``mrope_section``.

    Raises:
        ValueError: If the config has no ``rope_theta`` or no
            ``mrope_section``, or a RoPE type other than the M-RoPE of the
            checkpoint.

    Example:
        >>> text_rope_parameters(
        ...     {"rope_theta": 8e6, "rope_scaling": {"type": "mrope",
        ...                                          "mrope_section": [16, 24, 24]}}
        ... )["mrope_section"]
        [16, 24, 24]
    """
    rope_parameters = top_level.get("rope_parameters") or {}
    rope_scaling = top_level.get("rope_scaling") or {}
    rope_theta = rope_parameters.get("rope_theta", top_level.get("rope_theta"))
    mrope_section = rope_parameters.get(
        "mrope_section", rope_scaling.get("mrope_section")
    )
    rope_type = (
        rope_parameters.get("rope_type")
        or rope_scaling.get("rope_type")
        or rope_scaling.get("type")
        or "default"
    )
    if rope_type not in ("default", "mrope"):
        raise ValueError(
            f"RoPE type {rope_type!r} is not supported. Keye-VL-1.5 on Neuron "
            "implements the M-RoPE of the checkpoint (rope_scaling type 'mrope')."
        )
    if rope_theta is None or mrope_section is None:
        raise ValueError(
            "The Keye-VL-1.5 config has no rope_theta or no mrope_section. "
            "Supply the config.json of the checkpoint."
        )
    return {
        "rope_type": "mrope",
        "rope_theta": float(rope_theta),
        "mrope_section": [int(s) for s in mrope_section],
    }


@dataclass
class KeyeVL1_5TextConfig:
    """Text decoder config. Defaults are those of Keye-VL-1.5-8B."""

    attention_bias: bool = False
    head_dim: int = 128
    hidden_act: str = "silu"
    hidden_size: int = 4096
    intermediate_size: int = 12288
    max_position_embeddings: int = 131072
    num_attention_heads: int = 32
    num_hidden_layers: int = 36
    num_key_value_heads: int = 8
    rms_norm_eps: float = 1e-6
    rope_theta: float = 8_000_000.0
    mrope_section: list[int] = field(default_factory=lambda: [16, 24, 24])
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    use_sliding_window: bool = False
    vocab_size: int = 151936

    neuron_config: NeuronConfig | None = None

    @classmethod
    def from_hf_dict(
        cls, top_level: dict, neuron_config: NeuronConfig | None = None
    ) -> KeyeVL1_5TextConfig:
        """Build the text config from the top-level HF config dict.

        Example:
            >>> cfg = KeyeVL1_5TextConfig.from_hf_dict(json.load(open("config.json")))
            >>> cfg.mrope_section
            [16, 24, 24]
        """
        rope = text_rope_parameters(top_level)
        num_heads = int(top_level.get("num_attention_heads", 32))
        hidden_size = int(top_level.get("hidden_size", 4096))
        head_dim = top_level.get("head_dim") or hidden_size // num_heads
        return cls(
            attention_bias=bool(top_level.get("attention_bias", False)),
            head_dim=int(head_dim),
            hidden_act=top_level.get("hidden_act", "silu"),
            hidden_size=hidden_size,
            intermediate_size=int(top_level.get("intermediate_size", 12288)),
            max_position_embeddings=int(
                top_level.get("max_position_embeddings", 131072)
            ),
            num_attention_heads=num_heads,
            num_hidden_layers=int(top_level.get("num_hidden_layers", 36)),
            num_key_value_heads=int(top_level.get("num_key_value_heads") or num_heads),
            rms_norm_eps=float(top_level.get("rms_norm_eps", 1e-6)),
            rope_theta=rope["rope_theta"],
            mrope_section=rope["mrope_section"],
            tie_word_embeddings=bool(top_level.get("tie_word_embeddings", False)),
            torch_dtype=_dtype(top_level.get("torch_dtype", top_level.get("dtype"))),
            use_sliding_window=bool(top_level.get("use_sliding_window", False)),
            vocab_size=int(top_level.get("vocab_size", 151936)),
            neuron_config=neuron_config,
        )


@dataclass
class KeyeVL1_5VisionConfig:
    """SigLIP vision encoder config. Defaults are those of Keye-VL-1.5-8B."""

    depth: int = 27
    hidden_act: str = "gelu_pytorch_tanh"
    hidden_size: int = 1152
    in_channels: int = 3
    intermediate_size: int = 4304
    layer_norm_eps: float = 1e-6
    num_heads: int = 16
    num_position_embeddings: int = 729
    out_hidden_size: int = 4096
    patch_size: int = 14
    rope_theta: float = 10000.0
    spatial_merge_size: int = 2
    temporal_patch_size: int = TEMPORAL_PATCH_SIZE

    neuron_config: EncoderNeuronConfig | None = None

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def num_grid_per_side(self) -> int:
        """The side of the learned position table (27 for Keye-VL-1.5-8B)."""
        return int(round(self.num_position_embeddings**0.5))

    @property
    def patch_dim(self) -> int:
        """The values of one flattened patch, ``C * T * P * P``."""
        return (
            self.in_channels
            * self.temporal_patch_size
            * self.patch_size
            * self.patch_size
        )

    @classmethod
    def from_hf_dict(
        cls,
        hf_vision: dict,
        out_hidden_size: int,
        neuron_config: EncoderNeuronConfig | None = None,
    ) -> KeyeVL1_5VisionConfig:
        """Build the vision config from the HF ``vision_config`` dict.

        Raises:
            ValueError: If the image size is smaller than the patch size.

        Example:
            >>> vc = KeyeVL1_5VisionConfig.from_hf_dict(
            ...     {"hidden_size": 1152, "image_size": 384, "patch_size": 14}, 4096
            ... )
            >>> vc.num_position_embeddings
            729
        """
        patch_size = int(hf_vision.get("patch_size", 14))
        image_size = int(hf_vision.get("image_size", 384))
        # SigLIP rounds down: 384 // 14 gives a 27 x 27 table of 729 rows.
        side = image_size // patch_size
        if side <= 0:
            raise ValueError(
                f"image_size {image_size} is smaller than patch_size {patch_size}. "
                "Supply the vision_config of the checkpoint."
            )
        return cls(
            depth=int(hf_vision.get("num_hidden_layers", 27)),
            hidden_act=hf_vision.get("hidden_act", "gelu_pytorch_tanh"),
            hidden_size=int(hf_vision.get("hidden_size", 1152)),
            in_channels=int(hf_vision.get("num_channels", 3)),
            intermediate_size=int(hf_vision.get("intermediate_size", 4304)),
            layer_norm_eps=float(hf_vision.get("layer_norm_eps", 1e-6)),
            num_heads=int(hf_vision.get("num_attention_heads", 16)),
            num_position_embeddings=side * side,
            out_hidden_size=int(out_hidden_size),
            patch_size=patch_size,
            rope_theta=float(hf_vision.get("rope_theta", 10000.0)),
            spatial_merge_size=int(hf_vision.get("spatial_merge_size", 2)),
            temporal_patch_size=TEMPORAL_PATCH_SIZE,
            neuron_config=neuron_config,
        )


@dataclass
class KeyeVL1_5Config:
    """Top-level config: the text and vision parts and the special token ids.

    Each part carries its own NeuronConfig, because the text decoder and the
    vision encoder have their own parallelism and compile settings.
    """

    text_config: KeyeVL1_5TextConfig | None = None
    vision_config: KeyeVL1_5VisionConfig | None = None

    image_token_id: int = 151655
    tie_word_embeddings: bool = False
    video_token_id: int = 151656
    vision_end_token_id: int = 151653
    vision_start_token_id: int = 151652
    has_learnable_position_embedding: bool = True

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> KeyeVL1_5Config:
        """Build the config from the HF config and the NeuronConfigs.

        Args:
            hf_config: The HF config, a config dict, or a path to
                ``config.json``.
            text_neuron_config: The NeuronConfig of the text decoder.
            encoder_neuron_config: The EncoderNeuronConfig of the vision encoder.

        Example:
            >>> cfg = KeyeVL1_5Config.from_configs("/path/to/config.json")
            >>> cfg.vision_config.out_hidden_size
            4096
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                top_level = json.load(f)
            hf_vision = top_level.get("vision_config")
        elif isinstance(hf_config, PretrainedConfig):
            top_level = hf_config.to_dict()
            hf_vision = getattr(hf_config, "vision_config", None)
        elif isinstance(hf_config, dict):
            top_level = hf_config
            hf_vision = hf_config.get("vision_config")
        else:
            raise TypeError(
                f"Config type {type(hf_config).__name__} is not supported. "
                "Supply a PretrainedConfig, a dict, or a path."
            )
        vision_dict = _to_dict(hf_vision)

        text_config = KeyeVL1_5TextConfig.from_hf_dict(top_level, text_neuron_config)
        vision_config = KeyeVL1_5VisionConfig.from_hf_dict(
            vision_dict, text_config.hidden_size, encoder_neuron_config
        )
        return cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=int(top_level.get("image_token_id", 151655)),
            tie_word_embeddings=text_config.tie_word_embeddings,
            video_token_id=int(top_level.get("video_token_id", 151656)),
            vision_end_token_id=int(top_level.get("vision_end_token_id", 151653)),
            vision_start_token_id=int(top_level.get("vision_start_token_id", 151652)),
            has_learnable_position_embedding=bool(
                vision_dict.get("has_learnable_position_embedding", True)
            ),
        )
