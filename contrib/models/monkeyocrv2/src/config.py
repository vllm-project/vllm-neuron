# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MonkeyOCRv2 config.

The HuggingFace ``config.json`` of MonkeyOCRv2 keeps the Qwen3 text decoder
fields at the top level and the vision fields in ``vision_config``. This
module maps the two parts into three dataclasses:

- ``MonkeyOCRv2TextConfig``: the Qwen3 text decoder (GQA, QK RMSNorm, SwiGLU
  MLP, 1D RoPE).
- ``MonkeyOCRv2VisionConfig``: the SwiGLU ViT with 2D RoPE and the 2 x 2
  patch merger.
- ``MonkeyOCRv2Config``: both parts and the special token ids.

The checkpoint gives ``rope_theta`` and ``"rope_scaling": null``.
transformers 5 can move both into ``rope_parameters``
(``{"rope_type": "default", "rope_theta": ...}``). ``text_rope_theta`` reads
either form.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig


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


def text_rope_theta(top_level: dict) -> float:
    """Return the text RoPE base of a MonkeyOCRv2 config dict.

    Args:
        top_level: The top-level HF config dict.

    Returns:
        ``rope_theta``.

    Raises:
        ValueError: If the config has no ``rope_theta``, or a RoPE type other
            than the default 1D RoPE of the checkpoint.

    Example:
        >>> text_rope_theta({"rope_theta": 1000000, "rope_scaling": None})
        1000000.0
    """
    rope_parameters = top_level.get("rope_parameters") or {}
    rope_scaling = top_level.get("rope_scaling") or {}
    rope_type = (
        rope_parameters.get("rope_type")
        or rope_scaling.get("rope_type")
        or rope_scaling.get("type")
        or "default"
    )
    if rope_type != "default":
        raise ValueError(
            f"RoPE type {rope_type!r} is not supported. MonkeyOCRv2 on Neuron "
            "implements the default 1D RoPE of the checkpoint."
        )
    rope_theta = rope_parameters.get(
        "rope_theta", rope_scaling.get("rope_theta", top_level.get("rope_theta"))
    )
    if rope_theta is None:
        raise ValueError(
            "The MonkeyOCRv2 config has no rope_theta. Supply the config.json of "
            "the checkpoint."
        )
    return float(rope_theta)


@dataclass
class MonkeyOCRv2TextConfig:
    """Qwen3 text decoder config. Defaults are those of MonkeyOCRv2-B."""

    attention_bias: bool = False
    head_dim: int = 128
    hidden_act: str = "silu"
    hidden_size: int = 1024
    intermediate_size: int = 3072
    max_position_embeddings: int = 40960
    num_attention_heads: int = 16
    num_hidden_layers: int = 28
    num_key_value_heads: int = 8
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16
    use_sliding_window: bool = False
    vocab_size: int = 151936

    neuron_config: NeuronConfig | None = None

    @classmethod
    def from_hf_dict(
        cls, top_level: dict, neuron_config: NeuronConfig | None = None
    ) -> MonkeyOCRv2TextConfig:
        """Build the text config from the top-level HF config dict.

        Example:
            >>> cfg = MonkeyOCRv2TextConfig.from_hf_dict(json.load(open("config.json")))
            >>> cfg.num_key_value_heads
            8
        """
        num_heads = int(top_level.get("num_attention_heads", 16))
        hidden_size = int(top_level.get("hidden_size", 1024))
        head_dim = top_level.get("head_dim") or hidden_size // num_heads
        return cls(
            attention_bias=bool(top_level.get("attention_bias", False)),
            head_dim=int(head_dim),
            hidden_act=top_level.get("hidden_act", "silu"),
            hidden_size=hidden_size,
            intermediate_size=int(top_level.get("intermediate_size", 3072)),
            max_position_embeddings=int(
                top_level.get("max_position_embeddings", 40960)
            ),
            num_attention_heads=num_heads,
            num_hidden_layers=int(top_level.get("num_hidden_layers", 28)),
            num_key_value_heads=int(top_level.get("num_key_value_heads") or num_heads),
            rms_norm_eps=float(top_level.get("rms_norm_eps", 1e-6)),
            rope_theta=text_rope_theta(top_level),
            tie_word_embeddings=bool(top_level.get("tie_word_embeddings", True)),
            torch_dtype=_dtype(top_level.get("torch_dtype", top_level.get("dtype"))),
            use_sliding_window=bool(top_level.get("use_sliding_window", False)),
            vocab_size=int(top_level.get("vocab_size", 151936)),
            neuron_config=neuron_config,
        )


@dataclass
class MonkeyOCRv2VisionConfig:
    """Vision encoder config from ``vision_config``. Defaults are those of
    MonkeyOCRv2-B.

    ``embed_dim`` is the width of the ViT blocks, and ``hidden_size`` the
    output width of the merger (the text hidden size).
    """

    embed_dim: int = 768
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_channels: int = 3
    patch_size: int = 14
    spatial_merge_size: int = 2
    temporal_patch_size: int = 1
    rms_norm_eps: float = 1e-5
    use_bias: bool = False
    post_norm: bool = True
    is_causal: bool = False

    neuron_config: EncoderNeuronConfig | None = None

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_attention_heads

    @property
    def patch_dim(self) -> int:
        """The values of one flattened patch, ``C * T * P * P``."""
        return (
            self.num_channels
            * self.temporal_patch_size
            * self.patch_size
            * self.patch_size
        )

    @classmethod
    def from_hf_dict(
        cls, hf_vision: dict, neuron_config: EncoderNeuronConfig | None = None
    ) -> MonkeyOCRv2VisionConfig:
        """Build the vision config from the HF ``vision_config`` dict.

        Keys that the dataclass does not have (for example
        ``attn_implementation``) are ignored.

        Example:
            >>> MonkeyOCRv2VisionConfig.from_hf_dict({"embed_dim": 768}).head_dim
            64
        """
        names = {f.name for f in fields(cls)} - {"neuron_config"}
        return cls(
            **{k: v for k, v in hf_vision.items() if k in names},
            neuron_config=neuron_config,
        )


@dataclass
class MonkeyOCRv2Config:
    """Top-level config: the text and vision parts and the special token ids.

    Each part carries its own NeuronConfig, because the text decoder and the
    vision encoder have their own parallelism and compile settings.
    """

    text_config: MonkeyOCRv2TextConfig | None = None
    vision_config: MonkeyOCRv2VisionConfig | None = None

    image_token_id: int = 151655
    video_token_id: int = 151656
    vision_start_token_id: int = 151652
    vision_end_token_id: int = 151653
    tie_word_embeddings: bool = True

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> MonkeyOCRv2Config:
        """Build the config from the HF config and the NeuronConfigs.

        Args:
            hf_config: The HF config, a config dict, or a path to
                ``config.json``.
            text_neuron_config: The NeuronConfig of the text decoder.
            encoder_neuron_config: The EncoderNeuronConfig of the vision encoder.

        Raises:
            ValueError: If the config has no ``vision_config``.

        Example:
            >>> cfg = MonkeyOCRv2Config.from_configs("/path/to/config.json")
            >>> cfg.vision_config.hidden_size
            1024
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                top_level = json.load(f)
        else:
            top_level = _to_dict(hf_config)
        vision_dict = _to_dict(top_level.get("vision_config"))
        if not vision_dict:
            raise ValueError(
                "The MonkeyOCRv2 config has no vision_config. Supply the "
                "config.json of the checkpoint."
            )

        text_config = MonkeyOCRv2TextConfig.from_hf_dict(top_level, text_neuron_config)
        vision_config = MonkeyOCRv2VisionConfig.from_hf_dict(
            vision_dict, encoder_neuron_config
        )
        return cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=int(top_level.get("image_token_id", 151655)),
            video_token_id=int(top_level.get("video_token_id", 151656)),
            vision_start_token_id=int(top_level.get("vision_start_token_id", 151652)),
            vision_end_token_id=int(top_level.get("vision_end_token_id", 151653)),
            tie_word_embeddings=text_config.tie_word_embeddings,
        )
