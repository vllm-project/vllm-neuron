# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qianfan-OCR Text Config
=======================

Qianfan-OCR keeps its Qwen3 text decoder in the nested ``text_config`` of
``config.json``, next to an InternViT ``vision_config`` and the projector
settings (``downsample_ratio``, ``ps_version``) at the top level. This module
reads the text decoder only: the folder implements the text decoder and the
LM head, and the vision tower and the projector are not part of it.

The checkpoint keeps ``tie_word_embeddings`` at the top level of
``config.json``. It is false, and the checkpoint stores a separate LM head.

<-- MODEL-SPECIFIC: every field here is a Qianfan-OCR text field.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

#: The only RoPE type that this model implements.
SUPPORTED_ROPE_TYPES = ("default",)


def _to_dict(config: Any) -> dict:
    """Return a plain dict for an HF config object, a dict, or a config path."""
    if config is None:
        return {}
    if isinstance(config, (str, bytes)):
        with open(config) as f:
            return json.load(f)
    if isinstance(config, PretrainedConfig):
        return config.to_dict()
    if isinstance(config, dict):
        return dict(config)
    raise TypeError(
        f"Config type {type(config).__name__} is not supported. Supply a "
        "PretrainedConfig, a dict, or a path to config.json."
    )


def split_hf_config(hf_config: PretrainedConfig | dict | str) -> tuple[dict, dict]:
    """Return the top-level dict and the ``text_config`` dict of a Qianfan-OCR config.

    Example:
        >>> top, text = split_hf_config({"text_config": {"hidden_size": 2560}})
        >>> text["hidden_size"]
        2560
    """
    top = _to_dict(hf_config)
    if isinstance(hf_config, PretrainedConfig):
        text = _to_dict(getattr(hf_config, "text_config", None))
    else:
        text = _to_dict(top.get("text_config"))
    if not text:
        raise ValueError(
            "The config has no text_config. Supply the config.json of a "
            "Qianfan-OCR checkpoint."
        )
    return top, text


def rope_settings(config_dict: dict) -> tuple[str, dict]:
    """Return the RoPE type and the RoPE settings dict of a text config.

    The settings are in ``rope_scaling`` (``config.json``, transformers 4) or
    in ``rope_parameters`` (transformers 5).

    Example:
        >>> rope_settings({"rope_scaling": None, "rope_theta": 5000000})
        ('default', {})
        >>> rope_settings({"rope_parameters": {"rope_type": "default", "rope_theta": 5e6}})
        ('default', {'rope_type': 'default', 'rope_theta': 5000000.0})
    """
    for key in ("rope_parameters", "rope_scaling"):
        settings = config_dict.get(key)
        if isinstance(settings, dict) and settings:
            rope_type = settings.get("rope_type", settings.get("type", "default"))
            return str(rope_type), dict(settings)
    return "default", {}


@dataclass
class QianfanOCRTextConfig:
    """Text decoder config of Qianfan-OCR. Defaults are those of baidu/Qianfan-OCR."""

    vocab_size: int = 153678
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    tie_word_embeddings: bool = False
    # The compute dtype. The checkpoint stores BF16 weights; the loader casts
    # any other stored dtype to this one.
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "QianfanOCRTextConfig":
        """Build the text config from a Qianfan-OCR HF config and check it.

        Args:
            hf_config: The HF config object, a dict, or a path to config.json.
            neuron_config: The NeuronConfig of the text decoder.

        Returns:
            A QianfanOCRTextConfig.

        Raises:
            ValueError: If the config has a feature that this model does not
                implement.

        Example:
            >>> cfg = QianfanOCRTextConfig.from_configs("/path/to/Qianfan-OCR/config.json")
            >>> cfg.num_key_value_heads
            8
        """
        top, text = split_hf_config(hf_config)
        text = hoist_rope_parameters(text, SUPPORTED_ROPE_TYPES)
        check_text_config(top, text)

        num_heads = int(text["num_attention_heads"])
        hidden_size = int(text["hidden_size"])
        return cls(
            vocab_size=int(text["vocab_size"]),
            hidden_size=hidden_size,
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            num_attention_heads=num_heads,
            num_key_value_heads=int(text.get("num_key_value_heads") or num_heads),
            head_dim=int(text.get("head_dim") or hidden_size // num_heads),
            max_position_embeddings=int(
                text.get("max_position_embeddings", cls.max_position_embeddings)
            ),
            rms_norm_eps=float(text.get("rms_norm_eps", cls.rms_norm_eps)),
            rope_theta=float(text.get("rope_theta", cls.rope_theta)),
            tie_word_embeddings=tied_embeddings(top, text),
            torch_dtype=torch.bfloat16,
            neuron_config=neuron_config,
        )


def tied_embeddings(top: dict, text: dict) -> bool:
    """Return ``tie_word_embeddings``: the top-level value, else the text one.

    Example:
        >>> tied_embeddings({"tie_word_embeddings": False}, {})
        False
    """
    if "tie_word_embeddings" in top:
        return bool(top["tie_word_embeddings"])
    return bool(text.get("tie_word_embeddings", False))


def check_text_config(top: dict[str, Any], text: dict[str, Any]) -> None:
    """Reject the text settings that this model does not implement.

    The model implements the Qwen3 text decoder of Qianfan-OCR: SiLU MLP, no
    attention bias, full causal attention on every layer, the default RoPE
    with no scaling, and a separate LM head.

    Raises:
        ValueError: For an unsupported setting, with the field that caused it.

    Example:
        >>> check_text_config({}, {"model_type": "qwen3", "hidden_act": "silu"})
    """
    if top.get("quantization_config") or text.get("quantization_config"):
        raise ValueError(
            "Qianfan-OCR on Neuron does not support quantized checkpoints. The "
            "config has a quantization_config. Use the BF16 checkpoint."
        )
    model_type = text.get("model_type", "qwen3")
    if model_type != "qwen3":
        raise ValueError(
            f"text_config model_type {model_type!r} is not supported. "
            "Qianfan-OCR on Neuron implements the 'qwen3' text decoder."
        )
    hidden_act = text.get("hidden_act", "silu")
    if hidden_act != "silu":
        raise ValueError(
            f"hidden_act {hidden_act!r} is not supported. Qianfan-OCR on Neuron "
            "implements 'silu'."
        )
    if text.get("attention_bias", False):
        raise ValueError(
            "attention_bias is set. Qianfan-OCR on Neuron implements the "
            "attention projections without a bias."
        )
    if text.get("use_sliding_window", False):
        raise ValueError(
            "use_sliding_window is set. Qianfan-OCR on Neuron implements full "
            "causal attention on every layer. Use a checkpoint without a "
            "sliding window."
        )
    rope_type, rope = rope_settings(text)
    if rope_type not in SUPPORTED_ROPE_TYPES:
        raise ValueError(
            f"RoPE type {rope_type!r} is not supported. Qianfan-OCR on Neuron "
            "implements the default RoPE."
        )
    factor = rope.get("factor")
    if factor not in (None, 1, 1.0):
        raise ValueError(
            f"RoPE scaling factor {factor} is not supported. Qianfan-OCR on "
            "Neuron implements unscaled RoPE."
        )
    if tied_embeddings(top, text):
        raise ValueError(
            "tie_word_embeddings is set. Qianfan-OCR on Neuron loads the "
            "separate LM head of the checkpoint (language_model.lm_head.weight)."
        )
