# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Cosmos3 Text Config
===================

The Cosmos3 ``config.json`` (``model_type`` ``cosmos3_omni``) nests the
fields of its text decoder under ``text_config`` (``model_type``
``qwen3_vl_text``), next to a Qwen3-VL ``vision_config`` and the training
settings of the whole model under ``model``. This module reads the text
fields only: the folder implements the text decoder, and the vision tower is
not part of it.

The text decoder declares M-RoPE (``mrope_section`` ``[24, 20, 20]``,
interleaved). A text token gets the same position on the three M-RoPE axes
(time, height and width), so for text input M-RoPE is equal to 1D RoPE with
``rope_theta``, whatever the section layout. The model of this folder computes
1D RoPE, and the config keeps ``mrope_section`` only to check it.

<-- MODEL-SPECIFIC: every field here is a Cosmos3 text field.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

#: RoPE types that this model implements. The checkpoint declares the
#: ``default`` type with ``mrope_section``; M-RoPE reduces to the default RoPE
#: frequencies for text.
SUPPORTED_ROPE_TYPES = ("default",)


def _plain_dict(hf_config: PretrainedConfig | dict | str) -> dict:
    """Return a plain dict for an HF config object, a dict, or a config path."""
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            return json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        return hf_config.to_dict()
    if isinstance(hf_config, dict):
        return dict(hf_config)
    raise TypeError(
        f"Config type {type(hf_config).__name__} is not supported. Supply a "
        "PretrainedConfig, a dict, or a path to config.json."
    )


def text_config_dict(hf_config: PretrainedConfig | dict | str) -> dict:
    """Return the text decoder fields of a Cosmos3 config as one dict.

    The result is the ``text_config`` dict with the top-level
    ``tie_word_embeddings`` and ``quantization_config`` added, the two
    top-level fields that change the text decoder.

    Raises:
        ValueError: If the config has no ``text_config``.

    Example:
        >>> d = text_config_dict({"text_config": {"hidden_size": 8}, "tie_word_embeddings": False})
        >>> d["hidden_size"], d["tie_word_embeddings"]
        (8, False)
    """
    top = _plain_dict(hf_config)
    text = top.get("text_config")
    if isinstance(text, PretrainedConfig):
        text = text.to_dict()
    if not isinstance(text, dict):
        raise ValueError(
            "The config has no text_config. Supply the config.json of a Cosmos3 "
            "checkpoint (model_type cosmos3_omni)."
        )
    out = dict(text)
    out["tie_word_embeddings"] = bool(top.get("tie_word_embeddings", False))
    if top.get("quantization_config"):
        out["quantization_config"] = top["quantization_config"]
    return out


def rope_settings(config_dict: dict) -> tuple[str, dict]:
    """Return the RoPE type and the RoPE settings dict of a text config.

    The settings are in ``rope_parameters`` (transformers 5) or in
    ``rope_scaling`` (``config.json``). The type is in ``rope_type`` or in
    the older key ``type``.

    Example:
        >>> rope_settings({"rope_scaling": {"rope_type": "default", "mrope_section": [24, 20, 20]}})
        ('default', {'rope_type': 'default', 'mrope_section': [24, 20, 20]})
        >>> rope_settings({"rope_theta": 5e6})
        ('default', {})
    """
    for key in ("rope_parameters", "rope_scaling"):
        settings = config_dict.get(key)
        if isinstance(settings, dict) and settings:
            rope_type = settings.get("rope_type", settings.get("type", "default"))
            return str(rope_type), dict(settings)
    return "default", {}


@dataclass
class Cosmos3TextConfig:
    """Text decoder config of Cosmos3. Defaults are those of Cosmos3-Nano."""

    vocab_size: int = 151936
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    mrope_section: list[int] = field(default_factory=lambda: [24, 20, 20])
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
    ) -> "Cosmos3TextConfig":
        """Build the text config from a Cosmos3 HF config and check it.

        Args:
            hf_config: The HF config object, a dict, or a path to config.json.
            neuron_config: The NeuronConfig of the text decoder.

        Returns:
            A Cosmos3TextConfig.

        Raises:
            ValueError: If the config has a feature that this model does not
                implement.

        Example:
            >>> cfg = Cosmos3TextConfig.from_configs("/path/to/Cosmos3-Nano/config.json")
            >>> cfg.num_key_value_heads
            8
        """
        text = hoist_rope_parameters(text_config_dict(hf_config), SUPPORTED_ROPE_TYPES)
        check_text_config(text)

        num_heads = int(text["num_attention_heads"])
        hidden_size = int(text["hidden_size"])
        head_dim = int(text.get("head_dim") or hidden_size // num_heads)
        _, rope = rope_settings(text)
        theta = text.get("rope_theta", rope.get("rope_theta", cls.rope_theta))
        mrope_section = list(rope.get("mrope_section") or [])
        if mrope_section and sum(mrope_section) != head_dim // 2:
            raise ValueError(
                f"mrope_section {mrope_section} sums to {sum(mrope_section)}, but "
                f"head_dim {head_dim} has {head_dim // 2} frequencies. Supply the "
                "original Cosmos3 config.json."
            )

        return cls(
            vocab_size=int(text["vocab_size"]),
            hidden_size=hidden_size,
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            num_attention_heads=num_heads,
            num_key_value_heads=int(text.get("num_key_value_heads") or num_heads),
            head_dim=head_dim,
            max_position_embeddings=int(
                text.get("max_position_embeddings", cls.max_position_embeddings)
            ),
            rms_norm_eps=float(text.get("rms_norm_eps", cls.rms_norm_eps)),
            rope_theta=float(theta),
            mrope_section=mrope_section,
            tie_word_embeddings=bool(text["tie_word_embeddings"]),
            torch_dtype=torch.bfloat16,
            neuron_config=neuron_config,
        )


def check_text_config(config_dict: dict[str, Any]) -> None:
    """Reject the text settings that this model does not implement.

    The model implements the Cosmos3-Nano text decoder: SiLU MLP, no attention
    bias, full causal attention on every layer, and the default RoPE
    frequencies (M-RoPE reduces to them for text).

    Raises:
        ValueError: For an unsupported setting, with the field that caused it.

    Example:
        >>> check_text_config({"hidden_act": "silu", "attention_bias": False})
    """
    if config_dict.get("quantization_config"):
        raise ValueError(
            "Cosmos3 on Neuron does not support quantized checkpoints. The config "
            "has a quantization_config. Use the BF16 checkpoint."
        )
    hidden_act = config_dict.get("hidden_act", "silu")
    if hidden_act != "silu":
        raise ValueError(
            f"hidden_act {hidden_act!r} is not supported. Cosmos3 on Neuron "
            "implements 'silu'."
        )
    if config_dict.get("attention_bias", False):
        raise ValueError(
            "attention_bias is set. Cosmos3 on Neuron implements the attention "
            "projections without a bias."
        )
    if config_dict.get("use_sliding_window", False) or config_dict.get(
        "sliding_window"
    ):
        raise ValueError(
            "The text config sets a sliding window. Cosmos3 on Neuron implements "
            "full causal attention on every layer."
        )
    rope_type, rope = rope_settings(config_dict)
    if rope_type not in SUPPORTED_ROPE_TYPES:
        raise ValueError(
            f"RoPE type {rope_type!r} is not supported. Cosmos3 on Neuron "
            f"implements {SUPPORTED_ROPE_TYPES}."
        )
    factor = rope.get("factor")
    if factor not in (None, 1, 1.0):
        raise ValueError(
            f"RoPE scaling factor {factor} is not supported. Cosmos3 on Neuron "
            "implements unscaled RoPE."
        )
