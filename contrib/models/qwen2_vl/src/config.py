# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qwen2-VL text decoder config
============================

The config of the Qwen2-VL text decoder, which is the part of
``Qwen2VLForConditionalGeneration`` that this folder implements. The fields
come from the ``text_config`` object of the HuggingFace Qwen2-VL config (or
from the top level of ``config.json``, which repeats them). The vision config
is not read: the model takes text input only.

The module uses duck typing for the HuggingFace config object, so it does not
import transformers.
"""

import json
from dataclasses import dataclass, field, fields
from typing import Any

import torch

from vllm_neuron.model.neuron_config import NeuronConfig

#: RoPE types of a Qwen2-VL checkpoint that mean the plain M-RoPE with
#: sections. ``mrope`` is the older name in ``config.json``; transformers maps
#: it to ``default``.
SUPPORTED_ROPE_TYPES = ("default", "mrope")


def _to_dict(hf_sub_config: Any) -> dict:
    """Convert a config object or a dict to a plain dict."""
    if isinstance(hf_sub_config, dict):
        return dict(hf_sub_config)
    if hasattr(hf_sub_config, "to_dict"):
        config_dict = hf_sub_config.to_dict()
        dtype = getattr(hf_sub_config, "torch_dtype", None) or getattr(
            hf_sub_config, "dtype", None
        )
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    raise TypeError(f"Config type {type(hf_sub_config)} is not supported.")


def _split_hf_config(hf_config: Any) -> tuple[dict, dict]:
    """Return ``(top_level, text)`` dicts of an HF config, a dict or a path.

    ``config.json`` holds the text fields at the top level and again in
    ``text_config``. The HF config object of transformers 5 holds them in
    ``text_config`` only.
    """
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            top_level = json.load(f)
    elif isinstance(hf_config, dict):
        top_level = dict(hf_config)
    elif hasattr(hf_config, "to_dict"):
        top_level = _to_dict(hf_config)
        text = (
            hf_config.get_text_config()
            if hasattr(hf_config, "get_text_config")
            else getattr(hf_config, "text_config", hf_config)
        )
        return top_level, _to_dict(text)
    else:
        raise TypeError(f"hf_config type {type(hf_config)} is not supported.")
    text = top_level.get("text_config") or top_level
    return top_level, _to_dict(text)


@dataclass
class Qwen2VLTextConfig:
    """Text decoder config of Qwen2-VL.

    The defaults are from the MinerU2.5-Pro 1.2B checkpoint (Qwen2-VL).
    The Q, K and V projections have a bias. The O projection has no bias.
    """

    head_dim: int | None = None
    hidden_act: str = "silu"
    hidden_size: int = 896
    intermediate_size: int = 4864
    max_position_embeddings: int = 8192
    num_attention_heads: int = 14
    num_hidden_layers: int = 24
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    mrope_section: list[int] = field(default_factory=lambda: [8, 12, 12])
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16
    vocab_size: int = 151936

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

    def _post_from_dict(self, config_dict: dict) -> None:
        """Read the RoPE fields and reject what the model does not implement."""
        # transformers 5 gives rope_parameters. config.json gives rope_theta
        # and rope_scaling. Read the two formats.
        rope = config_dict.get("rope_parameters") or {}
        scaling = config_dict.get("rope_scaling") or {}
        theta = rope.get("rope_theta", config_dict.get("rope_theta"))
        if theta is not None:
            self.rope_theta = float(theta)
        section = rope.get("mrope_section") or scaling.get("mrope_section")
        if section is not None:
            self.mrope_section = list(section)
        rope_type = (
            rope.get("rope_type")
            or scaling.get("rope_type")
            or scaling.get("type")
            or "default"
        )
        if rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"RoPE type {rope_type!r} is not supported. The model implements "
                "the Qwen2-VL M-RoPE with sections (rope_type 'default')."
            )
        if sum(self.mrope_section) != self.head_dim // 2:
            raise ValueError(
                f"The sum of mrope_section {self.mrope_section} is not equal to "
                f"head_dim // 2 ({self.head_dim // 2}). Correct the model config."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. The text MLP "
                "implements SiLU (SwiGLU)."
            )
        if config_dict.get("use_sliding_window"):
            raise ValueError(
                "use_sliding_window is true. The model implements full attention "
                "in every layer. Use a checkpoint with use_sliding_window false."
            )

    @classmethod
    def from_configs(
        cls, hf_config: Any, neuron_config: NeuronConfig | None = None
    ) -> "Qwen2VLTextConfig":
        """Build the text config from the HF config of the checkpoint.

        Args:
            hf_config: HF config object, a ``config.json`` path, or a dict.
            neuron_config: NeuronConfig of the text decoder.
        """
        top_level, config_dict = _split_hf_config(hf_config)
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # config.json uses "dtype". The dataclass uses "torch_dtype".
        if filtered.get("torch_dtype") is None:
            filtered["torch_dtype"] = config_dict.get("dtype") or top_level.get("dtype")
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if filtered.get("torch_dtype") is None:
            filtered.pop("torch_dtype", None)

        # tie_word_embeddings is at the top level of config.json.
        if "tie_word_embeddings" in top_level:
            filtered["tie_word_embeddings"] = bool(top_level["tie_word_embeddings"])
        # The top level of config.json can set use_sliding_window too.
        if top_level.get("use_sliding_window"):
            config_dict = {**config_dict, "use_sliding_window": True}

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config

        obj = cls(**filtered)
        obj._post_from_dict(config_dict)
        return obj
