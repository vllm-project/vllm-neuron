# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GLM-OCR text decoder config.

The HuggingFace ``config.json`` of GLM-OCR nests a ``text_config`` (the GLM
text decoder) and a ``vision_config`` (the vision encoder). This folder serves
the text decoder only, so the config reads ``text_config`` and the top-level
``tie_word_embeddings``. The vision fields are not read.

The checks in ``__post_init__`` reject a configuration that the model does not
implement, so that it fails at construction rather than giving wrong output.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

#: The RoPE types that the model implements.
SUPPORTED_ROPE_TYPES = ("default",)


def _split_hf_config(hf_config: PretrainedConfig | dict | str) -> tuple[dict, dict]:
    """Return the top-level dict and the ``text_config`` dict of an HF config.

    Args:
        hf_config: A HuggingFace ``PretrainedConfig``, a ``config.json`` dict,
            or the path of a ``config.json`` file or of a checkpoint directory.

    Raises:
        TypeError: If ``hf_config`` has none of these types.
        ValueError: If the config has no ``text_config``.
    """
    if isinstance(hf_config, (str, os.PathLike)):
        path = os.fspath(hf_config)
        if os.path.isdir(path):
            path = os.path.join(path, "config.json")
        with open(path) as f:
            hf_config = json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        top = hf_config.to_dict()
        text = getattr(hf_config, "text_config", None)
        text = text.to_dict() if isinstance(text, PretrainedConfig) else text
    elif isinstance(hf_config, dict):
        top = hf_config
        text = hf_config.get("text_config")
    else:
        raise TypeError(
            f"Unsupported hf_config type {type(hf_config).__name__}. Pass a "
            "PretrainedConfig, a config.json dict or a config.json path."
        )
    if not isinstance(text, dict):
        raise ValueError(
            "The GLM-OCR config has no text_config. Use the config.json of a "
            "GLM-OCR checkpoint (model_type 'glm_ocr')."
        )
    return top, text


@dataclass
class GlmOcrTextConfig:
    """Config of the GLM-OCR text decoder.

    The defaults are the values of ``zai-org/GLM-OCR``.
    """

    hidden_size: int = 1536
    intermediate_size: int = 4608
    num_hidden_layers: int = 16
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 59392
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 131072
    hidden_act: str = "silu"
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    rope_theta: float = 10000.0
    rope_type: str = "default"
    partial_rotary_factor: float = 1.0
    mrope_section: list[int] = field(default_factory=lambda: [16, 24, 24])
    # The checkpoint stores this many multi-token prediction layers after the
    # last decoder layer. The model does not load them.
    num_nextn_predict_layers: int = 0
    # The model computes in BF16, the dtype of the checkpoint.
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        self.mrope_section = list(self.mrope_section)

        if self.attention_bias:
            raise ValueError(
                "GLM-OCR attention_bias=True is not supported. The model has no "
                "Q, K or V bias. Use a checkpoint with attention_bias=False."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"GLM-OCR hidden_act={self.hidden_act!r} is not supported. Only "
                "'silu' is implemented."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "GLM-OCR tie_word_embeddings=True is not supported. The model loads "
                "the separate lm_head.weight of the checkpoint."
            )
        if self.rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"GLM-OCR rope_type={self.rope_type!r} is not supported. Only "
                f"{SUPPORTED_ROPE_TYPES} is implemented."
            )
        if self.partial_rotary_factor != 1.0:
            raise ValueError(
                f"GLM-OCR partial_rotary_factor={self.partial_rotary_factor} is not "
                "supported. Only full rotation (1.0) is implemented."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"GLM-OCR head_dim={self.head_dim} is odd. RoPE needs an even head_dim."
            )
        if sum(self.mrope_section) * 2 != self.head_dim:
            raise ValueError(
                f"GLM-OCR mrope_section={self.mrope_section} does not cover head_dim "
                f"{self.head_dim}. The sections must sum to head_dim // 2."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads={self.num_attention_heads} is not a multiple "
                f"of num_key_value_heads={self.num_key_value_heads}."
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> GlmOcrTextConfig:
        """Build the text decoder config from the HF config of GLM-OCR.

        Args:
            hf_config: The HF ``GlmOcrConfig``, its ``config.json`` dict, or the
                path of a ``config.json`` file or of a checkpoint directory.
            neuron_config: The NeuronConfig of the model runner.

        Example:
            >>> config = GlmOcrTextConfig.from_configs(  # doctest: +SKIP
            ...     "/path/to/GLM-OCR", NeuronConfig())
            >>> config.num_hidden_layers  # doctest: +SKIP
            16
        """
        top, text = _split_hf_config(hf_config)
        text = hoist_rope_parameters(text, SUPPORTED_ROPE_TYPES)
        rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
        defaults = cls()

        def get(name: str):
            value = text.get(name)
            return getattr(defaults, name) if value is None else value

        # config.json keeps tie_word_embeddings at the top level.
        tie = top.get("tie_word_embeddings")
        if tie is None:
            tie = text.get("tie_word_embeddings", False)

        return cls(
            hidden_size=get("hidden_size"),
            intermediate_size=get("intermediate_size"),
            num_hidden_layers=get("num_hidden_layers"),
            num_attention_heads=get("num_attention_heads"),
            num_key_value_heads=get("num_key_value_heads"),
            head_dim=text.get("head_dim"),
            vocab_size=get("vocab_size"),
            rms_norm_eps=get("rms_norm_eps"),
            max_position_embeddings=get("max_position_embeddings"),
            hidden_act=get("hidden_act"),
            attention_bias=bool(text.get("attention_bias", False)),
            tie_word_embeddings=bool(tie),
            rope_theta=float(get("rope_theta")),
            rope_type=rope.get("rope_type", rope.get("type", "default")),
            partial_rotary_factor=float(rope.get("partial_rotary_factor", 1.0)),
            mrope_section=list(rope.get("mrope_section", defaults.mrope_section)),
            num_nextn_predict_layers=int(text.get("num_nextn_predict_layers") or 0),
            neuron_config=neuron_config,
        )
