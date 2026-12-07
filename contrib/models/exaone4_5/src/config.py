# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
EXAONE 4.5 text decoder config
==============================

``config.json`` of an EXAONE 4.5 checkpoint (``Exaone4_5_ForConditionalGeneration``)
nests the text decoder in ``text_config`` and the vision tower in
``vision_config``. This folder serves the text decoder only, so the config
reads ``text_config`` and the top-level ``tie_word_embeddings``, and it ignores
``vision_config``.

The fields match the HuggingFace ``Exaone4Config`` (transformers builds the
``text_config`` of an EXAONE 4.5 checkpoint as an ``Exaone4Config``). The
defaults are the values of ``LGAI-EXAONE/EXAONE-4.5-33B``.
"""

import json
import os
from dataclasses import dataclass, field, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"

#: The RoPE types that ``Exaone4_5RotaryEmbedding`` implements.
SUPPORTED_ROPE_TYPES = ("llama3", "default")


def _fold_rope_parameters(config_dict: dict) -> dict | None:
    """Fold a raw ``rope_scaling`` and ``rope_theta`` into one ``rope_parameters``.

    transformers 5 gives ``rope_parameters``. A raw ``config.json`` keeps the
    older ``rope_scaling`` key (with ``rope_theta`` inside it in the 33B
    checkpoint), so this function makes the two paths give one result.

    Example:
        >>> _fold_rope_parameters({"rope_scaling": {"rope_type": "llama3",
        ...     "factor": 16.0, "rope_theta": 1e6}})["rope_theta"]
        1000000.0
    """
    rope_parameters = config_dict.get("rope_parameters")
    if rope_parameters:
        return dict(rope_parameters)
    rope_scaling = config_dict.get("rope_scaling")
    rope_theta = config_dict.get("rope_theta")
    if not rope_scaling and rope_theta is None:
        return None
    rope_parameters = dict(rope_scaling) if rope_scaling else {}
    if rope_theta is not None:
        rope_parameters.setdefault("rope_theta", rope_theta)
    rope_parameters.setdefault("rope_type", "default")
    return rope_parameters


def _config_dict(hf_config) -> dict:
    """Return a config object or dict as a plain dict."""
    if isinstance(hf_config, PretrainedConfig):
        config_dict = hf_config.to_dict()
        dtype = getattr(hf_config, "dtype", None) or getattr(
            hf_config, "torch_dtype", None
        )
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    if isinstance(hf_config, dict):
        return dict(hf_config)
    raise TypeError(
        f"Unsupported config type {type(hf_config).__name__}. Give a "
        "PretrainedConfig, a dict or the path of config.json."
    )


def _from_dict(cls, config_dict: dict, neuron_config: NeuronConfig | None):
    """Build ``cls`` from the keys of ``config_dict`` that are dataclass fields.

    Adapted from ``_from_hf_sub_config`` in
    ``vllm_neuron/model/qwen3_vl/config.py``: keep the dataclass fields, map
    the HF ``dtype`` key to ``torch_dtype``, turn a dtype string into a
    ``torch.dtype`` and attach the NeuronConfig.
    """
    names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in config_dict.items() if k in names}
    if filtered.get("torch_dtype") is None and config_dict.get("dtype") is not None:
        filtered["torch_dtype"] = config_dict["dtype"]
    if filtered.get("torch_dtype") is None:
        filtered.pop("torch_dtype", None)
    if isinstance(filtered.get("torch_dtype"), str):
        filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
    filtered["neuron_config"] = neuron_config
    return cls(**filtered)


@dataclass
class Exaone4_5TextConfig:
    """Config of the EXAONE 4.5 text decoder.

    The layers follow ``layer_types``: a ``sliding_attention`` layer uses
    sliding-window attention with RoPE, and a ``full_attention`` layer uses
    full causal attention with no position embedding (NoPE). The 33B
    checkpoint repeats three sliding layers and one full layer.
    """

    attention_dropout: float = 0.0
    bos_token_id: int = 1
    eos_token_id: int = 53
    pad_token_id: int = 0
    head_dim: int | None = None
    hidden_act: str = "silu"
    hidden_size: int = 5120
    intermediate_size: int = 27392
    max_position_embeddings: int = 262144
    num_attention_heads: int = 40
    num_hidden_layers: int = 64
    num_key_value_heads: int = 8
    rms_norm_eps: float = 1e-5
    rope_parameters: dict = field(
        default_factory=lambda: {
            "rope_type": "llama3",
            "rope_theta": 1000000.0,
            "factor": 16.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        }
    )
    sliding_window: int | None = 4096
    sliding_window_pattern: str | int | None = "LLLG"
    layer_types: list[str] | None = None
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    vocab_size: int = 153600

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.layer_types is None:
            self.layer_types = self._default_layer_types()
        self.layer_types = list(self.layer_types)
        self._validate()

    def _default_layer_types(self) -> list[str]:
        """Return the HF ``Exaone4Config`` default layer types.

        A string pattern such as ``"LLLG"`` gives its length as the period, and
        the last layer of each period is a full-attention layer.
        """
        if self.sliding_window is None:
            return [FULL_ATTENTION] * self.num_hidden_layers
        pattern = self.sliding_window_pattern
        period = len(pattern) if isinstance(pattern, str) else int(pattern or 1)
        return [
            SLIDING_ATTENTION if (i + 1) % period != 0 else FULL_ATTENTION
            for i in range(self.num_hidden_layers)
        ]

    def _validate(self) -> None:
        """Reject the settings that the text decoder does not implement."""
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries, but the model "
                f"has {self.num_hidden_layers} layers. Give one entry for each layer."
            )
        unknown = sorted(set(self.layer_types) - {SLIDING_ATTENTION, FULL_ATTENTION})
        if unknown:
            raise ValueError(
                f"Layer types {unknown} are not supported. Use "
                f"{SLIDING_ATTENTION!r} or {FULL_ATTENTION!r}."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. The EXAONE 4.5 "
                "MLP is a SiLU gated MLP."
            )
        rope_type = (self.rope_parameters or {}).get("rope_type", "default")
        if rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"rope_type {rope_type!r} is not supported. Use one of "
                f"{SUPPORTED_ROPE_TYPES}."
            )
        if self.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"The checkpoint dtype is {self.torch_dtype}. This model runs in "
                "bfloat16 only."
            )

    def is_sliding_layer(self, layer_idx: int) -> bool:
        """Return True if the layer uses sliding-window attention with RoPE."""
        return (
            self.sliding_window is not None
            and self.layer_types[layer_idx] == SLIDING_ATTENTION
        )

    def uses_rope(self, layer_idx: int) -> bool:
        """Return True if the layer applies RoPE.

        HF applies RoPE on each sliding layer. If the config has no sliding
        window, HF applies RoPE on every layer.
        """
        return self.sliding_window is None or self.is_sliding_layer(layer_idx)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "Exaone4_5TextConfig":
        """Build the text decoder config.

        Args:
            hf_config: The checkpoint config: a ``PretrainedConfig``, a dict or
                the path of ``config.json``. A config with a ``text_config``
                gives that sub-config; any other config is read as the text
                config itself.
            neuron_config: The NeuronConfig of the text decoder.

        Example:
            >>> cfg = Exaone4_5TextConfig.from_configs("/path/to/config.json")
            >>> cfg.is_sliding_layer(0), cfg.is_sliding_layer(3)
            (True, False)
        """
        if isinstance(hf_config, (str, os.PathLike)):
            with open(hf_config) as f:
                hf_config = json.load(f)
        top_level = _config_dict(hf_config)
        text = top_level.get("text_config")
        if text is None:
            text_dict = top_level
        else:
            text_dict = _config_dict(text)
            # tie_word_embeddings is a top-level key of config.json.
            if "tie_word_embeddings" in top_level:
                text_dict["tie_word_embeddings"] = top_level["tie_word_embeddings"]
        rope_parameters = _fold_rope_parameters(text_dict)
        if rope_parameters is not None:
            text_dict["rope_parameters"] = rope_parameters
        return _from_dict(cls, text_dict, neuron_config)
