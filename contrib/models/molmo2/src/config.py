# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the Molmo2 text decoder.

A Molmo2 checkpoint (``model_type`` ``molmo2``) nests the text decoder config
under ``text_config``. For Molmo2-8B the decoder is a dense Qwen3-style decoder
with 36 layers, hidden size 4096, 32 Q heads and 8 KV heads of dimension 128,
an RMSNorm of each Q and K head before RoPE (``qk_norm_type`` ``qwen3``), a
SiLU gated MLP of size 12288, pre-norm residual blocks, unscaled RoPE with
theta 1e6, and an ``lm_head`` over 151,936 tokens that is not tied to the token
embedding. The token embedding has 151,936 + 128 rows (``wte.embedding`` and
``wte.new_embedding``); the 128 additional rows hold the image and video marker
tokens. This folder implements the text decoder and the ``lm_head`` only. The
vision encoder and the pooling adapter are not implemented.

The checkpoint stores FP32 weights. The model serves them in BF16, so the text
config always has the BF16 dtype.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

#: The RoPE types that this model implements.
SUPPORTED_ROPE_TYPES = ("default",)


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(obj) -> dict:
    """Return a config as a dict."""
    if isinstance(obj, PretrainedConfig):
        return obj.to_dict()
    if isinstance(obj, dict):
        return dict(obj)
    raise TypeError(f"Unsupported config type: {type(obj)}")


def select_text_config(hf_config):
    """Return the text decoder sub-config of a top-level or a text config."""
    text = _get(hf_config, "text_config")
    if text is not None:
        return text
    # A flat config already holds the text decoder fields.
    return hf_config


def rope_type_of(rope_scaling: dict | None) -> str:
    """Return the RoPE type of a ``rope_scaling`` dict ("default" for None)."""
    if not rope_scaling:
        return "default"
    return rope_scaling.get("rope_type", rope_scaling.get("type", "default"))


@dataclass
class Molmo2TextConfig:
    """Text decoder config from ``hf_config.text_config``.

    The fields match the ``text_config`` of a Molmo2 ``config.json``. The
    defaults are those of the Molmo2-8B checkpoint. ``tie_word_embeddings``
    comes from the top-level config.
    """

    additional_vocab_size: int = 128
    head_dim: int | None = 128
    hidden_act: str = "silu"
    hidden_size: int = 4096
    intermediate_size: int = 12288
    layer_norm_eps: float = 1e-6
    max_position_embeddings: int = 36864
    norm_after: bool = False
    num_attention_heads: int = 32
    num_hidden_layers: int = 36
    num_key_value_heads: int | None = 8
    qk_norm_type: str = "qwen3"
    qkv_bias: bool = False
    rope_scaling: dict | None = None
    rope_scaling_layers: list[int] | None = None
    rope_theta: float = 1000000.0
    use_qk_norm: bool = True
    vocab_size: int = 151936
    tie_word_embeddings: bool = False
    #: The serving dtype. The checkpoint stores FP32 weights, and the loader
    #: casts them to this dtype.
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for the Molmo2 "
                "text decoder. Use a checkpoint with hidden_act 'silu'."
            )
        if self.norm_after:
            raise ValueError(
                "norm_after=True (post-norm blocks) is not supported for the "
                "Molmo2 text decoder. Use a checkpoint with norm_after=False."
            )
        if not self.use_qk_norm or self.qk_norm_type != "qwen3":
            raise ValueError(
                f"use_qk_norm={self.use_qk_norm} with qk_norm_type="
                f"{self.qk_norm_type!r} is not supported. This model implements "
                "the per-head QK RMSNorm only (use_qk_norm=True, qk_norm_type "
                "'qwen3')."
            )
        if self.qkv_bias:
            raise ValueError(
                "qkv_bias=True is not supported. This model has no projection "
                "bias. Use a checkpoint with qkv_bias=False."
            )
        if self.rope_type not in SUPPORTED_ROPE_TYPES or self.rope_scaling_layers:
            raise ValueError(
                f"RoPE type {self.rope_type!r} (rope_scaling_layers="
                f"{self.rope_scaling_layers}) is not supported for the Molmo2 text "
                "decoder. This model implements unscaled RoPE only."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=True is not supported. This model loads the "
                "separate lm_head.weight of the checkpoint."
            )
        if self.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"Text dtype {self.torch_dtype} is not supported. This model "
                "serves the text decoder in bfloat16."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )

    @property
    def rope_type(self) -> str:
        """The RoPE type of the checkpoint ("default" when it sets none)."""
        return rope_type_of(self.rope_scaling)

    @property
    def embedding_rows(self) -> int:
        """Rows of the token embedding: the base and the additional vocabulary."""
        return self.vocab_size + (self.additional_vocab_size or 0)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "Molmo2TextConfig":
        """Build the text decoder config from an HF config.

        Args:
            hf_config: The top-level ``molmo2`` config, a dict of it, its text
                config (dict or config), or a checkpoint path (a
                ``config.json`` or the directory that holds it).
            neuron_config: The NeuronConfig for the text decoder.

        Raises:
            ValueError: If the config has a feature that this model does not
                implement (see ``__post_init__``).

        Example:
            >>> cfg = Molmo2TextConfig.from_configs("/path/to/checkpoint")  # doctest: +SKIP
            >>> cfg.num_key_value_heads  # doctest: +SKIP
            8
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)

        top_tie = _get(hf_config, "tie_word_embeddings")
        text = select_text_config(hf_config)
        text_dict = _to_dict(text)
        # transformers 5 can keep the RoPE settings in rope_parameters and write
        # null top-level keys. Drop the nulls, so that the hoist fills them.
        for key in ("rope_theta", "rope_scaling"):
            if text_dict.get(key) is None:
                text_dict.pop(key, None)
        config_dict = hoist_rope_parameters(text_dict, SUPPORTED_ROPE_TYPES)

        field_names = {f.name for f in fields(cls)} - {"torch_dtype", "neuron_config"}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}
        # The top-level config owns tie_word_embeddings.
        if text is not hf_config and top_tie is not None:
            filtered["tie_word_embeddings"] = bool(top_tie)
        # A null in config.json keeps the dataclass default.
        for key in ("head_dim", "tie_word_embeddings", "rope_theta"):
            if filtered.get(key) is None:
                filtered.pop(key, None)
        # The legacy "type" key duplicates "rope_type".
        if filtered.get("rope_scaling"):
            scaling = dict(filtered["rope_scaling"])
            scaling.setdefault("rope_type", scaling.get("type", "default"))
            scaling.pop("type", None)
            filtered["rope_scaling"] = scaling

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)


__all__ = [
    "SUPPORTED_ROPE_TYPES",
    "Molmo2TextConfig",
    "rope_type_of",
    "select_text_config",
]
