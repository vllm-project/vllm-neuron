# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the Molmo text decoder.

The ``config.json`` of a Molmo checkpoint holds the fields of the text decoder
only. The checkpoint's remote code builds the vision backbone with fixed
values, and this folder does not implement it. ``MolmoTextConfig`` keeps the
decoder fields that the model of this folder uses and rejects the values that
the model does not implement.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

# The checkpoint dtypes that the loader casts to the BF16 compute dtype.
_SUPPORTED_CHECKPOINT_DTYPES = (torch.float32, torch.bfloat16)


def _to_dict(hf_config) -> dict:
    """Return an HF config (object, dict, file or directory) as a dict."""
    if isinstance(hf_config, (str, bytes, os.PathLike)):
        path = os.fspath(hf_config)
        if os.path.isdir(path):
            path = os.path.join(path, "config.json")
        with open(path) as f:
            return json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        config_dict = hf_config.to_dict()
        dtype = getattr(hf_config, "dtype", None) or config_dict.get("torch_dtype")
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    if isinstance(hf_config, dict):
        return dict(hf_config)
    raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")


def _to_dtype(value) -> torch.dtype | None:
    if value is None or isinstance(value, torch.dtype):
        return value
    name = str(value).removeprefix("torch.")
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown checkpoint dtype {value!r}.")
    return dtype


@dataclass
class MolmoTextConfig:
    """Text decoder config. The defaults are those of Molmo-7B-D-0924."""

    hidden_size: int = 3584
    # HF ``ff_proj`` has 2 * (intermediate_size // 2) output rows: the up
    # branch in the first half and the gate branch in the second half.
    intermediate_size: int = 37888
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    head_dim: int = 128
    layer_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 4096
    vocab_size: int = 152064
    embedding_size: int = 152064
    # The compute dtype. The checkpoint stores FP32 weights, and the loader
    # casts each weight to this dtype.
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    @property
    def mlp_branch_size(self) -> int:
        """Width of one SwiGLU branch (up or gate)."""
        return self.intermediate_size // 2

    def __post_init__(self):
        if self.intermediate_size % 2 != 0:
            raise ValueError(
                f"intermediate_size ({self.intermediate_size}) is not even. "
                "Molmo ff_proj holds the up branch and the gate branch, so the "
                "value must be even."
            )
        if self.head_dim * self.num_attention_heads != self.hidden_size:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) is not num_attention_heads "
                f"({self.num_attention_heads}) * head_dim ({self.head_dim})."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"Compute dtype {self.torch_dtype} is not supported. The Molmo "
                "text decoder of this folder computes in bfloat16."
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "MolmoTextConfig":
        """Build the text config from an HF Molmo config.

        Raises:
            ValueError: If the config sets a feature that this model does not
                implement.

        Example:
            >>> cfg = MolmoTextConfig.from_configs({"hidden_size": 3584})
            >>> cfg.mlp_branch_size
            18944
        """
        config_dict = hoist_rope_parameters(_to_dict(hf_config))

        unsupported = {
            "layer_norm_type": ("rms", config_dict.get("layer_norm_type", "rms")),
            "norm_after": (False, bool(config_dict.get("norm_after", False))),
            "attention_layer_norm": (
                False,
                bool(config_dict.get("attention_layer_norm", False)),
            ),
            "clip_qkv": (None, config_dict.get("clip_qkv")),
            "qkv_bias": (True, bool(config_dict.get("qkv_bias", True))),
            "weight_tying": (False, bool(config_dict.get("weight_tying", False))),
            "tie_word_embeddings": (
                False,
                bool(config_dict.get("tie_word_embeddings", False)),
            ),
            "rope_scaling": (None, config_dict.get("rope_scaling")),
        }
        for key, (expected, value) in unsupported.items():
            if value != expected:
                raise ValueError(
                    f"{key}={value!r} is not supported by the Molmo text decoder "
                    f"of this folder. It implements {key}={expected!r} only."
                )

        num_heads = config_dict.get("num_attention_heads", cls.num_attention_heads)
        hidden = config_dict.get("hidden_size", cls.hidden_size)
        vocab_size = config_dict.get("vocab_size", cls.vocab_size)
        embedding_size = config_dict.get("embedding_size") or vocab_size
        if embedding_size != vocab_size:
            raise ValueError(
                f"embedding_size ({embedding_size}) differs from vocab_size "
                f"({vocab_size}). The LM head of this folder gives vocab_size "
                "logits and needs the two values to be equal."
            )

        checkpoint_dtype = _to_dtype(config_dict.get("torch_dtype"))
        if (
            checkpoint_dtype is not None
            and checkpoint_dtype not in _SUPPORTED_CHECKPOINT_DTYPES
        ):
            raise ValueError(
                f"Checkpoint dtype {checkpoint_dtype} is not supported. Use a "
                "float32 or bfloat16 checkpoint."
            )

        values = {
            "hidden_size": hidden,
            "intermediate_size": config_dict.get(
                "intermediate_size", cls.intermediate_size
            ),
            "num_hidden_layers": config_dict.get(
                "num_hidden_layers", cls.num_hidden_layers
            ),
            "num_attention_heads": num_heads,
            "num_key_value_heads": config_dict.get("num_key_value_heads") or num_heads,
            "head_dim": hidden // num_heads,
            "layer_norm_eps": config_dict.get("layer_norm_eps", cls.layer_norm_eps),
            "rope_theta": float(config_dict.get("rope_theta", cls.rope_theta)),
            "max_position_embeddings": config_dict.get(
                "max_position_embeddings", cls.max_position_embeddings
            ),
            "vocab_size": vocab_size,
            "embedding_size": embedding_size,
        }
        return cls(**values, neuron_config=neuron_config)


__all__ = ["MolmoTextConfig"]
