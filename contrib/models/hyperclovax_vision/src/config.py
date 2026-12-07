# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the HyperCLOVAX-SEED-Vision text decoder.

A HyperCLOVAX-SEED-Vision checkpoint (``model_type`` ``hyperclovax_vlm``)
nests the text decoder config under ``text_config``. For
HyperCLOVAX-SEED-Vision-Instruct-3B the decoder is a dense Llama decoder
(``model_type`` ``llama``) with 32 layers, hidden size 3072, 24 Q heads and 8
KV heads of dimension 128, a SiLU gated MLP of size 7168, RMSNorm, unscaled
RoPE with theta 1e8 and an ``lm_head`` tied to the token embedding. This folder
implements the text decoder and the ``lm_head`` only. The SigLIP vision tower,
the C-Abstractor projector and the image newline embedding are not
implemented.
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
    """Return a config as a dict, with its dtype under ``torch_dtype``."""
    if isinstance(obj, PretrainedConfig):
        config_dict = obj.to_dict()
        dtype = getattr(obj, "dtype", None) or config_dict.get("torch_dtype")
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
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


def _to_dtype(value) -> torch.dtype | None:
    if value is None or isinstance(value, torch.dtype):
        return value
    return getattr(torch, str(value).removeprefix("torch."))


@dataclass
class HCXTextConfig:
    """Text decoder config from ``hf_config.text_config`` (Llama).

    The fields match the HuggingFace ``LlamaConfig``, plus ``logits_scaling``
    of the HyperCLOVAX checkpoints. The defaults are those of the
    HyperCLOVAX-SEED-Vision-Instruct-3B checkpoint.
    """

    model_type: str = "llama"
    hidden_act: str = "silu"
    hidden_size: int = 3072
    intermediate_size: int = 7168
    max_position_embeddings: int = 131072
    num_attention_heads: int = 24
    num_hidden_layers: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 100000000.0
    rope_scaling: dict | None = None
    attention_bias: bool = False
    mlp_bias: bool = False
    logits_scaling: float = 1.0
    tie_word_embeddings: bool = True
    vocab_size: int = 110592
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.model_type != "llama":
            raise ValueError(
                f"The HyperCLOVAX-SEED-Vision text model type is "
                f"{self.model_type!r}. Only 'llama' is supported. Use a checkpoint "
                "with a Llama text decoder."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for the "
                "HyperCLOVAX-SEED-Vision text decoder. Use a checkpoint with "
                "hidden_act 'silu'."
            )
        if self.rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"RoPE type {self.rope_type!r} is not supported for the "
                "HyperCLOVAX-SEED-Vision text decoder. This model implements "
                "unscaled RoPE only."
            )
        for name in ("attention_bias", "mlp_bias"):
            if getattr(self, name):
                raise ValueError(
                    f"{name}=True is not supported. This model has no projection "
                    f"bias. Use a checkpoint with {name}=False."
                )
        if float(self.logits_scaling) != 1.0:
            raise ValueError(
                f"logits_scaling {self.logits_scaling} is not supported. This "
                "model implements logits_scaling 1.0 only."
            )
        if not self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=False is not supported. The lm_head of this "
                "model loads the token embedding, as the checkpoint has no "
                "separate lm_head tensor."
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

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "HCXTextConfig":
        """Build the text decoder config from an HF config.

        Args:
            hf_config: The top-level ``hyperclovax_vlm`` config, its text
                config, a dict of one of them, or a checkpoint path (a
                ``config.json`` or the directory that holds it).
            neuron_config: The NeuronConfig for the text decoder.

        Raises:
            ValueError: If the config has a feature that this model does not
                implement (see ``__post_init__``).

        Example:
            >>> cfg = HCXTextConfig.from_configs("/path/to/checkpoint")  # doctest: +SKIP
            >>> cfg.num_key_value_heads  # doctest: +SKIP
            8
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)

        top_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        text_dict = _to_dict(select_text_config(hf_config))
        # transformers 5 keeps the RoPE settings in rope_parameters and writes
        # null top-level keys. Drop the nulls, so that the hoist fills them.
        for key in ("rope_theta", "rope_scaling"):
            if text_dict.get(key) is None:
                text_dict.pop(key, None)
        config_dict = hoist_rope_parameters(text_dict, SUPPORTED_ROPE_TYPES)

        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # config.json uses "torch_dtype" or "dtype". A null dtype falls back to
        # the dtype of the top-level config, then to the bfloat16 default.
        dtype = filtered.get("torch_dtype") or config_dict.get("dtype") or top_dtype
        filtered["torch_dtype"] = _to_dtype(dtype) or torch.bfloat16
        # A null in config.json keeps the dataclass default.
        for key in ("head_dim", "tie_word_embeddings", "rope_theta", "logits_scaling"):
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
    "HCXTextConfig",
    "rope_type_of",
    "select_text_config",
]
