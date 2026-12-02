# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the InternVL3 text decoder.

An InternVL3 checkpoint (``model_type`` ``internvl``) nests the text decoder
config under ``text_config``. For InternVL3-1B the decoder is a dense Qwen2
decoder (``model_type`` ``qwen2``). This folder implements the text decoder and
the ``lm_head`` only. The InternViT vision tower and the multimodal projector
are not implemented.

The text decoder runs at a padded hidden size (``hidden_size_padded``): the
fused NKI kernels shard the hidden size in tiles of 128 over the LNC cores, and
the 896 of InternVL3-1B is 7 tiles, which does not divide by an LNC degree of
2. The model adds zero columns from ``hidden_size`` to ``hidden_size_padded``.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

#: The text decoder pads its hidden size to a multiple of this value.
TEXT_HIDDEN_ALIGN = 256

#: RoPE types that this model computes as unscaled RoPE. HF dynamic NTK
#: scaling changes the frequencies only for a sequence longer than
#: ``max_position_embeddings``, and the factory rejects a ``max_model_len``
#: above that length.
SUPPORTED_ROPE_TYPES = ("default", "dynamic")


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
class InternVLTextConfig:
    """Text decoder config from ``hf_config.text_config`` (Qwen2).

    The fields match the HuggingFace ``Qwen2Config``. The defaults are those
    of the InternVL3-1B checkpoint.
    """

    hidden_act: str = "silu"
    hidden_size: int = 896
    intermediate_size: int = 4864
    max_position_embeddings: int = 32768
    model_type: str = "qwen2"
    num_attention_heads: int = 14
    num_hidden_layers: int = 24
    num_key_value_heads: int = 2
    head_dim: int | None = None
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    sliding_window: int | None = None
    use_sliding_window: bool = False
    tie_word_embeddings: bool = False
    vocab_size: int = 151674
    torch_dtype: torch.dtype = torch.bfloat16
    # The device hidden size. The model adds zero columns from hidden_size to
    # this size. None selects the next multiple of TEXT_HIDDEN_ALIGN.
    hidden_size_padded: int | None = None

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_size_padded is None:
            self.hidden_size_padded = (
                -(-self.hidden_size // TEXT_HIDDEN_ALIGN) * TEXT_HIDDEN_ALIGN
            )
        if self.model_type != "qwen2":
            raise ValueError(
                f"The InternVL text model type is {self.model_type!r}. Only "
                "'qwen2' is supported. Use an InternVL3 checkpoint with a Qwen2 "
                "text decoder."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for the InternVL "
                "text decoder. Use a checkpoint with hidden_act 'silu'."
            )
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window=True is not supported for the InternVL text "
                "decoder. This model implements full attention only."
            )
        if self.rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"RoPE type {self.rope_type!r} is not supported for the InternVL "
                f"text decoder. Use a checkpoint with a RoPE type in "
                f"{SUPPORTED_ROPE_TYPES}."
            )
        if self.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"Checkpoint dtype {self.torch_dtype} is not supported. This model "
                "serves the BF16 weights of a bfloat16 checkpoint."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.hidden_size_padded < self.hidden_size:
            raise ValueError(
                f"hidden_size_padded {self.hidden_size_padded} is smaller than "
                f"hidden_size {self.hidden_size}. Set hidden_size_padded to "
                "hidden_size or larger."
            )

    @property
    def rope_type(self) -> str:
        """The RoPE type of the checkpoint ("default" when it sets none)."""
        return rope_type_of(self.rope_scaling)

    @property
    def unscaled_rope_max_len(self) -> int:
        """The longest sequence for which this model's unscaled RoPE is exact.

        With the default RoPE it is ``max_position_embeddings``. With dynamic
        NTK scaling, HF changes the frequencies only above the original
        maximum length, which defaults to ``max_position_embeddings``.
        """
        if self.rope_type == "dynamic":
            return int(
                self.rope_scaling.get(
                    "original_max_position_embeddings", self.max_position_embeddings
                )
            )
        return self.max_position_embeddings

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "InternVLTextConfig":
        """Build the text decoder config from an HF config.

        Args:
            hf_config: The top-level InternVL config, its text config, a dict
                of one of them, or a checkpoint path (a ``config.json`` or the
                directory that holds it).
            neuron_config: The NeuronConfig for the text decoder.

        Raises:
            ValueError: If the config has a feature that this model does not
                implement (see ``__post_init__``).

        Example:
            >>> cfg = InternVLTextConfig.from_configs("/path/to/InternVL3-1B-hf")  # doctest: +SKIP
            >>> cfg.hidden_size_padded  # doctest: +SKIP
            1024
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
        for key in (
            "head_dim",
            "tie_word_embeddings",
            "use_sliding_window",
            "sliding_window",
            "rope_theta",
        ):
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
    "TEXT_HIDDEN_ALIGN",
    "InternVLTextConfig",
    "rope_type_of",
    "select_text_config",
]
