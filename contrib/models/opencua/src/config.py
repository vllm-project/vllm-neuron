# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the OpenCUA text decoder.

This folder implements the text path of OpenCUA: the Qwen2 text decoder and
its LM head. The vision tower is not implemented.

The checkpoint's ``config.json`` nests the decoder fields in ``text_config``
(a Qwen2 config) next to ``vision_config``. A few fields, such as
``tie_word_embeddings`` and ``torch_dtype``, are also at the top level. This
module reads the nested fields and fills a missing one from the top level.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

# The sub-configs of the top-level config.
_SUB_CONFIG_KEYS = ("text_config", "vision_config")


def _to_dict(config) -> dict:
    """Return a plain dict for an HF config, a dict, or None."""
    if config is None:
        return {}
    if isinstance(config, PretrainedConfig):
        config_dict = config.to_dict()
        dtype = getattr(config, "dtype", None) or config_dict.get("torch_dtype")
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    if isinstance(config, dict):
        return dict(config)
    raise TypeError(f"Unsupported config type: {type(config)}")


def _read_config(hf_config) -> dict:
    """Return the top-level config as a dict from a config, a dict or a path."""
    if isinstance(hf_config, (str, bytes, os.PathLike)):
        path = os.fspath(hf_config)
        if os.path.isdir(path):
            path = os.path.join(path, "config.json")
        with open(path) as f:
            return json.load(f)
    return _to_dict(hf_config)


def text_config_dict(hf_config) -> dict:
    """Return the text decoder fields of an OpenCUA config as one dict.

    The nested ``text_config`` has priority. A field that is missing or null
    there is taken from the top level.

    Raises:
        ValueError: If the config has no ``text_config``.

    Example:
        >>> text_config_dict({"text_config": {"hidden_size": 3584}, "vocab_size": 8})
        {'hidden_size': 3584, 'vocab_size': 8}
    """
    top_level = _read_config(hf_config)
    text = top_level.get("text_config")
    if isinstance(hf_config, PretrainedConfig) and hasattr(hf_config, "text_config"):
        text = hf_config.text_config
    if text is None:
        raise ValueError(
            "The config has no text_config. Use the config.json of an OpenCUA "
            "checkpoint, which nests the Qwen2 decoder fields in text_config."
        )
    merged = _to_dict(text)
    for key, value in top_level.items():
        if key in _SUB_CONFIG_KEYS:
            continue
        if merged.get(key) is None:
            merged[key] = value
    return merged


def rope_type_of(config_dict: dict) -> str | None:
    """Return the RoPE type of a text config dict, or None when it has none.

    transformers 5 keeps the RoPE settings in ``rope_parameters`` with the key
    ``rope_type``. Older configs use ``rope_scaling`` with ``type`` or
    ``rope_type``.

    Example:
        >>> rope_type_of({"rope_parameters": {"rope_type": "default"}})
        'default'
        >>> rope_type_of({"rope_scaling": {"type": "yarn", "factor": 4.0}})
        'yarn'
    """
    for key in ("rope_parameters", "rope_scaling"):
        rope = config_dict.get(key)
        if isinstance(rope, dict):
            rope_type = rope.get("rope_type", rope.get("type"))
            if rope_type is not None:
                return rope_type
    return None


@dataclass
class OpenCUATextConfig:
    """Text decoder config. The defaults come from xlangai/OpenCUA-7B."""

    hidden_act: str = "silu"
    hidden_size: int = 3584
    intermediate_size: int = 18944
    max_position_embeddings: int = 128000
    num_attention_heads: int = 28
    num_hidden_layers: int = 28
    num_key_value_heads: int = 4
    head_dim: int | None = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = False
    use_sliding_window: bool = False
    vocab_size: int = 152064
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for OpenCUA. "
                "Use a checkpoint with hidden_act 'silu'."
            )
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window=True is not supported for OpenCUA. This model "
                "implements full attention only. Use a checkpoint with "
                "use_sliding_window false, as OpenCUA-7B has."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE.")
        if self.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"Checkpoint dtype {self.torch_dtype} is not supported for OpenCUA. "
                "This model serves BF16 checkpoints only."
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "OpenCUATextConfig":
        """Build the text decoder config from an HF config.

        Args:
            hf_config: The top-level OpenCUA config, a dict of it, or a
                checkpoint path.
            neuron_config: The NeuronConfig of the text decoder.

        Raises:
            ValueError: If the config has no ``text_config``, a RoPE type other
                than the default 1D RoPE, or a feature that this model does not
                implement (see ``__post_init__``).

        Example:
            >>> cfg = OpenCUATextConfig.from_configs({"text_config": {}})
            >>> cfg.head_dim, cfg.num_key_value_heads
            (128, 4)
        """
        config_dict = text_config_dict(hf_config)
        rope_type = rope_type_of(config_dict)
        if rope_type not in (None, "default"):
            raise ValueError(
                f"RoPE type {rope_type!r} is not supported for OpenCUA. Use a "
                "checkpoint with the default 1D RoPE, as OpenCUA-7B has."
            )
        layer_types = config_dict.get("layer_types")
        if layer_types and set(layer_types) != {"full_attention"}:
            raise ValueError(
                f"layer_types {sorted(set(layer_types))} is not supported for "
                "OpenCUA. This model implements full attention in every layer."
            )

        # Drop the null fields first, so that hoist_rope_parameters fills
        # rope_theta from rope_parameters (transformers 5).
        config_dict = {k: v for k, v in config_dict.items() if v is not None}
        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # config.json uses "torch_dtype"; transformers 5 uses "dtype".
        if filtered.get("torch_dtype") is None and config_dict.get("dtype"):
            filtered["torch_dtype"] = config_dict["dtype"]
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
