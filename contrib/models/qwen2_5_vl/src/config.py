# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the Qwen2.5-VL text decoder.

This folder implements the text path of Qwen2.5-VL: the text decoder and the
LM head. The vision encoder is not implemented.

The HuggingFace checkpoint can keep the text fields flat at the top level of
``config.json`` (transformers 4.x) or in a nested ``text_config``
(transformers 5.x). The tied-embedding flag is at the top level in both
forms. This module accepts both forms.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

# The sub-configs of the top-level config. The text fields are everything else.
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
    """Return the text decoder fields of a Qwen2.5-VL config as one dict.

    The nested ``text_config`` has priority. A field that is only at the top
    level (the flat transformers 4.x form, and ``tie_word_embeddings`` in both
    forms) fills a missing or null nested field.

    Example:
        >>> text_config_dict({"hidden_size": 2048, "vision_config": {}})
        {'hidden_size': 2048}
    """
    top_level = _read_config(hf_config)
    text = top_level.get("text_config")
    if isinstance(hf_config, PretrainedConfig) and hasattr(hf_config, "text_config"):
        text = hf_config.text_config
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
    ``rope_type``. The checkpoint's ``config.json`` uses ``rope_scaling`` with
    the key ``type``. Qwen2.5-VL names its M-RoPE ``mrope`` in the second form
    and ``default`` in the first one.

    Example:
        >>> rope_type_of({"rope_scaling": {"type": "mrope"}})
        'mrope'
        >>> rope_type_of({"rope_parameters": {"type": "mrope", "rope_type": "default"}})
        'default'
    """
    for key in ("rope_parameters", "rope_scaling"):
        rope = config_dict.get(key)
        if isinstance(rope, dict):
            rope_type = rope.get("rope_type", rope.get("type"))
            if rope_type is not None:
                return rope_type
    return None


@dataclass
class Qwen2_5_VLTextConfig:
    """Text decoder config. The defaults come from Qwen2.5-VL-3B-Instruct."""

    hidden_act: str = "silu"
    hidden_size: int = 2048
    intermediate_size: int = 11008
    max_position_embeddings: int = 128000
    num_attention_heads: int = 16
    num_hidden_layers: int = 36
    num_key_value_heads: int = 2
    head_dim: int | None = None
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = True
    use_sliding_window: bool = False
    vocab_size: int = 151936
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for Qwen2.5-VL. "
                "Use a checkpoint with hidden_act 'silu'."
            )
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window=True is not supported for Qwen2.5-VL. This "
                "model implements full attention only. Use a checkpoint with "
                "use_sliding_window false, as Qwen2.5-VL-3B-Instruct has."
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
                f"Checkpoint dtype {self.torch_dtype} is not supported for "
                "Qwen2.5-VL. This model serves BF16 checkpoints only."
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "Qwen2_5_VLTextConfig":
        """Build the text decoder config from an HF config.

        Args:
            hf_config: The top-level Qwen2.5-VL config, its text config, a dict
                of one of them, or a checkpoint path.
            neuron_config: The NeuronConfig of the text decoder.

        Raises:
            ValueError: If the config has a feature that this model does not
                implement (see ``__post_init__``), or a RoPE type other than
                M-RoPE.

        Example:
            >>> cfg = Qwen2_5_VLTextConfig.from_configs({"hidden_size": 2048})
            >>> cfg.head_dim
            128
        """
        config_dict = text_config_dict(hf_config)
        rope_type = rope_type_of(config_dict)
        if rope_type not in (None, "default", "mrope"):
            raise ValueError(
                f"RoPE type {rope_type!r} is not supported for Qwen2.5-VL. Use a "
                "checkpoint with the M-RoPE of Qwen2.5-VL (rope_scaling type "
                "'mrope')."
            )

        # The M-RoPE sections (time, height, width) get the same position for
        # a text token, so M-RoPE is equal to 1D RoPE with rope_theta. The
        # sections are not needed. Drop the null fields first, so that
        # hoist_rope_parameters fills rope_theta from rope_parameters.
        config_dict = {k: v for k, v in config_dict.items() if v is not None}
        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # config.json uses "torch_dtype" (transformers 4.x) or "dtype". A null
        # dtype keeps the bfloat16 default.
        if filtered.get("torch_dtype") is None and config_dict.get("dtype"):
            filtered["torch_dtype"] = config_dict["dtype"]
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
