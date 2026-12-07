# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the Voxtral text decoder.

The HF ``VoxtralConfig`` nests a Llama ``text_config`` (the text decoder) and
a Whisper-style ``audio_config`` (the audio encoder). This folder serves the
text decoder only, so the config reads ``text_config`` and checks that the
decoder implements each of its settings.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(hf_config) -> dict:
    """Return an HF config (dict or PretrainedConfig) as a plain dict."""
    if isinstance(hf_config, PretrainedConfig):
        config_dict = hf_config.to_dict()
        dtype = getattr(hf_config, "dtype", None)
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    if isinstance(hf_config, dict):
        return dict(hf_config)
    raise TypeError(f"Unsupported config type: {type(hf_config)}")


def check_tp_layout(
    num_attention_heads: int,
    num_key_value_heads: int,
    intermediate_size: int,
    vocab_size: int,
    tp_size: int,
) -> None:
    """Reject a TP degree that the head, MLP or vocabulary sharding cannot use.

    Each rank holds ``num_attention_heads / tp_size`` Q heads. With
    ``tp_size`` at most ``num_key_value_heads``, each rank holds
    ``num_key_value_heads / tp_size`` KV heads. With a larger ``tp_size``,
    each KV head is copied to ``tp_size / num_key_value_heads`` ranks.

    Raises:
        ValueError: If ``tp_size`` does not divide the Q heads, the MLP
            intermediate size or the vocabulary, or if the KV heads and
            ``tp_size`` do not divide one into the other.

    Example:
        >>> check_tp_layout(32, 8, 8192, 131072, 8)
    """
    if tp_size < 1:
        raise ValueError(f"The TP size must be at least 1, not {tp_size}.")
    checks = [
        ("num_attention_heads", num_attention_heads),
        ("intermediate_size", intermediate_size),
        ("vocab_size", vocab_size),
    ]
    for name, value in checks:
        if value % tp_size != 0:
            raise ValueError(
                f"The Voxtral text decoder cannot shard {name}={value} on TP "
                f"{tp_size}. Use a TP size that divides {value}."
            )
    if tp_size <= num_key_value_heads:
        ok = num_key_value_heads % tp_size == 0
    else:
        ok = tp_size % num_key_value_heads == 0
    if not ok:
        raise ValueError(
            f"The Voxtral text decoder cannot shard num_key_value_heads="
            f"{num_key_value_heads} on TP {tp_size}. Use a TP size that divides "
            f"the KV heads, or a multiple of them."
        )


@dataclass
class VoxtralTextConfig:
    """Llama text decoder config from ``text_config`` of the HF config.

    The defaults are the values of the Voxtral-Mini-3B-2507 checkpoint.
    """

    attention_bias: bool = False
    head_dim: int = 128
    hidden_act: str = "silu"
    hidden_size: int = 3072
    intermediate_size: int = 8192
    max_position_embeddings: int = 131072
    mlp_bias: bool = False
    num_attention_heads: int = 32
    num_hidden_layers: int = 30
    num_key_value_heads: int = 8
    rms_norm_eps: float = 1e-05
    rope_theta: float = 100000000.0
    rope_scaling: dict | None = None
    sliding_window: int | None = None
    tie_word_embeddings: bool = False
    vocab_size: int = 131072
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_act != "silu":
            raise ValueError(
                f"Voxtral text hidden_act {self.hidden_act!r} is not supported. "
                "Use a checkpoint with hidden_act 'silu'."
            )
        if self.attention_bias or self.mlp_bias:
            raise ValueError(
                "The Voxtral text decoder has no attention bias and no MLP bias. "
                "Use a checkpoint with attention_bias and mlp_bias set to false."
            )
        if self.rope_scaling is not None and self.rope_scaling.get(
            "rope_type", self.rope_scaling.get("type", "default")
        ) not in ("default", None):
            raise ValueError(
                f"Voxtral rope_scaling {self.rope_scaling!r} is not supported. "
                "Only the default RoPE is implemented."
            )
        if self.sliding_window is not None:
            raise ValueError(
                f"Voxtral sliding_window={self.sliding_window} is not supported. "
                "The decoder implements full attention only."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "Voxtral tie_word_embeddings=True is not supported. The model "
                "loads the separate language_model.lm_head.weight."
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "VoxtralTextConfig":
        """Build the text decoder config from the HF Voxtral config.

        Args:
            hf_config: The HF ``VoxtralConfig``, its dict, a config.json path,
                or a checkpoint directory.
            neuron_config: The NeuronConfig of the text decoder.

        Example:
            >>> config = VoxtralTextConfig.from_configs("/path/to/checkpoint")
            >>> config.num_hidden_layers
            30
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        hf_text = _get(hf_config, "text_config")
        if hf_text is None:
            raise ValueError(
                "The Voxtral config has no text_config. Use the HF-format "
                "config.json (config_format='hf')."
            )

        config_dict = hoist_rope_parameters(_to_dict(hf_text))
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # config.json uses "dtype" in newer files. A null value keeps the default.
        if "torch_dtype" not in filtered and config_dict.get("dtype") is not None:
            filtered["torch_dtype"] = config_dict["dtype"]
        if filtered.get("torch_dtype") is None:
            filtered.pop("torch_dtype", None)
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])

        # The top-level config can also tie the head to the embedding.
        if _get(hf_config, "tie_word_embeddings", False):
            filtered["tie_word_embeddings"] = True

        return cls(**filtered, neuron_config=neuron_config)
