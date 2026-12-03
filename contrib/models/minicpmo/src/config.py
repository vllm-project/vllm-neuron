# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the MiniCPM-o 2.6 text decoder.

The HF ``MiniCPMOConfig`` is a ``Qwen2Config`` subclass: the fields of the
Qwen2 text decoder are at the top level, next to the ``vision_config``,
``audio_config`` and ``tts_config`` sub-configs. This folder implements the
text decoder and its ``lm_head`` only, so the config reads the top-level
fields and ignores the sub-configs.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _to_dict(obj) -> dict:
    """Return a plain dict of an HF config object or dict."""
    if isinstance(obj, PretrainedConfig):
        config_dict = obj.to_dict()
        dtype = getattr(obj, "dtype", None) or config_dict.get("torch_dtype")
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    if isinstance(obj, dict):
        return dict(obj)
    raise TypeError(f"Unsupported config type: {type(obj)}")


def rope_type_of(config_dict: dict) -> str | None:
    """Return the RoPE type of a config dict, or None when it has none.

    transformers 5 keeps the RoPE settings in ``rope_parameters``. Older
    configs use ``rope_scaling``, with the key ``rope_type`` or ``type``.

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
class MiniCPMOTextConfig:
    """Qwen2 text decoder config. Defaults are those of MiniCPM-o 2.6."""

    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    head_dim: int | None = None
    vocab_size: int = 151700
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    use_sliding_window: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. The MiniCPM-o "
                "text MLP uses silu only."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=True is not supported. This model loads the "
                "separate llm.lm_head.weight tensor."
            )
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window=True is not supported. This model implements "
                "full attention only."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "MiniCPMOTextConfig":
        """Build the text decoder config from an HF config.

        Args:
            hf_config: The HF ``MiniCPMOConfig``, its ``config.json`` as a
                dict, a ``config.json`` path, or a checkpoint directory.
            neuron_config: The NeuronConfig of the text decoder.

        Raises:
            ValueError: If the config has a feature that this model does not
                implement (see ``__post_init__``), or a RoPE type other than
                ``default``.
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)

        config_dict = _to_dict(hf_config)
        rope_type = rope_type_of(config_dict)
        if rope_type not in (None, "default"):
            raise ValueError(
                f"RoPE type {rope_type!r} is not supported for the MiniCPM-o text "
                "decoder. Use a checkpoint with the default RoPE."
            )

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # config.json can write "dtype" in place of "torch_dtype". A null dtype
        # keeps the bfloat16 default.
        if filtered.get("torch_dtype") is None and config_dict.get("dtype"):
            filtered["torch_dtype"] = config_dict["dtype"]
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if filtered.get("torch_dtype") is None:
            filtered.pop("torch_dtype", None)
        for key in ("tie_word_embeddings", "use_sliding_window", "head_dim"):
            if filtered.get(key) is None:
                filtered.pop(key, None)
        # The RoPE type is checked above, so the model uses the default RoPE
        # with rope_theta.
        filtered["rope_scaling"] = None

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
