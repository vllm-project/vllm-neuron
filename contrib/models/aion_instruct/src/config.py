# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Aion Instruct model config
==========================

``AionInstructConfig`` holds the fields of an ``AionInstructForCausalLM``
checkpoint that the Neuron model uses, and it refuses the settings that the
model does not implement. ``from_configs`` reads a transformers config (the
class of ``hf_config.py`` or the checkpoint's own class), a ``config.json``
dict or the path of ``config.json``, and all of them give the same config.
"""

import json
import os
from dataclasses import dataclass, field, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .hf_config import (
    ATTENTION_LAYER_TYPES,
    DEFAULT_ROPE_THETA,
    FULL_ATTENTION,
    SLIDING_ATTENTION,
    nest_rope_parameters,
)

#: The RoPE types that ``model.AionInstructRotaryEmbedding`` implements for
#: each layer type.
SUPPORTED_ROPE_TYPES = {
    FULL_ATTENTION: ("default", "yarn"),
    SLIDING_ATTENTION: ("default",),
}
#: The YaRN keys that the RoPE tables read. Any other key is refused.
YARN_KEYS = {
    "rope_type",
    "rope_theta",
    "factor",
    "original_max_position_embeddings",
    "beta_fast",
    "beta_slow",
    "attention_factor",
    "mscale",
    "mscale_all_dim",
    "truncate",
}


def _config_dict(hf_config) -> dict:
    """Return a config object or a dict as a plain dict."""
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


@dataclass
class AionInstructConfig:
    """Config of the Aion Instruct decoder.

    The defaults are the values of ``microsoft/Aion-1.0-Instruct-2.3B``.
    ``layer_types`` gives the attention type of each layer: a
    ``sliding_attention`` layer attends to the last ``sliding_window`` keys,
    and a ``full_attention`` layer to every earlier key. ``rope_parameters``
    has one RoPE dict for each layer type in use.
    """

    vocab_size: int = 200029
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 28
    num_attention_heads: int = 24
    num_key_value_heads: int | None = 8
    head_dim: int | None = 128
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    sliding_window: int | None = 2048
    layer_types: list[str] | None = None
    rope_parameters: dict | None = None
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = field(default=None, compare=False)

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.layer_types is None:
            self.layer_types = [FULL_ATTENTION] * self.num_hidden_layers
        self.layer_types = list(self.layer_types)
        if isinstance(self.torch_dtype, str):
            self.torch_dtype = getattr(torch, self.torch_dtype)
        self.rope_parameters = nest_rope_parameters(
            self.rope_parameters, self.layer_types, DEFAULT_ROPE_THETA
        )
        self._validate()

    def _validate(self) -> None:
        """Reject the settings that the Neuron model does not implement."""
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries, but the model "
                f"has {self.num_hidden_layers} layers. Give one entry for each layer."
            )
        unknown = sorted(set(self.layer_types) - set(ATTENTION_LAYER_TYPES))
        if unknown:
            raise ValueError(
                f"Layer types {unknown} are not supported. Use "
                f"{SLIDING_ATTENTION!r} or {FULL_ATTENTION!r}."
            )
        if SLIDING_ATTENTION in self.layer_types and not self.sliding_window:
            raise ValueError(
                "The config has sliding-attention layers but no sliding_window. "
                "Give the window size of those layers."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. The Aion "
                "Instruct MLP is a SiLU gated MLP."
            )
        if self.attention_bias:
            raise ValueError(
                "attention_bias=True is not supported. The Q, K, V and O "
                "projections have no bias."
            )
        for layer_type, params in self.rope_parameters.items():
            rope_type = params.get("rope_type", "default")
            if rope_type not in SUPPORTED_ROPE_TYPES[layer_type]:
                raise ValueError(
                    f"rope_type {rope_type!r} on the {layer_type} layers is not "
                    f"supported. Use one of {SUPPORTED_ROPE_TYPES[layer_type]}."
                )
            if params.get("partial_rotary_factor", 1.0) != 1.0:
                raise ValueError(
                    f"partial_rotary_factor {params['partial_rotary_factor']} on "
                    f"the {layer_type} layers is not supported. RoPE rotates the "
                    "whole head."
                )
            extra = sorted(set(params) - YARN_KEYS - {"partial_rotary_factor"})
            if rope_type == "yarn" and extra:
                raise ValueError(
                    f"The YaRN parameters {extra} on the {layer_type} layers are "
                    "not supported."
                )
        if self.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"The checkpoint dtype is {self.torch_dtype}. This model runs in "
                "bfloat16 only."
            )

    def is_sliding_layer(self, layer_idx: int) -> bool:
        """Return True if the layer uses sliding-window attention."""
        return self.layer_types[layer_idx] == SLIDING_ATTENTION

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "AionInstructConfig":
        """Build the config of the Neuron model.

        Args:
            hf_config: The checkpoint config: a ``PretrainedConfig``, a dict or
                the path of ``config.json``.
            neuron_config: The NeuronConfig of the model.

        Example:
            >>> cfg = AionInstructConfig.from_configs("/path/to/config.json")
            >>> cfg.layer_types[:3]
            ['sliding_attention', 'sliding_attention', 'full_attention']
        """
        if isinstance(hf_config, (str, os.PathLike)):
            with open(hf_config) as f:
                hf_config = json.load(f)
        config_dict = _config_dict(hf_config)
        # A legacy rope_scaling / rope_theta pair folds into rope_parameters,
        # as the checkpoint's configuration code does.
        rope_parameters = config_dict.get("rope_scaling") or config_dict.get(
            "rope_parameters"
        )
        layer_types = config_dict.get("layer_types") or [FULL_ATTENTION] * (
            config_dict.get("num_hidden_layers", cls.num_hidden_layers)
        )
        config_dict["rope_parameters"] = nest_rope_parameters(
            rope_parameters,
            layer_types,
            config_dict.get("rope_theta") or DEFAULT_ROPE_THETA,
        )
        names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in names}
        if filtered.get("torch_dtype") is None and config_dict.get("dtype"):
            filtered["torch_dtype"] = config_dict["dtype"]
        if filtered.get("torch_dtype") is None:
            filtered.pop("torch_dtype", None)
        filtered["neuron_config"] = neuron_config
        return cls(**filtered)
