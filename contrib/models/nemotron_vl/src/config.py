# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Model config of the Llama-3.1-Nemotron-Nano-VL text decoder.

Adapted from ``vllm_neuron/model/llama3/config.py``. The fields describe the
Llama decoder under ``llm_config`` (``text_config``) of the checkpoint.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

#: RoPE types that ``NemotronVLRotaryEmbedding`` implements.
SUPPORTED_ROPE_TYPES = ("default", "llama3")


def text_config_dict(hf_config: PretrainedConfig | dict | str) -> dict:
    """Return the Llama decoder config of a checkpoint config as a dict.

    Accepts the ``LlamaNemotronNanoVLConfig`` of ``hf_config.py``, a
    ``LlamaConfig``, a ``config.json`` dict, or the path of a ``config.json``.
    The dtype stays a ``torch.dtype`` when the config has one.

    Example:
        >>> text_config_dict({"llm_config": {"hidden_size": 4096}})["hidden_size"]
        4096
    """
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            hf_config = json.load(f)
    if isinstance(hf_config, dict):
        for key in ("text_config", "llm_config"):
            if isinstance(hf_config.get(key), dict):
                return dict(hf_config[key])
        return dict(hf_config)
    text = hf_config.get_text_config()
    config_dict = text.to_dict()
    dtype = getattr(text, "dtype", None)
    if isinstance(dtype, torch.dtype):
        config_dict["dtype"] = dtype
    return config_dict


def _as_torch_dtype(value) -> torch.dtype | None:
    if value is None or isinstance(value, torch.dtype):
        return value
    return getattr(torch, str(value).removeprefix("torch."))


@dataclass
class NemotronVLConfig:
    """Llama decoder parameters of Llama-3.1-Nemotron-Nano-VL-8B-V1.

    The defaults are the values of the pinned checkpoint.
    """

    vocab_size: int = 128512
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    # None or {"rope_type": ..., <scaling parameters>}, the pre-transformers-5
    # ``rope_scaling`` layout.
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    # The HF ``quantization_config``, kept so that the factory can reject it.
    quantization_config: dict | None = field(default=None)

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def rope_type(self) -> str:
        """The RoPE type: ``default`` or the type of ``rope_scaling``."""
        if not self.rope_scaling:
            return "default"
        return self.rope_scaling.get("rope_type", self.rope_scaling.get("type"))

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> NemotronVLConfig:
        """Build the config from the checkpoint config and the Neuron config.

        Example:
            >>> cfg = NemotronVLConfig.from_configs(
            ...     {"llm_config": {"rope_theta": 500000.0, "rope_scaling": None}}
            ... )
            >>> cfg.rope_type, cfg.head_dim
            ('default', 128)
        """
        config_dict = hoist_rope_parameters(
            text_config_dict(hf_config), SUPPORTED_ROPE_TYPES
        )
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        values = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and k not in ("torch_dtype", "neuron_config")
        }
        if values.get("head_dim") is None:
            values.pop("head_dim", None)
        dtype = _as_torch_dtype(
            config_dict.get("dtype") or config_dict.get("torch_dtype")
        )
        if dtype is not None:
            values["torch_dtype"] = dtype
        values["neuron_config"] = neuron_config
        return cls(**values)
