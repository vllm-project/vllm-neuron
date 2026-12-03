# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Phi-4-reasoning-vision text decoder config
==========================================

The checkpoint config is flat. The top level holds the Phi-3 text fields and
the multimodal projector fields, and ``vision_config`` holds the SigLIP2 vision
fields. This folder serves the text decoder, so the config keeps only the text
fields.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _to_dict(hf_config) -> dict:
    """Return the config as a plain dict.

    Transformers 5 moves ``rope_theta`` and ``partial_rotary_factor`` into
    ``rope_parameters``. They are copied back to the top level, where the text
    config reads them.
    """
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            return json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        config_dict = hf_config.to_dict()
        rope = config_dict.get("rope_parameters") or {}
        for key in ("rope_theta", "partial_rotary_factor"):
            if config_dict.get(key) is None and rope.get(key) is not None:
                config_dict[key] = rope[key]
        rope_type = rope.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(
                f"RoPE type {rope_type!r} is not supported. Use a checkpoint "
                "with the default RoPE."
            )
        return config_dict
    if isinstance(hf_config, dict):
        return hf_config
    raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")


def _filter(cls, config_dict: dict) -> dict:
    """Keep only the keys that are fields of the dataclass ``cls``."""
    names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in config_dict.items() if k in names}
    if filtered.get("torch_dtype", 0) is None:
        del filtered["torch_dtype"]
    if "torch_dtype" not in filtered:
        dtype = config_dict.get("torch_dtype", config_dict.get("dtype"))
        if dtype is not None:
            filtered["torch_dtype"] = dtype
    if isinstance(filtered.get("torch_dtype"), str):
        filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
    return filtered


@dataclass
class Phi4SiglipTextConfig:
    """Phi-3 text decoder config. Defaults come from the 15B checkpoint."""

    hidden_size: int = 5120
    intermediate_size: int = 17920
    num_hidden_layers: int = 40
    num_attention_heads: int = 40
    num_key_value_heads: int = 10
    head_dim: int | None = None
    vocab_size: int = 100352
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    rope_scaling: dict | None = None
    partial_rotary_factor: float = 1.0
    sliding_window: int | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    bos_token_id: int = 100257
    eos_token_id: int = 100265
    pad_token_id: int = 100349
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "Phi4SiglipTextConfig":
        """Build the text config from the flat checkpoint config.

        Args:
            hf_config: The HF config object, a config dict, or a path to
                ``config.json``.
            neuron_config: NeuronConfig for the text decoder.

        Returns:
            The text decoder config.

        Example:
            >>> cfg = Phi4SiglipTextConfig.from_configs("/path/to/config.json")
            >>> cfg.num_hidden_layers, cfg.head_dim
            (40, 128)
        """
        config = cls(**_filter(cls, _to_dict(hf_config)))
        config.neuron_config = neuron_config
        return config
