# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NV-Embed config.

The HF config is a composite. ``text_config`` holds the bidirectional Mistral
backbone (32 layers, 32 Q heads / 8 KV heads, head_dim 128, hidden 4096).
``latent_attention_config`` holds the latent attention head (512 latents,
8 cross heads, a head dimension of 4096). This config flattens both into one
dataclass.

The HF backbone ignores ``sliding_window``, because its attention mask is a
padding mask only. This config therefore does not keep ``sliding_window``.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _as_dict(value: object) -> dict:
    """Return a nested sub-config as a dict. It can be a dict or a config object."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return dict(vars(value))


@dataclass
class NVEmbedConfig:
    # Bidirectional Mistral backbone
    vocab_size: int = 32000
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"

    # Latent attention head (the defaults of the HF LatentAttentionConfig)
    num_latents: int = 512
    num_cross_heads: int = 8
    latent_dim: int = 4096
    cross_hidden_dim: int = 4096
    cross_dim_head: int = 4096
    ff_mult: int = 4
    layer_norm_eps: float = 1e-5
    output_normalize: bool = True

    torch_dtype: torch.dtype = torch.float16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "NVEmbedConfig":
        """Build the config from an HF config object, a dict or a ``config.json`` path.

        Example:
            >>> cfg = NVEmbedConfig.from_configs("/path/to/NV-Embed-v2/config.json")
            >>> cfg.num_cross_heads, cfg.cross_dim_head
            (8, 4096)
        """
        top_dtype = None
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            # The to_dict() call can drop the nested config objects.
            for key in ("text_config", "latent_attention_config"):
                if getattr(hf_config, key, None) is not None:
                    config_dict[key] = _as_dict(getattr(hf_config, key))
            top_dtype = getattr(hf_config, "torch_dtype", None) or getattr(
                hf_config, "dtype", None
            )
        else:
            config_dict = dict(hf_config)

        text = hoist_rope_parameters(_as_dict(config_dict.get("text_config")))
        latent = _as_dict(config_dict.get("latent_attention_config"))
        if not text:
            raise ValueError(
                "The NV-Embed config has no text_config. Use a checkpoint that "
                "contains the bidirectional Mistral backbone config."
            )

        values = {
            k: text[k]
            for k in (
                "vocab_size",
                "hidden_size",
                "intermediate_size",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "max_position_embeddings",
                "rms_norm_eps",
                "rope_theta",
                "rope_scaling",
                "hidden_act",
            )
            if k in text
        }
        latent_keys = {
            "num_latents_value": "num_latents",
            "num_cross_heads": "num_cross_heads",
            "latent_dim": "latent_dim",
            "hidden_dim": "cross_hidden_dim",
            "cross_dim_head": "cross_dim_head",
            "output_normalize": "output_normalize",
        }
        for hf_key, field_name in latent_keys.items():
            if hf_key in latent:
                values[field_name] = latent[hf_key]

        # The top-level dtype is the checkpoint dtype. The nested text_config
        # dtype is float32 in the NV-Embed-v2 checkpoint, so do not use it.
        dtype = top_dtype or config_dict.get("torch_dtype") or config_dict.get("dtype")
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        if dtype is not None:
            values["torch_dtype"] = dtype

        if neuron_config is not None:
            values["neuron_config"] = neuron_config

        return cls(**values)
