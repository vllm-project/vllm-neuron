# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Orion Config
============

<-- MODEL-SPECIFIC: All fields in this config are Orion-specific.

Orion-14B-Base has 40 layers, hidden size 5120, 40 query heads and 40 KV heads
(multi-head attention) of size 128, a SiLU gated MLP of size 15360, an
84608-entry vocabulary and an untied LM head. Its config differs from the
Llama config in these places:

- Each norm is a LayerNorm with a weight and a bias. The config calls its
  epsilon ``rms_norm_eps``; the HF modeling code passes that value to
  ``nn.LayerNorm``.
- ``attention_bias`` selects a bias on the Q, K, V and O projections. The
  released checkpoint sets it to False, and the factory refuses True.
- The model type and the remote-code ``auto_map``, which this config ignores.

RoPE is the default rotate-half RoPE with ``rope_theta`` 10000 and no scaling.
transformers 5 writes the plain RoPE of a config as
``{"rope_type": "default", "rope_theta": ...}``, under ``rope_scaling`` and
``rope_parameters``. ``normalize_rope_config`` turns that form back into
``rope_scaling=None``, so that only a real scaling reaches the factory check.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

# Keys of a RoPE settings dict that do not change the default RoPE.
_PLAIN_ROPE_KEYS = frozenset({"rope_type", "type", "rope_theta"})


def normalize_rope_config(config_dict: dict) -> dict:
    """Return the config dict with a plain RoPE settings dict removed.

    ``rope_theta`` moves to the top level. A settings dict of the default type
    with no other key becomes ``rope_scaling=None``. A dict with another type
    or a scaling key stays in ``rope_scaling``, so that the factory can refuse
    it.

    Args:
        config_dict: The HF config as a dict.

    Returns:
        A new dict.

    Example:
        >>> d = normalize_rope_config(
        ...     {"rope_scaling": {"rope_type": "default", "rope_theta": 10000.0}}
        ... )
        >>> d["rope_scaling"], d["rope_theta"]
        (None, 10000.0)
    """
    out = hoist_rope_parameters(config_dict)
    for key in ("rope_parameters", "rope_scaling"):
        settings = out.get(key)
        if not isinstance(settings, dict):
            continue
        if out.get("rope_theta") is None and settings.get("rope_theta") is not None:
            out["rope_theta"] = settings["rope_theta"]
        rope_type = settings.get("rope_type", settings.get("type", "default"))
        if rope_type == "default" and set(settings) <= _PLAIN_ROPE_KEYS:
            if key == "rope_scaling":
                out["rope_scaling"] = None
        elif key == "rope_parameters" and out.get("rope_scaling") is None:
            out["rope_scaling"] = {
                k: v for k, v in settings.items() if k != "rope_theta"
            }
    if out.get("rope_theta") is None:
        out.pop("rope_theta", None)
    return out


@dataclass
class OrionConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (Orion-14B-Base defaults)
    vocab_size: int = 84608
    hidden_size: int = 5120
    intermediate_size: int = 15360
    num_hidden_layers: int = 40
    num_attention_heads: int = 40
    num_key_value_heads: int = 40
    head_dim: int | None = None
    max_position_embeddings: int = 4096
    # LayerNorm epsilon. The HF config uses the name rms_norm_eps.
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    pretraining_tp: int = 1
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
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
    ) -> "OrionConfig":
        """Build the config from an HF config, a config dict or a config.json path.

        Example:
            >>> cfg = OrionConfig.from_configs({"rope_theta": 10000.0})
            >>> cfg.head_dim, cfg.rope_scaling
            (128, None)
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            hf_dtype = getattr(hf_config, "torch_dtype", None) or getattr(
                hf_config, "dtype", None
            )
            if hf_dtype is not None:
                config_dict["torch_dtype"] = hf_dtype
        else:
            config_dict = dict(hf_config)

        # transformers >= 5 can write the dtype under the key "dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = normalize_rope_config(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if filtered.get("torch_dtype") is None:
            filtered.pop("torch_dtype", None)
        for key in ("attention_bias", "tie_word_embeddings"):
            if filtered.get(key) is None:
                filtered.pop(key, None)

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config

        return cls(**filtered)
