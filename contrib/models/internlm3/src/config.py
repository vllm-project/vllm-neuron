# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
InternLM3 Config
================

<-- MODEL-SPECIFIC: All fields in this config are InternLM3-specific.

InternLM3 (for example internlm3-8b-instruct) has the Llama decoder. Its config
differs from the Llama config in three places:

- The bias flags are ``qkv_bias`` (Q, K and V projections) and ``bias`` (the
  O, gate, up and down projections). The released checkpoint sets both to
  False, and the factory refuses True.
- RoPE uses dynamic NTK scaling (``rope_scaling["rope_type"] == "dynamic"``).
  The HF model changes the RoPE base only for a sequence that is longer than
  ``max_position_embeddings``; for a shorter sequence it is the default RoPE
  with ``rope_theta``. ``default_rope_max_positions`` gives that limit, and
  the factory refuses a ``max_model_len`` above it.
- The model type and the remote-code ``auto_map``, which this config ignores.

A transformers 5 config keeps the RoPE settings under ``rope_parameters``.
``hoist_rope_parameters`` of ``vllm_neuron.model.config_utils`` moves them to
the ``rope_theta`` and ``rope_scaling`` fields before the dataclass filters the
dict.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

# "dynamic" is exact with the default tables up to default_rope_max_positions.
SUPPORTED_ROPE_TYPES = ("default", "dynamic")


@dataclass
class InternLM3Config:
    # <-- MODEL-SPECIFIC: Architecture parameters (internlm3-8b-instruct defaults)
    vocab_size: int = 128512
    hidden_size: int = 4096
    intermediate_size: int = 10240
    num_hidden_layers: int = 48
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int | None = 128
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_theta: float = 50000000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    qkv_bias: bool = False
    bias: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        self.rope_theta = float(self.rope_theta)

    @property
    def rope_type(self) -> str:
        """Return the RoPE type of ``rope_scaling``, or ``"default"``."""
        if not self.rope_scaling:
            return "default"
        return self.rope_scaling.get(
            "rope_type", self.rope_scaling.get("type", "default")
        )

    @property
    def default_rope_max_positions(self) -> int | None:
        """Return the number of positions where the default RoPE is exact.

        The default RoPE has no limit (None). Dynamic NTK scaling keeps the
        default frequencies for a sequence of at most
        ``max_position_embeddings`` tokens, the original context of the
        checkpoint (``original_max_position_embeddings`` when the scaling
        dict sets a smaller one). For a longer sequence it changes the RoPE
        base, which this implementation does not do.

        Example:
            >>> InternLM3Config(rope_scaling={"rope_type": "dynamic", "factor": 6.0}).default_rope_max_positions
            32768
        """
        if self.rope_type != "dynamic":
            return None
        limit = self.max_position_embeddings
        original = (self.rope_scaling or {}).get("original_max_position_embeddings")
        if original is not None:
            limit = min(limit, int(original))
        return limit

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig = None,
    ):
        """Build the config from an HF config object, a dict or a ``config.json`` path."""
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            for key in ("torch_dtype", "dtype"):
                value = getattr(hf_config, key, None)
                if value is not None:
                    config_dict["torch_dtype"] = value
                    break
        else:
            config_dict = dict(hf_config)

        config_dict = hoist_rope_parameters(config_dict, SUPPORTED_ROPE_TYPES)
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        # Keep only the scaling settings; transformers 5 also copies
        # rope_theta into this dict.
        if filtered_dict.get("rope_scaling"):
            filtered_dict["rope_scaling"] = {
                k: v
                for k, v in filtered_dict["rope_scaling"].items()
                if k != "rope_theta"
            }

        if isinstance(filtered_dict.get("torch_dtype"), str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
