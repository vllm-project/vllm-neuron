# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Phi-4-multimodal Config (text decoder)
======================================

<-- MODEL-SPECIFIC: All fields in this config are Phi-4-multimodal specific.

The text decoder of Phi-4-multimodal is a Phi-3 style dense decoder. It has a
fused QKV projection, a fused gate/up projection, partial rotary embedding
(``partial_rotary_factor``) and LongRoPE scaling with short and long factors.
The checkpoint also holds the vision and speech LoRA adapters and the image
and audio encoders. This implementation does not load these parts.
"""

import json
import math
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

# The RoPE types that this implementation computes. ``None`` and "default"
# give plain RoPE without factors.
SUPPORTED_ROPE_TYPES = (None, "default", "longrope")


@dataclass
class Phi4MMConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 200064
    hidden_size: int = 3072
    intermediate_size: int = 8192
    num_hidden_layers: int = 32
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 131072
    original_max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 0.75
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # The LongRoPE factor set of the engine. vLLM selects the set once from
    # max_model_len, and the factory does the same (see factory.py).
    use_long_rope: bool = False

    # Framework config
    neuron_config: NeuronConfig | None = None

    # Derived fields
    rotary_dim: int = field(init=False)
    rope_type: str | None = field(init=False, default=None)
    short_factor: list[float] | None = field(init=False, default=None)
    long_factor: list[float] | None = field(init=False, default=None)
    rope_mscale: float = field(init=False, default=1.0)

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        self.rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        scaling = self.rope_scaling or {}
        self.rope_type = scaling.get("rope_type", scaling.get("type"))
        if self.rope_type == "longrope":
            self.short_factor = [float(x) for x in scaling["short_factor"]]
            self.long_factor = [float(x) for x in scaling["long_factor"]]
            # The attention factor of HF Phi4MMLongRoPEScaledRotaryEmbedding.
            scale = self.max_position_embeddings / self.original_max_position_embeddings
            if scale > 1.0:
                self.rope_mscale = math.sqrt(
                    1
                    + math.log(scale) / math.log(self.original_max_position_embeddings)
                )

    @property
    def rope_factors(self) -> list[float] | None:
        """Return the LongRoPE factor set that the engine uses."""
        return self.long_factor if self.use_long_rope else self.short_factor

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig = None,
        use_long_rope: bool = False,
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if hasattr(hf_config, "torch_dtype") and hf_config.torch_dtype is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        elif isinstance(hf_config, dict):
            config_dict = dict(hf_config)
        else:
            # Another attribute object, for example a SimpleNamespace.
            config_dict = dict(vars(hf_config))

        # transformers >= 5 can move the RoPE settings under rope_parameters.
        rope_parameters = config_dict.get("rope_parameters")
        config_dict = hoist_rope_parameters(config_dict, SUPPORTED_ROPE_TYPES[1:])
        if isinstance(rope_parameters, dict):
            for key in ("partial_rotary_factor", "original_max_position_embeddings"):
                if key in rope_parameters:
                    config_dict.setdefault(key, rope_parameters[key])
        if "dtype" in config_dict and "torch_dtype" not in config_dict:
            config_dict["torch_dtype"] = config_dict["dtype"]

        field_names = {f.name for f in cls.__dataclass_fields__.values() if f.init}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config
        filtered_dict["use_long_rope"] = use_long_rope

        return cls(**filtered_dict)
