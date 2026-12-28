# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
InternLM2 Config
================

<-- MODEL-SPECIFIC: All fields in this config are InternLM2-specific.

InternLM2 (for example internlm2-7b) has the Llama decoder: RMSNorm, GQA
attention with rotate-half RoPE, a SiLU-gated MLP and an untied LM head. Its
config differs from the Llama config in these places:

- There is no ``head_dim`` key. The head size is
  ``hidden_size // num_attention_heads`` (128 for internlm2-7b).
- ``bias`` switches on the bias of every attention and MLP projection. The
  released checkpoint sets it to False, and the factory refuses True.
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

# The model implements the default RoPE only. The factory refuses the others.
SUPPORTED_ROPE_TYPES = ("default",)


@dataclass
class InternLM2Config:
    # <-- MODEL-SPECIFIC: Architecture parameters (internlm2-7b defaults)
    vocab_size: int = 92544
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    bias: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads != 0:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) is not a multiple of "
                    f"num_attention_heads ({self.num_attention_heads}). Use a "
                    f"valid InternLM2 config."
                )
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

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig = None,
    ):
        """Build the config from an HF config object, a dict or a ``config.json`` path.

        Example:
            >>> InternLM2Config.from_configs(
            ...     {"hidden_size": 4096, "num_attention_heads": 32}
            ... ).head_dim
            128
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            for key in ("dtype", "torch_dtype"):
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
        # As in the HF InternLM2 config: no KV head count means one KV head
        # for each query head.
        if filtered_dict.get("num_key_value_heads") is None:
            filtered_dict["num_key_value_heads"] = filtered_dict.get(
                "num_attention_heads", cls.num_attention_heads
            )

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
