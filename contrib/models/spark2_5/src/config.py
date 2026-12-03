# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Spark2.5 Config
===============

<-- MODEL-SPECIFIC: All fields in this config are Spark2.5-specific.

Spark2.5 is a dense GQA decoder. It has these differences from Llama:

- Each layer is a sliding-window layer or a full-attention layer
  (``layer_types``). Each layer type has its own RoPE parameters
  (``rope_parameters[layer_type]``).
- A full-attention layer rotates only a part of each head
  (``partial_rotary_factor``).
- A head-wise sigmoid gate (``g_proj``) scales each attention head output.
- The MLP uses exact GELU on the gate projection.
- The checkpoint stores one fused ``q_k_v_proj`` weight.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"
LAYER_TYPES = (SLIDING_ATTENTION, FULL_ATTENTION)

# Defaults of the checkpoint's configuration code for a layer type without an
# entry.
_DEFAULT_ROPE_THETA = 10000.0
_DEFAULT_PARTIAL_ROTARY_FACTOR = 1.0


@dataclass
class Spark2_5Config:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 131072
    hidden_size: int = 2560
    intermediate_size: int = 10240
    num_hidden_layers: int = 36
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16
    hidden_act: str = "gelu"
    attention_bias: bool = False
    mlp_bias: bool = False

    # <-- MODEL-SPECIFIC: Head-wise attention output gate
    headwise_attn_output_gate: bool = True
    gate_attn_act_mode: str = "sigmoid"

    # <-- MODEL-SPECIFIC: Hybrid sliding-window / full-attention stack
    sliding_window: int | None = 512
    layer_types: list[str] | None = None

    # <-- MODEL-SPECIFIC: RoPE parameters for each layer type. The keys are
    # "sliding_attention" and "full_attention". Each value can hold
    # "rope_theta" and "partial_rotary_factor".
    rope_parameters: dict = field(default_factory=dict)

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.layer_types is None:
            self.layer_types = [FULL_ATTENTION] * self.num_hidden_layers
        if self.rope_parameters is None:
            self.rope_parameters = {}

    def get_rope_theta(self, layer_type: str) -> float:
        """Return the RoPE base frequency for one layer type.

        Example:
            >>> Spark2_5Config(rope_parameters={"full_attention": {"rope_theta": 5e6}}).get_rope_theta("full_attention")
            5000000.0
        """
        params = self.rope_parameters.get(layer_type) or {}
        return float(params.get("rope_theta", _DEFAULT_ROPE_THETA))

    def get_partial_rotary_factor(self, layer_type: str) -> float:
        """Return the rotated fraction of each head for one layer type.

        Example:
            >>> Spark2_5Config().get_partial_rotary_factor("sliding_attention")
            1.0
        """
        params = self.rope_parameters.get(layer_type) or {}
        return float(
            params.get("partial_rotary_factor", _DEFAULT_PARTIAL_ROTARY_FACTOR)
        )

    def get_rope_dim(self, layer_type: str) -> int:
        """Return the number of rotated dimensions in each head.

        The checkpoint's modeling code uses ``int(head_dim * partial_rotary_factor)``.

        Example:
            >>> Spark2_5Config(rope_parameters={"full_attention": {"partial_rotary_factor": 0.25}}).get_rope_dim("full_attention")
            64
        """
        return int(self.head_dim * self.get_partial_rotary_factor(layer_type))

    def is_sliding(self, layer_idx: int) -> bool:
        """Return True when the layer uses sliding-window attention."""
        return (
            self.layer_types[layer_idx] == SLIDING_ATTENTION
            and self.sliding_window is not None
        )

    def layer_type(self, layer_idx: int) -> str:
        """Return the layer type that selects the RoPE parameters of a layer."""
        return self.layer_types[layer_idx]

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if hasattr(hf_config, "torch_dtype") and hf_config.torch_dtype is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        # The checkpoint config uses "dtype". Older configs use "torch_dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        # Keep one RoPE entry for each layer type. A flat value would lose the
        # split between the two layer types.
        rope_parameters = config_dict.get("rope_parameters") or {}
        if not isinstance(rope_parameters, dict) or not any(
            k in rope_parameters for k in LAYER_TYPES
        ):
            raise ValueError(
                f"rope_parameters {rope_parameters!r} has no entry for a layer "
                f"type. Spark2.5 needs one entry for each of {LAYER_TYPES}. "
                "Use the config.json of the checkpoint."
            )
        config_dict["rope_parameters"] = {
            k: dict(v) for k, v in rope_parameters.items() if k in LAYER_TYPES
        }

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
