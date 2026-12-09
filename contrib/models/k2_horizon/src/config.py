# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
K2 Horizon Config
=================

<-- MODEL-SPECIFIC: All fields in this config are K2 Horizon-specific.

The K2 Horizon config (``model_type`` ``k2_horizon``) describes a family of
decoders: dense layers, MoE layers, attention with routed value experts
(MoVA), an attention output gate, Q/K norms and a partial RoPE. K2-Horizon-7B
uses the dense subset: every layer is in ``mlp_only_layers``, ``num_experts``
is 0, and the attention has no Q/K norm, no gate and a full-width RoPE. That
subset is the Llama decoder with one change: each RMSNorm normalizes
``layernorm_num_groups`` equal groups of the hidden vector on their own.

This config keeps the fields that select those features, so that the factory
can refuse a checkpoint that uses one of them. ``sparse_layers`` gives the
layers that the HF model builds as MoE layers.

A transformers 5 config keeps the RoPE settings under ``rope_parameters``.
``hoist_rope_parameters`` of ``vllm_neuron.model.config_utils`` moves them to
the ``rope_theta`` and ``rope_scaling`` fields before the dataclass filters the
dict.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

SUPPORTED_ROPE_TYPES = ("default",)


@dataclass
class K2HorizonConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (K2-Horizon-7B defaults)
    vocab_size: int = 250624
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = 128
    rope_head_dim: int | None = None
    max_position_embeddings: int = 524288
    rms_norm_eps: float = 1e-6
    layernorm_num_groups: int = 4
    rope_theta: float = 10000000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    query_key_norm: bool = False
    attention_gate_func: str | None = None
    use_sliding_window: bool = False
    num_experts: int = 0
    decoder_sparse_step: int = 1
    mlp_only_layers: list[int] | None = field(default_factory=list)
    mova_num_experts: int | None = 0
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.rope_head_dim is None:
            self.rope_head_dim = self.head_dim
        if self.mlp_only_layers is None:
            self.mlp_only_layers = []
        if self.layernorm_num_groups is None:
            self.layernorm_num_groups = 1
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
    def sparse_layers(self) -> list[int]:
        """Return the indices of the layers that the HF model builds as MoE.

        The HF decoder layer is sparse when it is not in ``mlp_only_layers``,
        ``num_experts`` is above 0 and ``(index + 1)`` is a multiple of
        ``decoder_sparse_step``. K2-Horizon-7B has none.

        Example:
            >>> K2HorizonConfig(num_hidden_layers=4, num_experts=8, mlp_only_layers=[0]).sparse_layers
            [1, 2, 3]
        """
        if not self.num_experts or self.num_experts <= 0:
            return []
        step = self.decoder_sparse_step or 1
        return [
            i
            for i in range(self.num_hidden_layers)
            if i not in self.mlp_only_layers and (i + 1) % step == 0
        ]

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
