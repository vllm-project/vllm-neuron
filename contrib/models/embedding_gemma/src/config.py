# SPDX-License-Identifier: Apache-2.0
"""EmbeddingGemma config (``Gemma3TextModel`` with bidirectional attention)."""

from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

FULL_ATTENTION = "full_attention"
SLIDING_ATTENTION = "sliding_attention"


@dataclass
class EmbeddingGemmaConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    query_pre_attn_scalar: float
    layer_types: list[str]
    # Tokens visible on each side of the query in a sliding layer (inclusive).
    window_radius: int
    rope_theta: dict[str, float]
    torch_dtype: torch.dtype = torch.bfloat16
    neuron_config: NeuronConfig | None = field(default=None, repr=False)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "EmbeddingGemmaConfig":
        # The live ``sliding_window`` attribute is already halved, and whether
        # the bound is inclusive differs between transformers versions.
        # ``to_dict()`` gives back the checkpoint value.
        raw = hf_config.to_dict()

        if not raw.get("use_bidirectional_attention"):
            raise ValueError(
                "This port serves bidirectional Gemma3 text encoders only. The "
                "checkpoint does not set use_bidirectional_attention."
            )
        if raw["hidden_activation"] != "gelu_pytorch_tanh":
            raise NotImplementedError(
                f"hidden_activation={raw['hidden_activation']!r} is not supported."
            )
        if raw.get("attention_bias") or raw.get("attn_logit_softcapping"):
            raise NotImplementedError(
                "attention_bias and attn_logit_softcapping are not supported."
            )

        layer_types = list(hf_config.layer_types)
        unknown = set(layer_types) - {FULL_ATTENTION, SLIDING_ATTENTION}
        if unknown:
            raise ValueError(f"Unsupported layer types: {sorted(unknown)}.")

        rope_theta = {}
        for layer_type in set(layer_types):
            params = hf_config.rope_parameters[layer_type]
            if params.get("rope_type", "default") != "default":
                raise NotImplementedError(
                    f"RoPE type {params['rope_type']!r} is not supported."
                )
            rope_theta[layer_type] = float(params["rope_theta"])

        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=raw["head_dim"],
            rms_norm_eps=raw["rms_norm_eps"],
            query_pre_attn_scalar=raw["query_pre_attn_scalar"],
            layer_types=layer_types,
            window_radius=raw["sliding_window"] // 2,
            rope_theta=rope_theta,
            torch_dtype=dtype,
            neuron_config=neuron_config,
        )
