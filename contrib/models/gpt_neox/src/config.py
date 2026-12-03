# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GPT-NeoX Config
===============

<-- MODEL-SPECIFIC: All fields in this config are GPT-NeoX-specific.

GPT-NeoX differs from Llama in these items:

- LayerNorm with a bias, not RMSNorm.
- A bias on each linear projection.
- Partial rotary embedding. Only the first ``rotary_ndims`` dims of each head
  rotate.
- A fused QKV checkpoint tensor in the per-head ``[q, k, v]`` order.
- A non-gated GELU MLP.
- A parallel residual: ``x + attn(ln1(x)) + mlp(ln2(x))``.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class GPTNeoXConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (defaults are GPT-NeoX-20B)
    vocab_size: int = 50432
    hidden_size: int = 6144
    intermediate_size: int = 24576
    num_hidden_layers: int = 44
    num_attention_heads: int = 64
    head_dim: int | None = None
    max_position_embeddings: int = 2048
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 0.25
    hidden_act: str = "gelu_fast"
    use_parallel_residual: bool = True
    tie_word_embeddings: bool = False
    # The checkpoint stores fp16. The model computes in bf16, and the loader
    # casts each tensor to bf16.
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_heads(self) -> int:
        # GPT-NeoX uses multi-head attention: one KV head for each Q head.
        return self.num_attention_heads

    @property
    def rotary_ndims(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def kernel_head_dim(self) -> int:
        """Return the head dim of the kernel layout (64 or 128).

        The RoPE stage of the fused decode kernel accepts only a head dim of 64
        or 128. The model pads each head with zeros to this size. GPT-NeoX-20B
        has a head dim of 96, so it uses 128.
        """
        for size in (64, 128):
            if self.head_dim <= size:
                return size
        raise ValueError(
            f"head_dim {self.head_dim} is larger than 128. The fused decode "
            "kernel supports a maximum head dim of 128."
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
        else:
            config_dict = dict(hf_config)

        # transformers >= 5 keeps the RoPE settings in rope_parameters, and
        # hoist_rope_parameters moves rope_theta to the top level. The raw
        # checkpoint config uses rotary_pct and rotary_emb_base. Read both forms.
        config_dict = hoist_rope_parameters(config_dict)
        rope_parameters = config_dict.get("rope_parameters") or {}
        rope_theta = config_dict.get("rope_theta")
        if rope_theta is None:
            rope_theta = config_dict.get("rotary_emb_base")
        partial_rotary_factor = config_dict.get("partial_rotary_factor")
        if partial_rotary_factor is None:
            partial_rotary_factor = rope_parameters.get(
                "partial_rotary_factor", config_dict.get("rotary_pct")
            )

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and k not in ("torch_dtype", "neuron_config")
        }
        if rope_theta is not None:
            filtered_dict["rope_theta"] = float(rope_theta)
        if partial_rotary_factor is not None:
            filtered_dict["partial_rotary_factor"] = float(partial_rotary_factor)

        # Always compute in bf16, whatever dtype the checkpoint stores.
        filtered_dict["torch_dtype"] = torch.bfloat16

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
