# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qwen3-Next config
=================

<-- MODEL-SPECIFIC: The fields are the Qwen3-Next fields of ``config.json``.
The defaults are the values of Qwen/Qwen3-Coder-Next (80B total, about 3B
active parameters per token).

The model is a hybrid MoE decoder:
  - Layer ``i`` is a gated full-attention layer when
    ``(i + 1) % full_attention_interval == 0``. The other layers are
    gated-delta-net (GDN) linear-attention layers with a recurrent state.
  - Each layer has a sparse MoE block (512 experts, top-10) with a
    sigmoid-gated shared expert.
  - Every RMSNorm, except the GDN output norm, scales by ``1 + weight``.

This module imports no Neuron or vLLM module at import time. The factory
imports it in the front-end process.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

FULL_ATTENTION = "full_attention"
LINEAR_ATTENTION = "linear_attention"

# Names of the two recurrent states of a GDN layer, in page order. The conv
# state (model dtype) comes first, so the fp32 state starts at an offset that
# is a multiple of 4 bytes.
GDN_STATE_NAMES = ("conv", "ssm")

# The largest head_dim of the attention_cte kernel wrapper of vLLM Neuron
# 0.32. ``NF.flash_attention`` takes its torch path above it.
ATTENTION_KERNEL_MAX_HEAD_DIM = 128


@dataclass
class Qwen3NextConfig:
    # <-- MODEL-SPECIFIC: Qwen3-Coder-Next architecture parameters
    vocab_size: int = 151936
    hidden_size: int = 2048
    num_hidden_layers: int = 48
    layer_types: list[str] = field(default_factory=list)
    full_attention_interval: int = 4

    # Gated full attention
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    attention_bias: bool = False
    partial_rotary_factor: float = 0.25
    rope_theta: float = 5_000_000.0
    rope_scaling: dict | None = None
    max_position_embeddings: int = 262144

    # Gated delta net
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4

    # MoE
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    decoder_sparse_step: int = 1
    mlp_only_layers: list[int] = field(default_factory=list)

    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: object | None = None

    def __post_init__(self):
        if not self.layer_types:
            self.layer_types = [
                FULL_ATTENTION
                if (i + 1) % self.full_attention_interval == 0
                else LINEAR_ATTENTION
                for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries, but the model "
                f"has {self.num_hidden_layers} layers. Make the two values equal."
            )
        unknown = set(self.layer_types) - {FULL_ATTENTION, LINEAR_ATTENTION}
        if unknown:
            raise ValueError(
                f"Layer types {sorted(unknown)} are not supported. Use "
                f"'{FULL_ATTENTION}' or '{LINEAR_ATTENTION}'."
            )
        if FULL_ATTENTION not in self.layer_types:
            raise ValueError(
                "The model has no full-attention layer. The model reads the step "
                "metadata from the first full-attention layer."
            )
        dense = [i for i in range(self.num_hidden_layers) if not self.is_moe_layer(i)]
        if dense:
            raise ValueError(
                f"Layers {dense[:4]} have a dense MLP (mlp_only_layers="
                f"{self.mlp_only_layers}, decoder_sparse_step="
                f"{self.decoder_sparse_step}, num_experts={self.num_experts}). "
                "This implementation supports a sparse MoE block in every layer."
            )
        if not self.norm_topk_prob:
            raise ValueError(
                "norm_topk_prob=False is not supported. The router renormalizes "
                "the top-k expert weights."
            )
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError(
                f"linear_num_value_heads ({self.linear_num_value_heads}) is not a "
                f"multiple of linear_num_key_heads ({self.linear_num_key_heads})."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act '{self.hidden_act}' is not supported. Use 'silu'."
            )
        if self.attention_bias:
            raise ValueError(
                "attention_bias=True is not supported. Use a checkpoint without "
                "attention biases."
            )
        if self.head_dim <= ATTENTION_KERNEL_MAX_HEAD_DIM:
            raise ValueError(
                f"head_dim {self.head_dim} is not supported. The model reads the "
                "paged context with per-query bounds, and at a head_dim of "
                f"{ATTENTION_KERNEL_MAX_HEAD_DIM} or less a decode step would "
                "take the attention_cte kernel, which reads the bounds in tiles "
                "of 128 query rows. Use a checkpoint with head_dim 256."
            )
        if self.rope_scaling is not None:
            rope_type = self.rope_scaling.get(
                "rope_type", self.rope_scaling.get("type", "default")
            )
            if rope_type != "default":
                raise ValueError(
                    f"rope_type '{rope_type}' is not supported. Use the default "
                    "RoPE (rope_scaling null)."
                )
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=True is not supported. The checkpoint must "
                "have its own lm_head.weight."
            )

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Return True if layer ``layer_idx`` has a sparse MoE block (the HF rule)."""
        return (
            layer_idx not in self.mlp_only_layers
            and self.num_experts > 0
            and (layer_idx + 1) % self.decoder_sparse_step == 0
        )

    @classmethod
    def from_configs(cls, hf_config, neuron_config=None) -> "Qwen3NextConfig":
        """Build the config from an HF config, a config dict or a ``config.json`` path."""
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            for attr in ("dtype", "torch_dtype"):
                value = getattr(hf_config, attr, None)
                if value is not None:
                    config_dict["torch_dtype"] = value
                    break
        else:
            config_dict = dict(hf_config)
        dtype = config_dict.get("torch_dtype") or config_dict.get("dtype")
        if dtype is not None:
            config_dict["torch_dtype"] = dtype

        from vllm_neuron.model.config_utils import hoist_rope_parameters

        # transformers 5 keeps rope_theta and partial_rotary_factor in
        # rope_parameters.
        config_dict = hoist_rope_parameters(config_dict)
        rope_parameters = config_dict.get("rope_parameters") or {}
        if "partial_rotary_factor" in rope_parameters:
            config_dict.setdefault(
                "partial_rotary_factor", rope_parameters["partial_rotary_factor"]
            )

        field_names = set(cls.__dataclass_fields__)
        filtered = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and (v is not None or k == "rope_scaling")
        }
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)


def gdn_state_layout(
    config: Qwen3NextConfig, tp_size: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
    """Return the per-rank shapes and dtypes of the recurrent state of a GDN layer.

    - ``conv``: ``[conv_dim_per_rank, K - 1]`` in the model dtype, the last
      ``K - 1`` inputs of the causal conv, channels first.
    - ``ssm``: ``[Hv_per_rank, Dk, Dv]`` in fp32, the delta-rule state. HF
      Qwen3-Next keeps this state in fp32 between steps.

    Example:
        >>> shapes, dtypes = gdn_state_layout(Qwen3NextConfig(), 16)
        >>> shapes
        ((512, 3), (2, 128, 128))
    """
    key_dim = config.linear_num_key_heads * config.linear_key_head_dim
    value_dim = config.linear_num_value_heads * config.linear_value_head_dim
    conv_dim_per_rank = (2 * key_dim + value_dim) // tp_size
    nv = config.linear_num_value_heads // tp_size
    shapes = (
        (conv_dim_per_rank, config.linear_conv_kernel_dim - 1),
        (nv, config.linear_key_head_dim, config.linear_value_head_dim),
    )
    return shapes, (config.torch_dtype, torch.float32)


def gdn_recurrent_layer_spec(name: str, config: Qwen3NextConfig, tp_size: int):
    """Return the ``RecurrentLayerSpec`` of one GDN layer at ``tp_size``.

    The model and the factory build their state declarations here, so the
    runner and the platform see one state page size.
    """
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

    from vllm_neuron.model.kv_cache import RecurrentLayerSpec

    shapes, dtypes = gdn_state_layout(config, tp_size)
    return RecurrentLayerSpec(
        name=name,
        state_shapes=shapes,
        state_dtypes=dtypes,
        state_names=GDN_STATE_NAMES,
        state_backend_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
