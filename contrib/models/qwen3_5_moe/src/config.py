# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qwen3.5 MoE text-model config
=============================

``Qwen35MoeConfig`` is the dataclass that the Neuron model reads.
<-- MODEL-SPECIFIC: The fields come from the ``text_config`` of the checkpoint
(``model_type: qwen3_5_moe_text``). ``tie_word_embeddings`` is a top-level
field of ``config.json``. The defaults are the values of
Qwen/Qwen3.5-35B-A3B. transformers ships the ``qwen3_5_moe`` config class, so
``AutoConfig`` reads ``config.json`` without remote code.

The text model is a hybrid MoE decoder:
  - Each fourth layer is a gated full-attention layer. The other layers are
    gated-delta-net (GDN) linear-attention layers with a recurrent state.
  - Each layer has a sparse MoE block with a sigmoid-gated shared expert.
  - Every RMSNorm, except the GDN output norm, scales by ``1 + weight``.

This module imports no Neuron or vLLM module at import time. The plugin
entry point and the factory import it in the front-end process.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

MODEL_TYPE = "qwen3_5_moe"
TEXT_MODEL_TYPE = "qwen3_5_moe_text"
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
class Qwen35MoeConfig:
    # <-- MODEL-SPECIFIC: Text-model architecture parameters
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    layer_types: list[str] = field(default_factory=list)
    full_attention_interval: int = 4

    # Gated full attention
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    attn_output_gate: bool = True
    attention_bias: bool = False
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    rope_type: str = "default"
    max_position_embeddings: int = 262144

    # Gated delta net
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    mamba_ssm_dtype: str = "float32"

    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512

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
                "The text model has no full-attention layer. The model reads the "
                "step metadata from the first full-attention layer."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act '{self.hidden_act}' is not supported. Use 'silu'."
            )
        if not self.attn_output_gate:
            raise ValueError(
                "attn_output_gate=False is not supported. The checkpoint must "
                "have a gated q_proj."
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
        if self.rope_type != "default":
            raise ValueError(
                f"rope_type '{self.rope_type}' is not supported. Use 'default'."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=True is not supported. The checkpoint must "
                "have its own lm_head.weight."
            )
        if self.ssm_state_dtype != torch.float32:
            raise ValueError(
                f"mamba_ssm_dtype '{self.mamba_ssm_dtype}' is not supported. The "
                "model keeps the recurrent state in float32."
            )

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def ssm_state_dtype(self) -> torch.dtype:
        dtype = self.mamba_ssm_dtype
        if isinstance(dtype, torch.dtype):
            return dtype
        if dtype in (None, "auto"):
            return self.torch_dtype
        return getattr(torch, dtype)

    @classmethod
    def from_configs(cls, hf_config, neuron_config=None) -> "Qwen35MoeConfig":
        """Build the text config from an HF config, a config dict or a path.

        ``hf_config`` is the outer ``qwen3_5_moe`` config (with a
        ``text_config``) or the text config itself.
        """
        config_dict, dtype, tie = _text_config_dict(hf_config)
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        if tie is not None:
            config_dict["tie_word_embeddings"] = tie

        from vllm_neuron.model.config_utils import hoist_rope_parameters

        config_dict = hoist_rope_parameters(config_dict)
        rope_parameters = config_dict.get("rope_parameters") or {}
        for key in ("rope_theta", "partial_rotary_factor", "rope_type"):
            if key in rope_parameters:
                config_dict.setdefault(key, rope_parameters[key])

        field_names = set(cls.__dataclass_fields__)
        filtered = {
            k: v for k, v in config_dict.items() if k in field_names and v is not None
        }
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)


def _text_config_dict(hf_config) -> tuple[dict, object, bool | None]:
    """Return the text config dict, the dtype and the outer ``tie_word_embeddings``.

    The outer config owns ``tie_word_embeddings`` in the HF layout, so its
    value wins over the value of the text config.
    """
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            hf_config = json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        text_config = hf_config.get_text_config()
        config_dict = text_config.to_dict()
        dtype = None
        for source in (text_config, hf_config):
            for attr in ("dtype", "torch_dtype"):
                dtype = dtype or getattr(source, attr, None)
        tie = None
        if text_config is not hf_config:
            tie = getattr(hf_config, "tie_word_embeddings", None)
        return config_dict, dtype, tie
    outer = dict(hf_config)
    config_dict = dict(outer.get("text_config", outer))
    dtype = (
        config_dict.get("dtype")
        or config_dict.get("torch_dtype")
        or outer.get("dtype")
        or outer.get("torch_dtype")
    )
    tie = outer.get("tie_word_embeddings") if "text_config" in outer else None
    return config_dict, dtype, tie


def gdn_state_layout(
    config: Qwen35MoeConfig, tp_size: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
    """Return the per-rank shapes and dtypes of the recurrent state of a GDN layer.

    - ``conv``: ``[conv_dim_per_rank, K - 1]`` in the model dtype, the last
      ``K - 1`` inputs of the causal conv, channels first.
    - ``ssm``: ``[Hv_per_rank, Dk, Dv]`` in fp32, the delta-rule state.

    Example:
        >>> shapes, dtypes = gdn_state_layout(Qwen35MoeConfig(), 16)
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
    return shapes, (config.torch_dtype, config.ssm_state_dtype)


def gdn_recurrent_layer_spec(name: str, config: Qwen35MoeConfig, tp_size: int):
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
