# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
AliceAI Config
==============

<-- MODEL-SPECIFIC: All fields in this config are AliceAI-specific.

AliceAI is a hybrid MoE decoder. Three of each four layers use Kimi Delta
Attention (KDA), a gated linear-attention mixer with a recurrent state. The
fourth layer uses gated full attention with partial RoPE. A block attention
residual mixes the outputs of earlier layer blocks into the input of each
sublayer.

``RankGeometry`` gives the part of each layer that one tensor-parallel rank
holds. ``kda_state_geometry`` gives the recurrent state page of one KDA layer
on one rank. The factory reports the same page to vLLM, and the model declares
it in its ``RecurrentLayerSpec``.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class AliceAIConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 129024
    hidden_size: int = 2048
    num_hidden_layers: int = 48
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    partial_rotary_factor: float = 0.25
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False

    # <-- MODEL-SPECIFIC: KDA (linear attention) geometry
    linear_num_key_heads: int = 32
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    kda_allow_negative_eigenvalues: bool = False

    # <-- MODEL-SPECIFIC: MoE geometry
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    router_score_function: str = "sigmoid"
    router_bias_correction: bool = True

    # <-- MODEL-SPECIFIC: Block attention residual
    block_attn_res_block_size: int = 4
    layer_types: list[str] = field(default_factory=list)

    # The checkpoint config has no dtype. The model runs in bfloat16.
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if not self.layer_types:
            self.layer_types = [
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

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

        rope_parameters = config_dict.get("rope_parameters")
        if isinstance(rope_parameters, dict) and "partial_rotary_factor" in (
            rope_parameters
        ):
            config_dict.setdefault(
                "partial_rotary_factor", rope_parameters["partial_rotary_factor"]
            )
        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        # The model implements bfloat16 only. The factory rejects other dtypes.
        filtered_dict["torch_dtype"] = torch.bfloat16

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)


@dataclass(frozen=True)
class RankGeometry:
    """The part of each layer that one tensor-parallel rank holds.

    Full attention: the rank holds ``q_heads`` consecutive query heads and
    ``kv_heads`` KV heads from ``kv_head_start``. When the TP size is larger
    than the KV head count, each KV head is replicated on the ranks of its
    query group, and ``kv_heads`` is 1.

    KDA: the rank holds ``kda_heads`` consecutive heads.

    MoE: the rank holds ``local_experts`` consecutive experts and a
    ``shared_size`` slice of the shared expert intermediate dimension.

    Example:
        >>> g = rank_geometry(AliceAIConfig(), tp_size=16, rank=9)
        >>> (g.q_heads, g.kv_heads, g.kv_head_start, g.kda_heads, g.local_experts)
        (1, 1, 1, 2, 32)
    """

    tp_size: int
    rank: int
    q_heads: int
    kv_heads: int
    kv_head_start: int
    kda_heads: int
    local_experts: int
    shared_size: int
    vocab_per_rank: int


def rank_geometry(config: AliceAIConfig, tp_size: int, rank: int) -> RankGeometry:
    """Return the per-rank geometry. The factory checks that ``tp_size`` divides."""
    q_heads = config.num_attention_heads // tp_size
    group = config.num_attention_heads // config.num_key_value_heads
    first_q = rank * q_heads
    return RankGeometry(
        tp_size=tp_size,
        rank=rank,
        q_heads=q_heads,
        kv_heads=max(1, q_heads // group),
        kv_head_start=first_q // group,
        kda_heads=config.linear_num_key_heads // tp_size,
        local_experts=config.num_experts // tp_size,
        shared_size=config.shared_expert_intermediate_size // tp_size,
        vocab_per_rank=config.vocab_size // tp_size,
    )


# The recurrent state of each KDA layer: the conv history of the fused q|k|v
# channels and the delta-rule state of each head. Both are float32. The conv
# history holds bfloat16 values, so its float32 storage is exact.
KDA_STATE_NAMES = ("conv", "recurrent")


def kda_state_geometry(
    config: AliceAIConfig, tp_size: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
    """Return the per-rank state shapes and dtypes of one KDA layer.

    Example:
        >>> kda_state_geometry(AliceAIConfig(), 16)[0]
        ((3, 768), (2, 128, 128))
    """
    heads = config.linear_num_key_heads // tp_size
    channels = heads * (2 * config.linear_key_head_dim + config.linear_value_head_dim)
    shapes = (
        (config.linear_conv_kernel_dim - 1, channels),
        (heads, config.linear_key_head_dim, config.linear_value_head_dim),
    )
    return shapes, (torch.float32, torch.float32)
