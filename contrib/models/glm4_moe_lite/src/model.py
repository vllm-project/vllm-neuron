# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GLM-4.7-Flash (Glm4MoeLite) BF16 Implementation
===============================================

Implementation of Glm4MoeLite for the Neuron native backend. The structure
follows the Llama3 model of vLLM Neuron (TP + SP prefill, TP decode).

Architecture (from the transformers ``modeling_glm4_moe_lite.py``):
  - Multi-latent attention (MLA) with a low-rank Q path and a compressed KV
    path. The q/k head dim is 256 (192 no-RoPE + 64 RoPE) and the v head dim
    is 256. The k RoPE part is one head that all heads share.
  - Layer 0 has a dense SiLU MLP. Layers 1..46 have a MoE block: 64 routed
    experts (top-4, sigmoid scores with a correction bias, normalized and
    scaled by routed_scaling_factor) and one shared expert.
  - The checkpoint holds the MTP layer as layer ``num_hidden_layers``. This
    implementation does not load it.

Supported parallelism: TP (with SP for prefill). The integration test runs
TP 4.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code, not model-specific.
  # <-- MODEL-SPECIFIC: ...    Glm4MoeLite-specific.

PARALLELISM SHARDING:
  - q_a_proj, kv_a_proj_with_mqa and their norms: replicated on each rank.
  - q_b_proj, kv_b_proj: column-sharded by head.
  - o_proj: row-sharded by head, then reduce-scatter (prefill) or all-reduce
    (decode).
  - KV cache: the MLA latent expands to standard K/V with
    num_attention_heads / TP heads per rank and head size 256.
  - Experts and the shared expert: the intermediate dim is sharded. The router
    is replicated in FP32.

KERNEL PATHS:
  The head dim is 256. The decode megakernel accepts a head dim of 128 or
  less, so this model uses other kernels.
  - Prefill attention: ``flash_attention.flash_attention``, the nkilib
    attention_cte kernel with d-tiling for a head dim of 256.
  - Decode attention: ``block_kv_decode_attention``, an NKI kernel of this
    folder that runs the nkilib attention_tkg kernel on the paged K/V cache.
  - MLA input projections (q_a_proj, q_b_proj, kv_a_proj_with_mqa,
    kv_b_proj): NF.qkv_proj without a norm or a bias. nkilib selects qkv_cte
    for prefill and qkv_tkg for decode. The latent norms and RoPE stay in
    torch.
  - Output projection: NF.o_proj (the nkilib output_projection_cte kernel) in
    prefill and decode. Each 256-dim V head goes in as two 128-dim tiles.
  - Dense MLP (layer 0) and the shared expert: NF.mlp.
  - Router logits: ``router_logits_fp32``, an NKI kernel of this folder with
    FP32 inputs and FP32 PSUM accumulation, in prefill and decode. NF.router
    adds its bias to the logits, but this router adds the correction bias
    only to the selection scores. The sigmoid, the biased top-k, the
    normalization and the scale stay in torch on the [T, 64] logits.
  - Routed experts: NF.moe_cte (shard_on_block) for prefill and NF.moe_tkg
    for decode.
  Each path has a torch fallback for CPU mode and for shapes that a kernel
  gate refuses.

ROPE LAYOUT:
  transformers applies RoPE to interleaved pairs (x0, x1), (x2, x3), ... and
  writes the result as [even | odd]. The loader permutes the RoPE rows of
  q_b_proj and kv_a_proj_with_mqa to [even | odd] order. Standard rotate_half
  RoPE on the permuted rows then gives the same values.
"""

import math

import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.qkv.qkv import SEQLEN_THRESHOLD_FOR_QKV_CTE
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .block_kv_decode_attention import (
    block_kv_decode_attention,
    block_kv_decode_attention_kernel_eligibility,
)
from .config import Glm4MoeLiteConfig
from .flash_attention import flash_attention
from .router_logits_fp32 import (
    router_logits_fp32,
    router_logits_fp32_kernel_eligibility,
)

# <-- MODEL-SPECIFIC: transformers builds q_a_layernorm and kv_a_layernorm
# with the Glm4MoeLiteRMSNorm default eps, not with config.rms_norm_eps.
LATENT_NORM_EPS = 1e-6

# qkv_tkg writes its output through SBUF, so nkilib selects it for B * S <= 128
# only (and S <= SEQLEN_THRESHOLD_FOR_QKV_CTE).
QKV_TKG_MAX_TOKENS = 128
# Partition tile of the qkv kernels. qkv_tkg shards H // 128 across the launch
# grid.
QKV_PMAX = 128
# The o_proj kernel accepts a head dim of 128 or less.
O_PROJ_MAX_HEAD_TILE = 128

# Tokens in each block of the blockwise prefill MoE (the GPT-OSS value).
MOE_PREFILL_BLOCK_SIZE = 256
# moe_cte needs an intermediate size of 128 or more on each rank.
MOE_PREFILL_MIN_I_PER_RANK = 128
# moe_tkg loads only the selected experts up to this token count. A larger
# decode batch selects most experts, so the kernel then loads all of them.
MOE_DECODE_SELECTIVE_MAX_TOKENS = 128


def qkv_tkg_refuses(hidden: torch.Tensor) -> bool:
    """Return True when NF.qkv_proj would select qkv_tkg for an input it cannot shard.

    For a call without fused RoPE, KV cache write or BNSd output, nkilib
    selects qkv_tkg when ``S <= SEQLEN_THRESHOLD_FOR_QKV_CTE`` and
    ``B * S <= 128``. qkv_tkg shards ``H // 128`` across the launch grid, so
    ``H // 128`` must divide by the LNC degree. NF.qkv_proj does not check
    this, so the model runs such a projection in torch. Each projection of
    the released checkpoint at TP 4 divides (H = 2048, 768 and 512).

    Args:
        hidden: ``[B, S, H]`` input of NF.qkv_proj.

    Example:
        >>> qkv_tkg_refuses(torch.zeros(1, 1, 2048))  # 16 tiles divide by 1 or 2
        False
    """
    b, s, h = hidden.shape
    selects_tkg = s <= SEQLEN_THRESHOLD_FOR_QKV_CTE and b * s <= QKV_TKG_MAX_TOKENS
    return selects_tkg and (h // QKV_PMAX) % get_logical_nc_config() != 0


# =============================================================================
# Section 0: Weight loaders (module level, so that CPU tests can use them)
# =============================================================================


def deinterleave_rope_rows(
    weight: torch.Tensor, row_offset: int, rope_dim: int, row_stride: int
) -> torch.Tensor:
    """Permute the RoPE rows of a projection weight from interleaved to [even | odd].

    Args:
        weight: Checkpoint weight in [out_features, in_features] layout.
        row_offset: Offset of the RoPE rows inside each group of rows.
        rope_dim: Number of RoPE rows in each group.
        row_stride: Number of rows in each group (one group per head).

    Returns:
        A new tensor with the same shape. In each group, rows
        ``row_offset .. row_offset + rope_dim`` are in [even | odd] order.

    Example:
        >>> w = torch.arange(4.0).view(4, 1)
        >>> deinterleave_rope_rows(w, row_offset=0, rope_dim=4, row_stride=4).flatten()
        tensor([0., 2., 1., 3.])
    """
    out_features = weight.shape[0]
    assert out_features % row_stride == 0
    perm = torch.arange(out_features)
    local = torch.cat(
        [
            torch.arange(0, rope_dim, 2),
            torch.arange(1, rope_dim, 2),
        ]
    )
    for start in range(0, out_features, row_stride):
        base = start + row_offset
        perm[base : base + rope_dim] = base + local
    return weight.index_select(0, perm)


def q_b_proj_weight_loader(
    num_heads_per_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    rope_interleave: bool,
) -> SafetensorsWeightLoader:
    """Make a loader for q_b_proj: de-interleave RoPE rows, shard by head, transpose.

    Args:
        num_heads_per_rank: Number of attention heads on each TP rank.
        qk_nope_head_dim: No-RoPE part of the q/k head dim.
        qk_rope_head_dim: RoPE part of the q/k head dim.
        rope_interleave: True when the checkpoint uses the interleaved RoPE layout.

    Returns:
        A loader that gives a [q_lora_rank, num_heads_per_rank * qk_head_dim] tensor.

    Example:
        >>> loader = q_b_proj_weight_loader(5, 192, 64, True)
    """
    qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
    shard_rows = num_heads_per_rank * qk_head_dim

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 1
        weight = slices[0][rank * shard_rows : (rank + 1) * shard_rows, :]
        if rope_interleave:
            weight = deinterleave_rope_rows(
                weight, qk_nope_head_dim, qk_rope_head_dim, qk_head_dim
            )
        return weight.T

    return SafetensorsWeightLoader(transform=transform)


def kv_a_proj_weight_loader(
    kv_lora_rank: int, qk_rope_head_dim: int, rope_interleave: bool
) -> SafetensorsWeightLoader:
    """Make a loader for kv_a_proj_with_mqa: de-interleave the RoPE rows, transpose.

    The weight is replicated on each rank.

    Args:
        kv_lora_rank: Rank of the compressed KV latent.
        qk_rope_head_dim: RoPE part of the q/k head dim.
        rope_interleave: True when the checkpoint uses the interleaved RoPE layout.

    Returns:
        A loader that gives a [hidden_size, kv_lora_rank + qk_rope_head_dim] tensor.

    Example:
        >>> loader = kv_a_proj_weight_loader(512, 64, True)
    """
    row_stride = kv_lora_rank + qk_rope_head_dim

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 1
        weight = slices[0][:]
        if rope_interleave:
            weight = deinterleave_rope_rows(
                weight, kv_lora_rank, qk_rope_head_dim, row_stride
            )
        return weight.T

    return SafetensorsWeightLoader(transform=transform)


def stacked_expert_weight_loader(
    shard_size: int, is_down_proj: bool
) -> SafetensorsWeightLoader:
    """Make a loader that stacks per-expert weights and shards the intermediate dim.

    Args:
        shard_size: Intermediate size on each TP rank.
        is_down_proj: False for gate_proj/up_proj (checkpoint [I, H]),
            True for down_proj (checkpoint [H, I]).

    Returns:
        A loader that gives [E, H, I/TP] for gate/up and [E, I/TP, H] for down.

    Example:
        >>> loader = stacked_expert_weight_loader(384, is_down_proj=False)
    """

    def transform(slices, rank: int) -> torch.Tensor:
        start = rank * shard_size
        end = start + shard_size
        if is_down_proj:
            parts = [s[:, start:end].T for s in slices]
        else:
            parts = [s[start:end, :].T for s in slices]
        return torch.stack(parts, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def fused_gate_up_expert_weight_loader(
    shard_size: int, num_experts: int
) -> SafetensorsWeightLoader:
    """Make a loader that fuses the per-expert gate and up weights for the MoE kernels.

    The slices are the gate weights of experts 0..E-1, then the up weights of
    experts 0..E-1. Each checkpoint weight is [I, H].

    Args:
        shard_size: Intermediate size on each TP rank.
        num_experts: Number of routed experts E.

    Returns:
        A loader that gives [E, H, 2, I/TP]. Index 0 of dim 2 is gate, and
        index 1 is up.

    Example:
        >>> loader = fused_gate_up_expert_weight_loader(384, num_experts=64)
    """
    stack = stacked_expert_weight_loader(shard_size, is_down_proj=False)

    def transform(slices, rank: int) -> torch.Tensor:
        if len(slices) != 2 * num_experts:
            raise ValueError(
                f"The fused gate/up loader got {len(slices)} slices. It needs "
                f"{2 * num_experts}: the gate weights, then the up weights."
            )
        gate = stack.transform(slices[:num_experts], rank)  # [E, H, I/TP]
        up = stack.transform(slices[num_experts:], rank)
        return torch.stack((gate, up), dim=2)

    return SafetensorsWeightLoader(transform=transform)


def fp32_transposed_weight_loader() -> SafetensorsWeightLoader:
    """Make a loader that transposes a 2D weight and converts it to FP32.

    Example:
        >>> loader = fp32_transposed_weight_loader()
    """
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: slices[0][:].T.to(torch.float32)
    )


def fp32_weight_loader() -> SafetensorsWeightLoader:
    """Make a loader that converts a tensor to FP32 without a layout change.

    Example:
        >>> loader = fp32_weight_loader()
    """
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: slices[0][:].to(torch.float32)
    )


def build_weight_mappings(config: Glm4MoeLiteConfig) -> dict:
    """Map each model parameter name to its HF checkpoint key or keys.

    Parameters that are not in the result use the parameter name as the key.

    Args:
        config: The model config.

    Returns:
        A dict from parameter name to a key or a list of keys.

    Example:
        >>> m = build_weight_mappings(Glm4MoeLiteConfig(num_hidden_layers=2))
        >>> m["model.layers.0.self_attn.q_a_proj_weight"]
        'model.layers.0.self_attn.q_a_proj.weight'
    """
    mappings: dict = {}
    for layer_id in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_id}"
        attn = f"{prefix}.self_attn"
        for name in (
            "q_a_proj",
            "q_b_proj",
            "kv_a_proj_with_mqa",
            "kv_b_proj",
            "o_proj",
        ):
            mappings[f"{attn}.{name}_weight"] = f"{attn}.{name}.weight"
        mappings[f"{attn}.q_a_layernorm.weight"] = f"{attn}.q_a_layernorm.weight"
        mappings[f"{attn}.kv_a_layernorm.weight"] = f"{attn}.kv_a_layernorm.weight"

        mappings[f"{prefix}.input_layernorm.weight"] = (
            f"{prefix}.input_layernorm.weight"
        )
        mappings[f"{prefix}.post_attention_layernorm.weight"] = (
            f"{prefix}.post_attention_layernorm.weight"
        )

        mlp = f"{prefix}.mlp"
        if layer_id < config.first_k_dense_replace:
            for name in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{mlp}.{name}_weight"] = f"{mlp}.{name}.weight"
        else:
            mappings[f"{mlp}.router_weight"] = f"{mlp}.gate.weight"
            mappings[f"{mlp}.e_score_correction_bias"] = (
                f"{mlp}.gate.e_score_correction_bias"
            )
            experts = range(config.n_routed_experts)
            # The fused gate/up parameter takes all gate weights, then all up weights.
            mappings[f"{mlp}.experts_gate_up_proj"] = [
                f"{mlp}.experts.{e}.{name}.weight"
                for name in ("gate_proj", "up_proj")
                for e in experts
            ]
            mappings[f"{mlp}.experts_down_proj"] = [
                f"{mlp}.experts.{e}.down_proj.weight" for e in experts
            ]
            for name in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{mlp}.shared_experts.{name}_weight"] = (
                    f"{mlp}.shared_experts.{name}.weight"
                )
    if config.tie_word_embeddings:
        mappings["lm_head.weight"] = "model.embed_tokens.weight"
    return mappings


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: HF Glm4MoeLiteRMSNorm (FP32 statistics, gamma in BF16)
# =============================================================================


class Glm4MoeLiteRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: Default RoPE on the 64-dim RoPE part of each head
# =============================================================================


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """rotate_half RoPE. The loader puts the RoPE rows in [even | odd] order."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


class Glm4MoeLiteRotaryEmbedding(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.rope_dim = config.qk_rope_head_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin with shape [T, qk_rope_head_dim]."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.rope_dim, 2, dtype=torch.float, device=device)
                / self.rope_dim
            )
        )
        freqs = position_ids.float()[:, None] * inv_freq[None, :]  # [T, Dr/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Dr]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Multi-latent Attention
# Mixed: PARALLELISM (TP head sharding, SP collectives) +
#        MODEL-SPECIFIC (MLA projections, shared k RoPE head, torch attention)
# =============================================================================


class Glm4MoeLiteAttention(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.scaling = self.qk_head_dim**-0.5

        # The expanded KV cache keeps K and V in one tensor shape.
        if self.qk_head_dim != self.v_head_dim:
            raise ValueError(
                f"qk_head_dim ({self.qk_head_dim}) is not equal to v_head_dim "
                f"({self.v_head_dim}). The expanded KV cache needs equal head dims."
            )
        self.head_dim = self.qk_head_dim

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_heads}) is not divisible by the "
                f"TP size ({self.world_size}). Use a TP size that divides it."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size
        # MLA expands the latent to one K/V head for each query head.
        self.num_key_value_heads_per_rank = self.num_heads_per_rank
        # Split each V head into tiles that the o_proj kernel accepts. The tile
        # divides the head dim, so the row order of o_proj_weight stays the same.
        self.o_proj_head_tile = math.gcd(self.v_head_dim, O_PROJ_MAX_HEAD_TILE)

        kv_b_per_head = self.qk_nope_head_dim + self.v_head_dim

        # <-- MODEL-SPECIFIC: MLA weights, stored as [in, out]
        self.q_a_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.q_lora_rank, dtype=self.dtype)
        )
        self.q_a_layernorm = Glm4MoeLiteRMSNorm(
            self.q_lora_rank, LATENT_NORM_EPS, self.dtype
        )
        self.q_b_proj_weight = nn.Parameter(
            torch.empty(
                self.q_lora_rank,
                self.num_heads_per_rank * self.qk_head_dim,
                dtype=self.dtype,
            )
        )
        self.kv_a_proj_with_mqa_weight = nn.Parameter(
            torch.empty(
                self.hidden_size,
                self.kv_lora_rank + self.qk_rope_head_dim,
                dtype=self.dtype,
            )
        )
        self.kv_a_layernorm = Glm4MoeLiteRMSNorm(
            self.kv_lora_rank, LATENT_NORM_EPS, self.dtype
        )
        self.kv_b_proj_weight = nn.Parameter(
            torch.empty(
                self.kv_lora_rank,
                self.num_heads_per_rank * kv_b_per_head,
                dtype=self.dtype,
            )
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(
                self.num_heads_per_rank * self.v_head_dim,
                self.hidden_size,
                dtype=self.dtype,
            )
        )

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders(config)

    def _setup_weight_loaders(self, config: Glm4MoeLiteConfig):
        """>>> PARALLELISM: Replicate the latent projections, shard by head. <<<"""
        set_weight_loader(
            self.q_a_proj_weight,
            SafetensorsWeightLoader(transform=lambda slices, rank: slices[0][:].T),
        )
        set_weight_loader(
            self.q_b_proj_weight,
            q_b_proj_weight_loader(
                self.num_heads_per_rank,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                config.rope_interleave,
            ),
        )
        set_weight_loader(
            self.kv_a_proj_with_mqa_weight,
            kv_a_proj_weight_loader(
                self.kv_lora_rank, self.qk_rope_head_dim, config.rope_interleave
            ),
        )
        kv_b_per_head = self.qk_nope_head_dim + self.v_head_dim
        set_weight_loader(
            self.kv_b_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.num_heads_per_rank * kv_b_per_head,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.num_heads_per_rank * self.v_head_dim,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # -- Shared projections -----------------------------------------------------

    def _project(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Compute ``x @ weight`` for a [T, K] input with NF.qkv_proj. Return [T, N].

        The MLA projections have no bias and no fused norm, so the kernel does
        one matmul. A shape that qkv_tkg cannot shard runs in torch.
        """
        hidden = x.unsqueeze(0)  # [1, T, K]
        if qkv_tkg_refuses(hidden):
            return torch.matmul(x, weight)
        return NF.qkv_proj(hidden=hidden, qkv_weights=weight).squeeze(0)

    def _project_output(self, attn_dt: torch.Tensor) -> torch.Tensor:
        """Project the [Nh * Dv, T] attention output with NF.o_proj. Return [T, H].

        Row ``h * Dv + d`` of the input is element ``d`` of head ``h``. The view
        to [1, N, tile, T] (BNdS) keeps this row order.
        """
        tokens = attn_dt.shape[-1]
        active = attn_dt.reshape(1, -1, self.o_proj_head_tile, tokens)
        return NF.o_proj(active, self.o_proj_weight, None).squeeze(0)  # [T, H]

    def _project_qkv(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-rank Q, K and V. Each has shape [T, Nh_per_rank, 256]."""
        tokens = hidden_states.shape[0]
        nh = self.num_heads_per_rank

        # <-- MODEL-SPECIFIC: low-rank Q path
        q_latent = self.q_a_layernorm(
            self._project(hidden_states, self.q_a_proj_weight)
        )
        q = self._project(q_latent, self.q_b_proj_weight).view(
            tokens, nh, self.qk_head_dim
        )
        q_nope = q[..., : self.qk_nope_head_dim]
        q_rot = q[..., self.qk_nope_head_dim :]

        # <-- MODEL-SPECIFIC: compressed KV path with a shared k RoPE head
        compressed_kv = self._project(hidden_states, self.kv_a_proj_with_mqa_weight)
        kv_latent = self.kv_a_layernorm(compressed_kv[:, : self.kv_lora_rank])
        k_rot = compressed_kv[:, self.kv_lora_rank :]

        cos, sin = position_embeddings  # [T, Dr]
        q_rot = _apply_rotary_emb(q_rot, cos.unsqueeze(1), sin.unsqueeze(1))
        k_rot = _apply_rotary_emb(k_rot, cos, sin)

        kv = self._project(kv_latent, self.kv_b_proj_weight).view(
            tokens, nh, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope = kv[..., : self.qk_nope_head_dim]
        v = kv[..., self.qk_nope_head_dim :]

        q = torch.cat((q_nope, q_rot), dim=-1)
        k = torch.cat(
            (k_nope, k_rot.unsqueeze(1).expand(tokens, nh, self.qk_rope_head_dim)),
            dim=-1,
        )
        return q, k, v.contiguous()

    def _write_kv_cache(
        self, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor, block_size
    ) -> None:
        """>>> PARALLELISM: Write per-rank K/V heads to the paged cache. <<<

        ``paged_slot_indices`` sends a padding slot (-1) to the null block, so
        a padded token never overwrites the KV of a live sequence.
        """
        nkv = self.num_key_value_heads_per_rank
        tokens = slot_mapping.shape[0]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        # [T, Nkv, D] -> [Nkv * T, D] in head-major order
        k_flat = k.transpose(0, 1).reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.transpose(0, 1).reshape(-1, self.head_dim).to(self.v_cache.dtype)

        head_indices = torch.arange(
            nkv, dtype=torch.long, device=k.device
        ).repeat_interleave(tokens)
        block_indices = block_indices.repeat(nkv)
        position_indices = position_indices.repeat(nkv)

        self.k_cache.index_put_((block_indices, head_indices, position_indices), k_flat)
        self.v_cache.index_put_((block_indices, head_indices, position_indices), v_flat)

    # -- Forward dispatch -------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        if is_prefill:
            # >>> PARALLELISM: All-gather from SP before attention <<<
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            return self.forward_prefill(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        return self.forward_decode(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # -- Prefill path -----------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        if meta.get("kv_segment_size"):
            raise NotImplementedError(
                "Glm4MoeLite does not support segmented prefill. Set "
                "max_num_batched_tokens equal to max_model_len, and disable "
                "prefix caching."
            )

        hidden_states = hidden_states.to(self.dtype)
        q, k, v = self._project_qkv(hidden_states, position_embeddings)

        self._write_kv_cache(k, v, meta["slot_mapping"], meta["block_size"])

        # <-- MODEL-SPECIFIC: causal attention, one K/V head for each Q head
        q = q.transpose(0, 1).contiguous()  # [Nh, T, D]
        k = k.transpose(0, 1).contiguous()
        v = v.transpose(0, 1).contiguous()
        attn_output = flash_attention(q, k, v, scale=self.scaling)  # [Nh, T, D]

        # [Nh, T, D] -> [Nh * D, T]
        attn_dt = attn_output.transpose(1, 2).reshape(-1, attn_output.shape[1])
        output = self._project_output(attn_dt)  # [T, H]

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output.contiguous()

    # -- Decode path ------------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]

        batch = block_table.shape[0]
        tokens = hidden_states.shape[0]
        s_decode = tokens // batch
        assert tokens == batch * s_decode

        hidden_states = hidden_states.to(self.dtype)
        q, k, v = self._project_qkv(hidden_states, position_embeddings)

        # Write the new tokens to the cache for the next steps. The attention
        # reads the new tokens from the active K/V, and masks their cache slots.
        self._write_kv_cache(k, v, meta["slot_mapping"], block_size)

        # >>> PARALLELISM: Each rank attends over its own K/V heads <<<
        block_table = block_table.to(torch.int32)
        use_kernel, _ = block_kv_decode_attention_kernel_eligibility(
            q, self.k_cache, block_table, s_decode
        )
        attn_output = block_kv_decode_attention(
            q.to(self.dtype),
            k.to(self.dtype),
            v.to(self.dtype),
            self.k_cache,
            self.v_cache,
            block_table,
            positions,
            self.scaling,
            use_kernel,
        )  # [T, Nh * D]
        output = self._project_output(attn_output.transpose(0, 1))  # [T, H]

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 4: Dense MLP (layer 0 and the shared expert)
# =============================================================================


class Glm4MoeLiteMLP(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig, intermediate_size: int):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        if intermediate_size % self.world_size != 0:
            raise ValueError(
                f"MLP intermediate size ({intermediate_size}) is not divisible by "
                f"the TP size ({self.world_size}). Use a TP size that divides it."
            )
        self.intermediate_size_per_rank = intermediate_size // self.world_size
        dtype = config.torch_dtype
        hidden = config.hidden_size

        self.gate_proj_weight = nn.Parameter(
            torch.empty(hidden, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(hidden, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, hidden, dtype=dtype)
        )

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward_partial(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return this rank's partial sum. The caller combines the TP shards."""
        return NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # >>> PARALLELISM: SP all-gather / reduce-scatter, TP all-reduce <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        output = self.forward_partial(hidden_states)
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 5: MoE (router + routed experts + shared expert)
# =============================================================================


def glm4_moe_lite_route(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    use_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the dense [T, E] FP32 expert affinities of the noaux_tc router.

    Experts that the router does not select get an affinity of zero. The
    logits are FP32(hidden_states) @ router_weight in both paths. The
    correction bias changes only the selection. The affinities come from the
    scores without the bias.

    Args:
        hidden_states: [T, H] input.
        router_weight: [H, E] FP32 router weight.
        e_score_correction_bias: [E] FP32 selection bias.
        top_k: Number of experts for each token.
        routed_scaling_factor: Scale for the selected affinities.
        norm_topk_prob: Normalize the selected affinities to a sum of 1.
        use_kernel: Compute the logits with the router_logits_fp32 NKI kernel.
            Get the value from router_logits_fp32_kernel_eligibility.

    Returns:
        A tuple ``(affinities, topk_idx)``. ``affinities`` is a [T, E] FP32
        tensor. ``topk_idx`` is a [T, top_k] int64 tensor with the selected
        experts.

    Example:
        >>> torch.manual_seed(42)
        >>> aff, idx = glm4_moe_lite_route(
        ...     torch.randn(3, 8), torch.randn(8, 16), torch.zeros(16), 4, 1.8, True
        ... )
        >>> aff.shape, idx.shape
        (torch.Size([3, 16]), torch.Size([3, 4]))
    """
    logits = router_logits_fp32(hidden_states, router_weight, use_kernel)
    scores = torch.sigmoid(logits)
    scores_for_choice = scores + e_score_correction_bias.unsqueeze(0)
    _, topk_idx = torch.topk(scores_for_choice, k=top_k, dim=-1)
    selected = torch.zeros_like(scores).scatter(1, topk_idx, 1.0)
    affinities = scores * selected
    if norm_topk_prob:
        affinities = affinities / (affinities.sum(dim=-1, keepdim=True) + 1e-20)
    return affinities * routed_scaling_factor, topk_idx


class Glm4MoeLiteMoE(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        self.dtype = config.torch_dtype

        if config.moe_intermediate_size % self.world_size != 0:
            raise ValueError(
                f"moe_intermediate_size ({config.moe_intermediate_size}) is not "
                f"divisible by the TP size ({self.world_size}). Use a TP size "
                "that divides it."
            )
        self.intermediate_size_per_rank = (
            config.moe_intermediate_size // self.world_size
        )

        # <-- MODEL-SPECIFIC: FP32 router, replicated on each rank
        self.router_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.num_experts, dtype=torch.float32),
            requires_grad=False,
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32), requires_grad=False
        )
        set_weight_loader(self.router_weight, fp32_transposed_weight_loader())
        set_weight_loader(self.e_score_correction_bias, fp32_weight_loader())

        # >>> PARALLELISM: Experts with a TP-sharded intermediate dim <<<
        # The MoE kernels take gate and up fused as [E, H, 2, I/TP].
        i_rank = self.intermediate_size_per_rank
        self.experts_gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, 2, i_rank, dtype=self.dtype)
        )
        self.experts_down_proj = nn.Parameter(
            torch.empty(self.num_experts, i_rank, self.hidden_size, dtype=self.dtype)
        )
        set_weight_loader(
            self.experts_gate_up_proj,
            fused_gate_up_expert_weight_loader(i_rank, self.num_experts),
        )
        set_weight_loader(
            self.experts_down_proj,
            stacked_expert_weight_loader(i_rank, is_down_proj=True),
        )

        self.shared_experts = Glm4MoeLiteMLP(
            config, config.moe_intermediate_size * config.n_shared_experts
        )

    def _routed_prefill(
        self, hidden_states: torch.Tensor, affinities: torch.Tensor
    ) -> torch.Tensor:
        """Run the routed experts with the blockwise moe_cte kernel."""
        # >>> PARALLELISM: Each rank holds all experts with a sharded I dim <<<
        (
            affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=affinities,
            num_local_experts=self.num_experts,
            num_experts_per_token=self.top_k,
            block_size=MOE_PREFILL_BLOCK_SIZE,
            moe_group=self.tp_group,
            tp_degree=self.world_size,
        )
        return NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=affinities_masked,
            gate_up_proj_weight=self.experts_gate_up_proj,
            down_proj_weight=self.experts_down_proj,
            # <-- MODEL-SPECIFIC: SiLU gate, no bias, no clamp
            activation_function=ActFnType.SiLU,
            block_size=MOE_PREFILL_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

    def _routed_decode(
        self,
        hidden_states: torch.Tensor,
        affinities: torch.Tensor,
        topk_idx: torch.Tensor,
        use_kernel: bool,
    ) -> torch.Tensor:
        """Run the routed experts with the moe_tkg kernel, or the torch fallback."""
        if not use_kernel:
            return self._routed_torch(hidden_states, affinities)
        tokens = hidden_states.shape[0]
        is_all_expert = tokens > MOE_DECODE_SELECTIVE_MAX_TOKENS
        rank_id = None
        if is_all_expert:
            # >>> PARALLELISM: No EP. Each rank holds all experts, so rank 0. <<<
            rank_id = torch.zeros(
                (1, 1), dtype=torch.int32, device=hidden_states.device
            )
        return NF.moe_tkg(
            hidden_input=hidden_states,
            expert_gate_up_weights=self.experts_gate_up_proj,
            expert_down_weights=self.experts_down_proj,
            expert_affinities=affinities,
            expert_index=topk_idx.to(torch.int32),
            is_all_expert=is_all_expert,
            rank_id=rank_id,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.SiLU,
            # nkilib reads the output dtype as an NKI dtype name. A torch
            # dtype fails its size check.
            output_dtype="bfloat16",
        )

    def _routed_torch(
        self, hidden_states: torch.Tensor, affinities: torch.Tensor
    ) -> torch.Tensor:
        """Torch fallback for the routed experts. A zero affinity removes an expert."""
        gate = torch.einsum(
            "th,ehi->eti", hidden_states, self.experts_gate_up_proj[:, :, 0, :]
        )
        up = torch.einsum(
            "th,ehi->eti", hidden_states, self.experts_gate_up_proj[:, :, 1, :]
        )
        inter = F.silu(gate) * up  # [E, T, I/TP]
        inter = (inter.to(torch.float32) * affinities.transpose(0, 1).unsqueeze(-1)).to(
            self.dtype
        )
        return torch.einsum("eti,eih->th", inter, self.experts_down_proj)

    def forward_partial(
        self, hidden_states: torch.Tensor, is_prefill: bool
    ) -> torch.Tensor:
        """Return this rank's partial sum of routed and shared experts."""
        use_router_kernel, _ = router_logits_fp32_kernel_eligibility(
            hidden_states, self.router_weight
        )
        affinities, topk_idx = glm4_moe_lite_route(
            hidden_states,
            self.router_weight,
            self.e_score_correction_bias,
            self.top_k,
            self.routed_scaling_factor,
            self.norm_topk_prob,
            use_kernel=use_router_kernel,
        )  # [T, E], [T, K]

        if is_prefill:
            # The moe_cte gate. The blockwise mapping is input for the kernel
            # only, so the torch path skips it.
            use_kernel = (
                can_run_kernel(hidden_states)
                and self.intermediate_size_per_rank >= MOE_PREFILL_MIN_I_PER_RANK
            )
            if use_kernel:
                routed = self._routed_prefill(hidden_states, affinities)
            else:
                routed = self._routed_torch(hidden_states, affinities)
        else:
            routed = self._routed_decode(
                hidden_states, affinities, topk_idx, can_run_kernel(hidden_states)
            )

        shared = self.shared_experts.forward_partial(hidden_states)
        return routed.to(self.dtype) + shared

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # >>> PARALLELISM: SP all-gather / reduce-scatter, TP all-reduce <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        output = self.forward_partial(hidden_states.to(self.dtype), is_prefill)
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 6: Decoder Layer
# =============================================================================


class Glm4MoeLiteDecoderLayer(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = Glm4MoeLiteRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Glm4MoeLiteRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Glm4MoeLiteAttention(config, layer_idx=layer_idx)
        if layer_idx < config.first_k_dense_replace:
            self.mlp = Glm4MoeLiteMLP(config, config.intermediate_size)
        else:
            self.mlp = Glm4MoeLiteMoE(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states,
            positions,
            position_embeddings,
            attn_metadata,
            is_prefill,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=is_prefill)
        return residual + hidden_states


# =============================================================================
# Section 7: Model Backbone
# =============================================================================


def _is_prefill(attn_metadata: dict) -> bool:
    meta = attn_metadata["layers.0.self_attn"]
    return meta["max_query_len"] > meta["decode_token_threshold"]


class Glm4MoeLiteModel(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP "
                f"size ({self.world_size}). Use a TP size that divides it."
            )

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

        self.layers = nn.ModuleList(
            [
                Glm4MoeLiteDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Glm4MoeLiteRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Glm4MoeLiteRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata)

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
                is_prefill,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP - all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 8: Language Model Head
# =============================================================================


class Glm4MoeLiteForCausalLM(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig):
        super().__init__()
        self.config = config
        self.model = Glm4MoeLiteModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        debug_logits_enabled = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Column-parallel LM head (vocab-sharded) <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Glm4MoeLite does not support inputs_embeds. Give input_ids."
            )

        positions = positions.to(torch.int32)
        is_prefill = _is_prefill(attn_metadata)
        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill length ({T}) must be larger than and divisible by the "
                f"TP size ({self.world_size}) for SP. Use prefill buckets that "
                "the TP size divides."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        # >>> PARALLELISM: Gather sharded logits for logprobs computation <<<
        gathered_logits = None
        if self._gather_logits:
            if self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Glm4MoeLiteConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management ----------------------------------------------------
    # >>> PARALLELISM: KV spec uses per-rank head counts (TP-sharded) <<<

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Allocate the KV cache before the first forward."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading ---------------------------------------------------------

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the TP shard of each parameter from the HF checkpoint.

        The MTP layer (layer ``num_hidden_layers``) is not mapped, so the
        loader does not read it.
        """
        mappings = build_weight_mappings(self.config)
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        # Convert each tensor to the dtype of its parameter. The router stays
        # in FP32.
        param_dtypes = {name: p.dtype for name, p in self.named_parameters()}
        for name, tensor in rank_sharded.items():
            target_dtype = param_dtypes.get(name, self.config.torch_dtype)
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
