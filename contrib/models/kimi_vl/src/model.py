# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Kimi-VL Text Decoder (BF16)
===========================

Implementation of the DeepSeek-V3 style text decoder of Kimi-VL
(``moonshotai/Kimi-VL-A3B-Thinking-2506``) for the native Neuron backend.
The MoonViT vision encoder and the multimodal projector are not part of this
implementation: the model takes text tokens only.

The decoder has these parts:
  - Multi-head latent attention (MLA) with a 576-wide latent KV cache
    (512 normed compressed KV + 64 roped key positional part).
  - One dense MLP layer (layer 0) and 26 MoE layers. Each MoE layer has 64
    routed experts (top-6, sigmoid router with a correction bias) and 2
    shared experts.

The main paths use NKI kernels through the ``vllm_neuron.functional`` (NF) API:
  - Attention projections: NF.qkv_proj (qkv_cte / qkv_tkg) for q_proj,
    kv_a_proj_with_mqa and the kv_b_proj expansion of the latent context.
    NF.o_proj (output_projection_cte) for o_proj.
  - Attention: NF.flash_attention (attention_cte) for full prefill (causal),
    for segmented prefill and for decode (per-query KV bounds).
  - Dense MLP (layer 0) and shared experts: NF.mlp.
  - Routed experts: NF.moe_tkg in all-expert mode for prefill and decode.
The norms, RoPE, the cache write and read, the router, the embedding, the
LM head and the sampler are torch operations. Each NF call has a torch
fallback, which runs in CPU mode (``VLLM_NEURON_CPU_MODE=1``).

Supported parallelism: TP for attention and the dense MLPs, and EP over the
TP group for the routed experts. The router runs on all ranks with
replicated weights.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Kimi-VL-specific.

PARALLELISM SHARDING (TP = tp_size):
  Attention: q_proj, kv_b_proj and o_proj are sharded by head.
             kv_a_proj_with_mqa and kv_a_layernorm are replicated, so each rank
             writes the full latent cache row.
  Dense MLP: gate/up/down are sharded on the intermediate dim.
  MoE:       each rank holds n_routed_experts / tp_size full experts (EP over
             the TP group). The shared experts are sharded on the intermediate
             dim.
  Each block does one all-reduce at the end.
"""

import logging
import os

import torch
import torch.nn.functional as F
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    NormType,
    OProjAttentionLayout,
    QKVOutputLayout,
)
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import try_get_rank_in_group_tensor
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    expert_parallel_grouped_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import KimiVLTextConfig

logger = logging.getLogger(__name__)

# Checkpoint key prefix of the text decoder inside the Kimi-VL checkpoint.
CHECKPOINT_PREFIX = "language_model."

# The checkpoint files that load_weights reads. resolve_checkpoint_dir
# downloads only these files of a pinned Hub revision.
CHECKPOINT_FILE_PATTERNS = ["*.safetensors", "model.safetensors.index.json"]

# <-- MODEL-SPECIFIC: HF builds kv_a_layernorm with the default eps of
# DeepseekV3RMSNorm (1e-6), not with config.rms_norm_eps.
KV_A_LAYERNORM_EPS = 1e-6

# attention_cte reads bound_min and bound_max in tiles of this many query rows.
# A query with per-row bounds is padded to a multiple of this value.
BOUND_Q_TILE = 128


def _projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project ``x`` [B, S, K] with ``weight`` [K, N] through NF.qkv_proj.

    The call uses the BSD layout with no norm, so the kernel is a plain
    projection. Return [B, S, N].

    Example:
        >>> q = _projection(h.unsqueeze(0), w_q)  # doctest: +SKIP
    """
    return NF.qkv_proj(
        hidden=x,
        qkv_weights=weight,
        output_layout=QKVOutputLayout.BSD,
        norm_type=NormType.NO_NORM,
    )


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: HF computes the norm in fp32, casts to the input dtype,
# and then multiplies by the weight.
# =============================================================================


class KimiVLRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: DeepSeek-V3 RoPE on the 64-wide positional part. The
# checkpoint stores the rotary pairs interleaved, so the input is
# de-interleaved before rotate_half.
# =============================================================================


class KimiVLRotaryEmbedding(nn.Module):
    def __init__(self, config: KimiVLTextConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.dim = config.qk_rope_head_dim

    def forward(
        self, positions: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin with the shape [T, rope_dim]."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.dim, 2, dtype=torch.float32, device=device)
                / self.dim
            )
        )
        freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _deinterleave(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    return x.reshape(*x.shape[:-1], d // 2, 2).transpose(-1, -2).reshape(x.shape)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply DeepSeek-V3 RoPE. ``x`` is [T, ..., d]; cos and sin are [T, d]."""
    while cos.dim() < x.dim():
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    x = _deinterleave(x)
    return x * cos + _rotate_half(x) * sin


# =============================================================================
# Section 3: Multi-head Latent Attention
# =============================================================================


class KimiVLAttention(nn.Module):
    """MLA attention with a latent KV cache and TP head sharding.

    >>> PARALLELISM: TP <<<
    - Each rank holds num_heads / tp_size query heads and the matching rows of
      kv_b_proj and o_proj.
    - Each rank computes the full latent row and writes it to its own cache.
    - The partial o_proj output is all-reduced.

    <-- MODEL-SPECIFIC:
    - q_lora_rank is None (a direct q_proj).
    - The cache row is [kv_a_layernorm(compressed_kv) | rope(k_pe)].
    - The attention expands the latent through kv_b_proj (no weight
      absorption), as the HF model does.
    """

    def __init__(self, config: KimiVLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_head_dim = config.qk_head_dim
        self.kv_cache_dim = config.kv_cache_dim
        self.softmax_scale = self.q_head_dim**-0.5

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
        kv_b_per_head = self.qk_nope_head_dim + self.v_head_dim

        # Parameters are stored as [in, out].
        self.q_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size,
                self.num_heads_per_rank * self.q_head_dim,
                dtype=self.dtype,
            )
        )
        self.kv_a_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.kv_cache_dim, dtype=self.dtype)
        )
        self.kv_a_layernorm = KimiVLRMSNorm(
            self.kv_lora_rank, KV_A_LAYERNORM_EPS, self.dtype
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

        # Latent KV cache [num_blocks, 1, block_size, kv_cache_dim], bound by
        # bind_kv_cache().
        self.kv_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: Head sharding of the checkpoint tensors. <<<"""
        set_weight_loader(
            self.q_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.num_heads_per_rank * self.q_head_dim,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.kv_a_proj_weight,
            SafetensorsWeightLoader(transform=lambda slices, rank: slices[0][:].T),
        )
        set_weight_loader(
            self.kv_b_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.num_heads_per_rank
                * (self.qk_nope_head_dim + self.v_head_dim),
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

    def _write_cache(self, latent: torch.Tensor, meta: dict) -> None:
        """Write the latent rows [T, kv_cache_dim] to the paged cache.

        ``paged_slot_indices`` sends a padding slot (-1) to the null block 0.
        """
        block_size = meta["block_size"]
        num_blocks = self.kv_cache.shape[0]
        block_indices, position_indices = paged_slot_indices(
            meta["slot_mapping"].to(torch.long), block_size, num_blocks
        )
        head_indices = torch.zeros_like(block_indices)
        self.kv_cache.index_put_(
            (block_indices, head_indices, position_indices),
            latent.to(self.kv_cache.dtype),
        )

    def _read_cache(self, block_table: torch.Tensor) -> torch.Tensor:
        """Gather the latent context [B, S_ctx, kv_cache_dim] by block table."""
        # The runner marks an unused block table entry with -1. Redirect it to
        # the null block. The attention bounds remove these positions.
        block_table = torch.where(
            block_table < 0, torch.zeros_like(block_table), block_table
        ).to(torch.long)
        B, max_blocks = block_table.shape
        block_size = self.kv_cache.shape[2]
        ctx = torch.index_select(self.kv_cache, 0, block_table.reshape(-1))
        return ctx.reshape(B, max_blocks * block_size, self.kv_cache_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]
        kv_segment_size = meta.get("kv_segment_size")

        hidden_states = hidden_states.to(self.dtype)
        T = hidden_states.shape[0]
        nh = self.num_heads_per_rank
        cos, sin = position_embeddings

        # -- Step 1: projections (NF.qkv_proj) ---------------------------------
        # The norm stays in torch (HF numerics), so the projections use no
        # fused norm. q_proj and kv_a_proj keep separate checkpoint weights.
        h3 = hidden_states.unsqueeze(0)  # [1, T, H]
        q = _projection(h3, self.q_proj_weight)
        q = q.squeeze(0).view(T, nh, self.q_head_dim)
        q_nope = q[..., : self.qk_nope_head_dim]
        q_pe = apply_rope(q[..., self.qk_nope_head_dim :], cos, sin)

        ckv = _projection(h3, self.kv_a_proj_weight).squeeze(0)
        ckv_normed = self.kv_a_layernorm(ckv[:, : self.kv_lora_rank])
        k_pe = apply_rope(ckv[:, self.kv_lora_rank :], cos, sin)
        latent = torch.cat([ckv_normed, k_pe], dim=-1)  # [T, 576]

        # -- Step 2: KV cache write -------------------------------------------
        self._write_cache(latent, meta)

        # -- Step 3: select the context ---------------------------------------
        full_prefill = is_prefill and not kv_segment_size
        if full_prefill:
            # Full prefill: the context is the current chunk. Padded tokens are
            # at the end, so the causal mask by token index is correct. The
            # factory rejects a configuration in which a prompt takes more
            # than one prefill step without segmented prefill.
            B, Sq = 1, T
            ctx = latent.unsqueeze(0)
        else:
            # Segmented prefill (one request) or decode (B requests): read the
            # context from the cache. The cache already holds this step.
            block_table = meta["block_table_tensor"]
            if is_prefill:
                block_table = block_table[:1]
            B = block_table.shape[0]
            Sq = T // B
            ctx = self._read_cache(block_table)

        # -- Step 4: expand the latent through kv_b_proj (NF.qkv_proj) -------
        S = ctx.shape[1]
        # The kernel reads a dense [B, S, kv_lora_rank] input.
        ckv_ctx = ctx[..., : self.kv_lora_rank].contiguous()
        kpe_ctx = ctx[..., self.kv_lora_rank :]
        kv = _projection(ckv_ctx, self.kv_b_proj_weight)
        kv = kv.view(B, S, nh, self.qk_nope_head_dim + self.v_head_dim)
        k_nope = kv[..., : self.qk_nope_head_dim].permute(0, 2, 1, 3)
        value = kv[..., self.qk_nope_head_dim :].permute(0, 2, 1, 3)
        k_pe_heads = kpe_ctx.unsqueeze(1).expand(B, nh, S, self.qk_rope_head_dim)
        key = torch.cat([k_nope, k_pe_heads], dim=-1)  # [B, nh, S, 192]

        query = torch.cat([q_nope, q_pe], dim=-1)  # [T, nh, 192]
        query = query.view(B, Sq, nh, self.q_head_dim).permute(0, 2, 1, 3)

        # -- Step 5: attention (NF.flash_attention, softmax in fp32) -----------
        # The kernel batch is (request, head). K uses the [batch, S, d] layout.
        key = key.reshape(B * nh, S, self.q_head_dim)
        value = value.reshape(B * nh, S, self.v_head_dim)
        if full_prefill:
            query = query.reshape(B * nh, Sq, self.q_head_dim)
            bound_min = bound_max = None
            Sq_pad = Sq
        else:
            # Each query row attends to the keys [0, position]. The kernel
            # reads the bounds in tiles of BOUND_Q_TILE query rows, so pad the
            # query rows to a multiple of BOUND_Q_TILE. A padded row attends to
            # key 0 only, and the slice below removes it.
            Sq_pad = -(-Sq // BOUND_Q_TILE) * BOUND_Q_TILE
            query = F.pad(query, (0, 0, 0, Sq_pad - Sq))
            query = query.reshape(B * nh, Sq_pad, self.q_head_dim)
            q_end = positions.to(torch.int32).view(B, Sq) + 1
            q_end = F.pad(q_end, (0, Sq_pad - Sq), value=1)
            bound_max = q_end.repeat_interleave(nh, dim=0).unsqueeze(-1)
            bound_min = torch.zeros_like(bound_max)

        attn = NF.flash_attention(
            query,
            key,
            value,
            scale=self.softmax_scale,
            causal_mask=full_prefill,
            tp_q=True,
            tp_k=True,
            bound_min=bound_min,
            bound_max=bound_max,
        )  # [B * nh, Sq_pad, v]
        attn = attn.view(B, nh, Sq_pad, self.v_head_dim)[:, :, :Sq]
        attn = attn.permute(0, 2, 1, 3).reshape(T, nh * self.v_head_dim)

        # -- Step 6: output projection (NF.o_proj) ------------------------------
        # Give the kernel the [1, N, d, T] (BNdS) layout.
        active = attn.transpose(0, 1).reshape(1, nh, self.v_head_dim, T)
        output = NF.o_proj(
            active,
            self.o_proj_weight,
            None,
            attention_layout=OProjAttentionLayout.BNdS,
        ).squeeze(0)  # [T, H]

        # >>> PARALLELISM: Combine the head shards <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 4: Dense MLP (layer 0 and the shared experts)
# =============================================================================


class KimiVLMLP(nn.Module):
    """SwiGLU MLP sharded on the intermediate dim. It does no collective.

    The MLP uses NF.mlp with no fused norm.
    """

    def __init__(self, config: KimiVLTextConfig, intermediate_size: int):
        super().__init__()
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
        inter = self.intermediate_size_per_rank
        self.gate_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, hidden, dtype=dtype))

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=inter,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=inter,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward_partial(self, x: torch.Tensor) -> torch.Tensor:
        """Return this rank's partial MLP output (before the all-reduce)."""
        return NF.mlp(
            x,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            norm_type=NormType.NO_NORM,
        )


class KimiVLDenseMLP(KimiVLMLP):
    """Dense MLP block with one TP all-reduce."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.forward_partial(x)
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 5: Mixture of Experts
# =============================================================================


def _stack_gate_up(slices: list, rank: int) -> torch.Tensor:
    """Stack [gate_0..gate_{n-1}, up_0..up_{n-1}] to [n, H, 2, I].

    Each checkpoint slice is one expert weight in the [I, H] layout.
    """
    n = len(slices) // 2
    return torch.stack(
        [torch.stack([slices[e][:].T, slices[n + e][:].T], dim=1) for e in range(n)],
        dim=0,
    )


def _stack_down(slices: list, rank: int) -> torch.Tensor:
    """Stack [down_0..down_{n-1}] ([H, I] each) to [n, I, H]."""
    return torch.stack([s[:].T for s in slices], dim=0)


class KimiVLMoE(nn.Module):
    """Routed experts plus shared experts.

    >>> PARALLELISM: EP over the TP group <<<
    Rank r holds the full experts [r * E_l, (r + 1) * E_l), with
    E_l = n_routed_experts / tp_size. The shared experts are sharded on their
    intermediate dim. The router weight and the correction bias are
    replicated. The block does one all-reduce for the routed and the shared
    output.

    <-- MODEL-SPECIFIC: DeepSeek-V3 noaux_tc router with n_group == 1.
    - scores = sigmoid(x @ W^T) in fp32, as the HF model computes it.
    - The top-k choice uses scores + e_score_correction_bias.
    - The weights come from scores (not from the biased scores), are
      normalized to sum 1, and are multiplied by routed_scaling_factor.

    The routed experts use NF.moe_tkg in all-expert mode for prefill and
    decode. The kernel computes each local expert for each token and scales
    the expert output by the dense routing weight (POST_SCALE). An unselected
    expert has the weight zero. This gives static shapes.
    """

    def __init__(self, config: KimiVLTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        if self.num_experts % self.world_size != 0:
            raise ValueError(
                f"n_routed_experts ({self.num_experts}) is not divisible by the "
                f"TP size ({self.world_size}). Use a TP size that divides it."
            )
        # >>> PARALLELISM: local experts of this rank <<<
        self.num_local_experts = self.num_experts // self.world_size
        self.moe_intermediate_size = config.moe_intermediate_size
        dtype = config.torch_dtype
        hidden = config.hidden_size
        local = self.num_local_experts
        inter = self.moe_intermediate_size

        # Router (replicated). The weight is in the model dtype, and the
        # router computes in fp32 as the HF model does. The checkpoint stores
        # the correction bias in fp32, and the parameter keeps that dtype.
        self.gate_weight = nn.Parameter(
            torch.empty(self.num_experts, hidden, dtype=dtype)
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(self.num_experts, dtype=torch.float32)
        )

        # Local routed experts in the moe_tkg layout.
        self.experts_gate_up_weight = nn.Parameter(
            torch.empty(local, hidden, 2, inter, dtype=dtype)
        )
        self.experts_down_weight = nn.Parameter(
            torch.empty(local, inter, hidden, dtype=dtype)
        )

        self.shared_experts = KimiVLMLP(
            config, config.moe_intermediate_size * config.n_shared_experts
        )

        local_experts = list(range(self.rank * local, (self.rank + 1) * local))
        set_weight_loader(
            self.experts_gate_up_weight,
            expert_parallel_grouped_loader(
                local_expert_indices=local_experts,
                original_loader=SafetensorsWeightLoader(transform=_stack_gate_up),
                total_num_experts=self.num_experts,
            ),
        )
        set_weight_loader(
            self.experts_down_weight,
            expert_parallel_grouped_loader(
                local_expert_indices=local_experts,
                original_loader=SafetensorsWeightLoader(transform=_stack_down),
                total_num_experts=self.num_experts,
            ),
        )

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the dense routing weights [T, E] (fp32) and the top-k ids."""
        logits = torch.matmul(x.to(torch.float32), self.gate_weight.to(torch.float32).T)
        scores = torch.sigmoid(logits)
        choice = scores + self.e_score_correction_bias.to(torch.float32)[None, :]
        # Select the top-k experts by a threshold at the k-th largest biased
        # score. This avoids a scatter and keeps the shapes static.
        top_values, top_ids = torch.topk(choice, k=self.top_k, dim=-1, sorted=True)
        selected = choice >= top_values[:, -1:]
        weights = torch.where(selected, scores, torch.zeros_like(scores))
        if self.top_k > 1 and self.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.routed_scaling_factor, top_ids.to(torch.int32)

    def _ep_rank_id(self, x: torch.Tensor) -> torch.Tensor:
        """Return the [[rank]] int32 tensor that selects the local experts.

        >>> PARALLELISM: Use the stamped rank tensor of the TP group. A
        Python int makes one graph for each rank. <<<
        """
        if self.world_size == 1:
            return torch.zeros((1, 1), dtype=torch.int32, device=x.device)
        rank_tensor = try_get_rank_in_group_tensor(self.tp_group)
        if rank_tensor is None:
            return torch.full((1, 1), self.rank, dtype=torch.int32, device=x.device)
        return rank_tensor.reshape(1, 1).to(torch.int32)

    def _routed_experts_torch(
        self, x: torch.Tensor, weights: torch.Tensor, rank_id: torch.Tensor
    ) -> torch.Tensor:
        """Torch fallback with the semantics of the all-expert kernel.

        The expert outputs are in the model dtype. The weighted sum over the
        local experts is in fp32.
        """
        T = x.shape[0]
        local_weights = torch.index_select(
            weights.view(T, self.world_size, self.num_local_experts),
            1,
            rank_id.reshape(1).to(torch.long),
        ).squeeze(1)  # [T, E_l]
        gate_up = torch.einsum("th,ehgi->tegi", x, self.experts_gate_up_weight)
        act = F.silu(gate_up[:, :, 0]) * gate_up[:, :, 1]
        out = torch.einsum("tei,eih->teh", act, self.experts_down_weight)
        out = out.to(torch.float32) * local_weights.to(torch.float32).unsqueeze(-1)
        return out.sum(dim=1).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights, top_ids = self.route(x)  # [T, E] fp32, [T, K] int32
        rank_id = self._ep_rank_id(x)
        if can_run_kernel(x) and self.experts_down_weight.dtype == torch.bfloat16:
            routed = NF.moe_tkg(
                hidden_input=x,
                expert_gate_up_weights=self.experts_gate_up_weight,
                expert_down_weights=self.experts_down_weight,
                # The kernel uses the affinity dtype as the I/O dtype, so give
                # the affinities in the model dtype.
                expert_affinities=weights.to(x.dtype),
                expert_index=top_ids,
                is_all_expert=True,
                rank_id=rank_id,
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                activation_fn=ActFnType.SiLU,
            )
        else:
            routed = self._routed_experts_torch(x, weights, rank_id)

        output = routed + self.shared_experts.forward_partial(x)
        # >>> PARALLELISM: Combine the expert and the intermediate shards <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 6: Decoder Layer
# =============================================================================


class KimiVLDecoderLayer(nn.Module):
    def __init__(self, config: KimiVLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = KimiVLRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = KimiVLRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = KimiVLAttention(config, layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)
        if self.is_moe:
            self.mlp = KimiVLMoE(config)
        else:
            self.mlp = KimiVLDenseMLP(config, config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states, positions, position_embeddings, attn_metadata
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


# =============================================================================
# Section 7: Model Backbone
# =============================================================================


class KimiVLTextModel(nn.Module):
    def __init__(self, config: KimiVLTextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Vocab-sharded embedding (no SP scatter) <<<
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
            [KimiVLDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = KimiVLRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = KimiVLRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        return self.norm(hidden_states)


# =============================================================================
# Section 8: Language Model Head
# =============================================================================


class KimiVLForCausalLM(nn.Module):
    """Kimi-VL text decoder with the LM head and the optional sampler."""

    def __init__(self, config: KimiVLTextConfig):
        super().__init__()
        self.config = config
        self.model = KimiVLTextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP size "
                f"({self.world_size}). Use a TP size that divides it."
            )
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
                "This Kimi-VL implementation does not take inputs_embeds. It has "
                "no vision encoder. Send text-only prompts."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "This Kimi-VL implementation does not support speculative "
                "decoding. Remove the speculative config."
            )

        positions = positions.to(torch.int32)
        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        if sampling_positions is not None:
            hidden_states = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )
        logits = self.lm_head(hidden_states)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = (
                self.tp_group.all_gather(logits, dim=1)
                if self.world_size > 1
                else logits
            )
        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ):
        config = KimiVLTextConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.model.layers):
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=1,
                    head_size=layer.self_attn.kv_cache_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                    key_only=True,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Allocate the cache from get_kv_spec() before the forward."
                )
            layer.self_attn.kv_cache = kv_caches[layer_name][0]

    # -- Weight Loading -------------------------------------------------------

    def get_weight_mappings(self, prefix: str = CHECKPOINT_PREFIX) -> dict:
        """Map each parameter name to its checkpoint key or keys."""
        cfg = self.config
        m = {
            "model.embed_tokens.weight": f"{prefix}model.embed_tokens.weight",
            "model.norm.weight": f"{prefix}model.norm.weight",
            "lm_head.weight": f"{prefix}lm_head.weight",
        }
        if cfg.tie_word_embeddings:
            m["lm_head.weight"] = f"{prefix}model.embed_tokens.weight"
        for i, layer in enumerate(self.model.layers):
            p = f"model.layers.{i}"
            c = f"{prefix}model.layers.{i}"
            m[f"{p}.input_layernorm.weight"] = f"{c}.input_layernorm.weight"
            m[f"{p}.post_attention_layernorm.weight"] = (
                f"{c}.post_attention_layernorm.weight"
            )
            m[f"{p}.self_attn.q_proj_weight"] = f"{c}.self_attn.q_proj.weight"
            m[f"{p}.self_attn.kv_a_proj_weight"] = (
                f"{c}.self_attn.kv_a_proj_with_mqa.weight"
            )
            m[f"{p}.self_attn.kv_a_layernorm.weight"] = (
                f"{c}.self_attn.kv_a_layernorm.weight"
            )
            m[f"{p}.self_attn.kv_b_proj_weight"] = f"{c}.self_attn.kv_b_proj.weight"
            m[f"{p}.self_attn.o_proj_weight"] = f"{c}.self_attn.o_proj.weight"
            if layer.is_moe:
                m[f"{p}.mlp.gate_weight"] = f"{c}.mlp.gate.weight"
                m[f"{p}.mlp.e_score_correction_bias"] = (
                    f"{c}.mlp.gate.e_score_correction_bias"
                )
                # The EP loaders select the local experts from these lists.
                experts = range(cfg.n_routed_experts)
                m[f"{p}.mlp.experts_gate_up_weight"] = [
                    f"{c}.mlp.experts.{e}.{name}_proj.weight"
                    for name in ("gate", "up")
                    for e in experts
                ]
                m[f"{p}.mlp.experts_down_weight"] = [
                    f"{c}.mlp.experts.{e}.down_proj.weight" for e in experts
                ]
                for name in ("gate", "up", "down"):
                    m[f"{p}.mlp.shared_experts.{name}_proj_weight"] = (
                        f"{c}.mlp.shared_experts.{name}_proj.weight"
                    )
            else:
                for name in ("gate", "up", "down"):
                    m[f"{p}.mlp.{name}_proj_weight"] = f"{c}.mlp.{name}_proj.weight"
        return m

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text decoder weights from a Kimi-VL checkpoint.

        The vision tower and the projector weights stay unused.
        """
        checkpoint_path = resolve_checkpoint_dir(checkpoint_path, cache_dir)
        mappings = self.get_weight_mappings()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        # Cast each tensor to the dtype of its parameter. Most parameters use
        # the model dtype. The router correction bias uses fp32, the dtype of
        # the checkpoint tensor.
        params = dict(self.named_parameters())
        for name, tensor in rank_sharded.items():
            target_dtype = (
                params[name].dtype if name in params else self.config.torch_dtype
            )
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        missing = set(mappings) - set(rank_sharded)
        if missing:
            raise RuntimeError(
                f"The checkpoint load did not give {len(missing)} parameters, for "
                f"example {sorted(missing)[:3]}. Make sure that the checkpoint is "
                "a complete Kimi-VL checkpoint."
            )
        self.load_state_dict(rank_sharded, strict=False, assign=True)


def resolve_checkpoint_dir(
    checkpoint_path: str, cache_dir: str | None, vllm_config=None
) -> str:
    """Return the checkpoint to load: a local directory, or the Hub id unchanged.

    ``SafetensorsCheckpoint`` reads a Hub id at its default branch. With
    ``--revision`` (``LLM(revision=...)``), vLLM reads the config and the
    tokenizer at that revision. This function downloads the weight files of the
    same revision (``CHECKPOINT_FILE_PATTERNS``) and returns their snapshot
    directory, so the weights match the config. A local directory, a Hub id
    without a revision and ``--load-format dummy`` keep the given path.

    Args:
        checkpoint_path: The model path or Hub id that vLLM gives
            ``load_weights``.
        cache_dir: The download directory (``--download-dir``), or None for the
            HF cache.
        vllm_config: The vLLM config. None reads the current one.

    Returns:
        The path for ``SafetensorsCheckpoint``.
    """
    if os.path.isdir(checkpoint_path):
        return checkpoint_path
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    revision = getattr(model_config, "revision", None)
    load_format = getattr(getattr(vllm_config, "load_config", None), "load_format", "")
    if not revision or load_format == "dummy":
        return checkpoint_path

    from huggingface_hub import snapshot_download

    logger.info("Resolving %s at revision %s", checkpoint_path, revision)
    return snapshot_download(
        checkpoint_path,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=CHECKPOINT_FILE_PATTERNS,
    )
