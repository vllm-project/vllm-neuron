# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
FlexOlmo BF16 Implementation
============================

FlexOlmo on the neuron_native route.
Reference checkpoint: allenai/FlexOlmo-7x7B-1T (32 layers, MHA 32/32,
head_dim=128, 7 experts, top-k 7, no top-k renormalization).

Supported parallelism: TP (with SP during prefill). EP is not supported,
because the expert count (7) is prime.

The structure follows the plugin's Qwen3 decoder (vllm_neuron/model/qwen3).
Key differences from Qwen3:
  - Post-norm decoder layer:
        h   = x + post_attention_layernorm(attn(x))
        out = h + post_feedforward_layernorm(moe(h))
    There is no input RMSNorm.
  - Q-norm and K-norm are RMSNorms over the full projected width
    (heads * head_dim), not per head. Each rank holds a part of the width, so
    the sum of squares goes through one TP all-reduce.
  - Each layer is a mixture of experts with SiLU gated experts.

Kernel paths:
  - QKV projection (both phases): NF.qkv_proj.
  - Prefill attention: NF.flash_attention or NF.segmented_attention.
  - Prefill output projection: NF.o_proj.
  - Decode attention + output projection: NF.attention_decode. The Q/K norm
    needs the full width, so it cannot run inside the kernel. The model gives
    the kernel the normalized and rotated Q, K and V as the input X with an
    identity W_qkv, and cos=None so that the kernel does not apply RoPE again.
    The kernel returns the new K/V, and scatter_new_kv writes them into the
    paged cache.
  - Prefill experts: NF.moe_cte (shard_on_block).
  - Decode experts: NF.moe_tkg (all-expert mode).
  - Router: the router_topk NKI kernel through _nki_router_impl of
    vllm_neuron.functional.moe.router, because the NF.router gate keeps the
    kernel off for all models at this release. NF.router (torch) is the
    fallback when _can_use_nki_router() is False.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    FlexOlmo-specific code.
"""

import logging

import nki.language as nl
import torch
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.moe.router import (
    RouterComputationOrder,
    _nki_router_impl,
)
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import FlexOlmoConfig

logger = logging.getLogger(__name__)

# The MoE kernels tile the expert intermediate dimension in units of 128.
_INTERMEDIATE_ALIGN = 128


def padded_intermediate_size_per_rank(intermediate_size: int, tp_degree: int) -> int:
    """Return the per-rank expert intermediate size after the zero pad."""
    real = intermediate_size // tp_degree
    return -(-real // _INTERMEDIATE_ALIGN) * _INTERMEDIATE_ALIGN


def _can_use_nki_router(
    hidden_states: torch.Tensor, num_experts: int, top_k: int
) -> bool:
    """Return True if the router_topk NKI kernel accepts this router call.

    The constraints are the same as the constraints in the NF.router kernel gate.
    """
    if not can_run_kernel(hidden_states):
        return False
    tokens, hidden = hidden_states.shape
    if top_k > 8 or num_experts > 512 or hidden % 128 != 0:
        return False
    return tokens <= 128 or (tokens <= 2048 and tokens % 128 == 0)


def _new_kv_to_4d(
    K_new: torch.Tensor, V_new: torch.Tensor, batch: int, num_kv_heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the decode K/V outputs in the 4D layout of scatter_new_kv.

    scatter_new_kv takes K_new [d_head, B, kv_heads, S] and V_new
    [B, kv_heads, S, d_head]. With one KV head for each rank, the decode
    kernel drops the head axis and gives K_new [d_head, B, S] and V_new
    [B, S, d_head]. The torch fallback of NF.attention_decode gives K_new
    [d_head, B * kv_heads, S] for any head count. Both 3D forms have the
    memory order of the 4D layout, so a reshape restores the head axis.
    """
    if K_new.dim() == 3:
        d_head, _, s = K_new.shape
        K_new = K_new.reshape(d_head, batch, num_kv_heads, s)
    if V_new.dim() == 3:
        V_new = V_new.unsqueeze(1)
    return K_new, V_new


# >>> PARALLELISM: Sum the TP partial outputs in fp32 <<<
# A bf16 collective rounds each partial sum of the TP ranks. HF does the full
# contraction in one fp32 accumulation and rounds one time. Sum in fp32 and
# cast one time, to keep the full-model logits near the HF bf16 error.
def _all_reduce_fp32(group, x: torch.Tensor) -> torch.Tensor:
    return group.all_reduce(x.to(torch.float32)).to(x.dtype)


def _reduce_scatter_fp32(group, x: torch.Tensor) -> torch.Tensor:
    return group.reduce_scatter(x.to(torch.float32), dim=0).to(x.dtype)


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: HF FlexOlmoRMSNorm. Compute in fp32, multiply the weight
#     in fp32, then cast to the input dtype.
# =============================================================================


class FlexOlmoRMSNorm(nn.Module):
    """RMS Normalization over the last dimension."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: Standard RoPE (rotate_half), rope_theta = 500000.
# =============================================================================


class FlexOlmoRotaryEmbedding(nn.Module):
    """Standard RoPE. The model computes cos and sin in fp32."""

    def __init__(self, config: FlexOlmoConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x [T, heads, Dh] with cos/sin [T, Dh]."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return x * cos + _rotate_half(x) * sin


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (full-width Q/K RMSNorm before RoPE, no bias)
# =============================================================================


class FlexOlmoAttention(nn.Module):
    """Multi-head attention with TP head sharding and full-width Q/K norm.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks (no KV replication)
    - Prefill: all-gather -> QKV -> Q/K norm -> RoPE -> attn -> O proj -> reduce-scatter
    - Decode: QKV -> Q/K norm -> RoPE -> decode megakernel -> all-reduce

    <-- MODEL-SPECIFIC:
    - Q/K RMSNorm over heads * head_dim. The sum of squares is all-reduced.
    - No attention bias, no sinks, no sliding window
    """

    def __init__(self, config: FlexOlmoConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        self.rms_norm_eps = config.rms_norm_eps

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding <<<
        # The full-width K norm sums K over the TP ranks. KV replication would
        # count each K head more than one time, so it is not supported.
        if (
            self.num_attention_heads % self.world_size != 0
            or self.num_key_value_heads % self.world_size != 0
        ):
            raise ValueError(
                f"The TP degree ({self.world_size}) must divide the Q head count "
                f"({self.num_attention_heads}) and the KV head count "
                f"({self.num_key_value_heads}). Use a smaller TP degree."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank = self.num_key_value_heads // self.world_size
        self.num_kv_replicas = 1
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_size = qkv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]
        self.q_full_width = self.num_attention_heads * self.head_dim
        self.k_full_width = self.num_key_value_heads * self.head_dim

        # <-- MODEL-SPECIFIC: Full-width Q/K norm. Each rank holds its shard
        #     of the gamma vector.
        self.q_norm_weight = nn.Parameter(torch.ones(q_size, dtype=self.dtype))
        self.k_norm_weight = nn.Parameter(torch.ones(kv_size, dtype=self.dtype))

        # KV caches bound externally (bind_kv_cache). The factory refuses a
        # quantized KV cache, so the cache dtype is bfloat16.
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of QKV, O-proj and Q/K norm weights. <<<"""
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                shard_dim=1,
                num_shards=self.world_size,
                is_storage_transposed=True,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.q_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.q_norm_weight,
            sharding_weight_loader(
                shard_dim=0, shard_size=self.q_size, num_shards=self.world_size
            ),
        )
        set_weight_loader(
            self.k_norm_weight,
            sharding_weight_loader(
                shard_dim=0, shard_size=self.kv_size, num_shards=self.world_size
            ),
        )

    # ── Shared projection: QKV -> full-width Q/K norm -> RoPE ─────────────

    def _project_qkv(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return q [T, Nq, Dh], k [T, Nkv, Dh] and v [T, Nkv, Dh] in the model dtype.

        Q and K are normalized over the full width and rotated.
        """
        tokens = hidden_states.shape[0]

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # <-- MODEL-SPECIFIC: Full-width RMSNorm. Sum the squares in fp32 on
        #     each rank, then all-reduce the [T, 2] partial sums.
        q32 = q.to(torch.float32)
        k32 = k.to(torch.float32)
        sum_sq = torch.stack(
            [q32.pow(2).sum(dim=-1), k32.pow(2).sum(dim=-1)], dim=-1
        )  # [T, 2]
        if self.world_size > 1:
            sum_sq = self.tp_group.all_reduce(sum_sq)
        q_rstd = torch.rsqrt(sum_sq[:, 0:1] / self.q_full_width + self.rms_norm_eps)
        k_rstd = torch.rsqrt(sum_sq[:, 1:2] / self.k_full_width + self.rms_norm_eps)
        # HF casts the normalized value to the model dtype before RoPE.
        q = (self.q_norm_weight * (q32 * q_rstd)).to(self.dtype)
        k = (self.k_norm_weight * (k32 * k_rstd)).to(self.dtype)

        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim)
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)

        # HF applies RoPE with fp32 cos/sin and casts the result one time.
        cos, sin = position_embeddings
        cos = cos.to(torch.float32)
        sin = sin.to(torch.float32)
        q = _apply_rope(q.to(torch.float32), cos, sin).to(self.dtype)
        k = _apply_rope(k.to(torch.float32), cos, sin).to(self.dtype)
        return q, k, v

    # ── Forward dispatch ──────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<"""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # ── Prefill path ──────────────────────────────────────────────────────

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)

        q, k, v = self._project_qkv(hidden_states, position_embeddings)
        # [T, Nh, Dh] -> [Nh, T, Dh]
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)

        # Update KV cache
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        # A padding slot (-1) goes to the null block (paged_slot_indices).
        k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        head_indices_for_put = torch.arange(
            self.num_key_value_heads_per_rank,
            dtype=torch.long,
            device=hidden_states.device,
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(self.num_key_value_heads_per_rank)
        position_indices_for_put = position_indices.repeat(
            self.num_key_value_heads_per_rank
        )

        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_flat,
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_flat,
        )

        # Attention — no sinks, no sliding window
        if kv_segment_size:
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=block_table,
                prior_tokens=cached_seq_len,
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
            )
        else:
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)
            attn_output = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )

        # Output projection
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = _reduce_scatter_fp32(self.tp_group, attn_output)

        return attn_output.contiguous()

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """>>> PARALLELISM: Decode megakernel with TP. <<<

        <-- MODEL-SPECIFIC: The kernel input X is cat(q, k, v) after the
        full-width norm and RoPE. W_qkv is the identity, so the kernel
        projection is exact. cos=None makes the kernel skip RoPE.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"Decode token count ({tokens}) is not a multiple of the batch size "
            f"({B}). Make the decode token count a multiple of the batch size."
        )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank

        q, k, v = self._project_qkv(hidden_states, position_embeddings)
        X = torch.cat(
            [
                q.reshape(tokens, self.q_size),
                k.reshape(tokens, self.kv_size),
                v.reshape(tokens, self.kv_size),
            ],
            dim=-1,
        ).view(B, S_decode, self.qkv_size)
        # Create the identity in forward. The runner builds the model on the
        # meta device, so a buffer does not get real values.
        W_identity = torch.eye(self.qkv_size, dtype=self.dtype, device=X.device)

        # GQA layout (nkh > 1, for example TP 8 with 4 KV heads per rank) keeps
        # the 4D cache and passes vLLM's shared 2D block table as is.
        # attention_decode builds the kernel's per-head table from it. With one
        # KV head per rank, squeeze the head axis for the kernel's 3D cache.
        active_blocks_table = block_table.to(torch.int32)
        if nkh > 1:
            k_cache = self.k_cache
            v_cache = self.v_cache
        else:
            k_cache = (
                self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            )
            v_cache = (
                self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            )

        assert positions is not None
        pos_ids = positions.view(1, B * S_decode)
        # The mask layout depends on the KV heads of the cache that the
        # kernel reads (cache_kv_heads).
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids.to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(v_cache),
        )

        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.qkv_size,
            rmsnorm_X_enabled=False,
            W_qkv=W_identity,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=None,
            sin=None,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=None,
            v_scale=None,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        K_new, V_new = _new_kv_to_4d(K_new, V_new, B, nkh)

        scatter_new_kv(
            self.k_cache,
            self.v_cache,
            K_new,
            V_new,
            slot_mapping,
            block_size,
            nkh,
            self.head_dim,
        )

        output = output.reshape(tokens, self.hidden_size)

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            output = _all_reduce_fp32(self.tp_group, output)

        return output


# =============================================================================
# Section 4: Sparse MoE block
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (softmax router, all 7 experts, SiLU gated experts)
# =============================================================================


def expert_gate_up_weight_loader(
    num_experts: int,
    intermediate_size: int,
    tp_degree: int,
    padded_size: int,
    dtype: torch.dtype,
) -> SafetensorsWeightLoader:
    """Return a loader for the fused expert gate/up weight [E, H, 2 * I_pad].

    The mapping gives the E gate_proj keys first, then the E up_proj keys. Each
    checkpoint tensor is [I, H]. The loader takes rows [rank * I_r, (rank + 1) * I_r),
    transposes them, and zero-pads the intermediate dimension to ``padded_size``.
    Index 0 of the "2" axis is gate and index 1 is up.

    Example::

        >>> loader = expert_gate_up_weight_loader(7, 11008, 16, 768, torch.bfloat16)
        >>> # loader.load(slices, rank) -> [7, 4096, 1536]
    """
    shard = intermediate_size // tp_degree

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 2 * num_experts, (
            f"The gate/up loader got {len(slices)} tensors. "
            f"It needs {2 * num_experts} (gate keys, then up keys)."
        )
        start = (rank % tp_degree) * shard
        hidden = slices[0].get_shape()[1]
        out = torch.zeros(num_experts, hidden, 2, padded_size, dtype=dtype)
        for e in range(num_experts):
            out[e, :, 0, :shard] = slices[e][start : start + shard, :].T.to(dtype)
            out[e, :, 1, :shard] = slices[num_experts + e][
                start : start + shard, :
            ].T.to(dtype)
        return out.reshape(num_experts, hidden, 2 * padded_size)

    return SafetensorsWeightLoader(transform=transform)


def expert_down_weight_loader(
    num_experts: int,
    intermediate_size: int,
    tp_degree: int,
    padded_size: int,
    dtype: torch.dtype,
) -> SafetensorsWeightLoader:
    """Return a loader for the expert down weight [E, I_pad, H].

    The mapping gives the E down_proj keys. Each checkpoint tensor is [H, I].
    The loader takes columns [rank * I_r, (rank + 1) * I_r), transposes them,
    and zero-pads the rows to ``padded_size``.

    Example::

        >>> loader = expert_down_weight_loader(7, 11008, 16, 768, torch.bfloat16)
        >>> # loader.load(slices, rank) -> [7, 768, 4096]
    """
    shard = intermediate_size // tp_degree

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == num_experts, (
            f"The down loader got {len(slices)} tensors. It needs {num_experts}."
        )
        start = (rank % tp_degree) * shard
        hidden = slices[0].get_shape()[0]
        out = torch.zeros(num_experts, padded_size, hidden, dtype=dtype)
        for e in range(num_experts):
            out[e, :shard, :] = slices[e][:, start : start + shard].T.to(dtype)
        return out

    return SafetensorsWeightLoader(transform=transform)


class FlexOlmoSparseMoeBlock(nn.Module):
    """Mixture of experts with TP-sharded expert intermediate dimension.

    >>> PARALLELISM: TP (no EP) <<<
    - Every rank holds all 7 experts with I/TP intermediate columns.
    - Prefill: router on SP shard -> all-gather -> moe_cte -> reduce-scatter
    - Decode: router -> moe_tkg (all-expert) -> all-reduce

    <-- MODEL-SPECIFIC: softmax over all experts, top-k = all experts, no
    renormalization, SiLU(gate) * up, no bias.
    """

    def __init__(self, config: FlexOlmoConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup. Without EP the MoE group is the TP group. <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.moe_group = self.tp_group
        self.tp_degree = self.world_size

        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.num_local_experts = config.num_experts
        self.num_experts_per_token = config.num_experts_per_tok
        self.intermediate_size = config.intermediate_size
        if self.intermediate_size % self.tp_degree != 0:
            raise ValueError(
                f"The TP degree ({self.tp_degree}) must divide the expert "
                f"intermediate size ({self.intermediate_size}). Use a smaller TP degree."
            )
        # >>> PARALLELISM: Intermediate dim sharded across TP, zero-padded to 128 <<<
        self.intermediate_size_real_per_rank = self.intermediate_size // self.tp_degree
        self.intermediate_size_per_rank = padded_intermediate_size_per_rank(
            self.intermediate_size, self.tp_degree
        )
        self.block_size = 256

        # Router weight [E, H]. It stays in fp32 (the checkpoint dtype), and the
        # router computes in fp32.
        self.router_weight = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, dtype=torch.float32)
        )
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.hidden_size,
                2 * self.intermediate_size_per_rank,
                dtype=self.dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=self.dtype,
            )
        )

        set_weight_loader(
            self.gate_up_proj_weight,
            expert_gate_up_weight_loader(
                self.num_experts,
                self.intermediate_size,
                self.tp_degree,
                self.intermediate_size_per_rank,
                self.dtype,
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            expert_down_weight_loader(
                self.num_experts,
                self.intermediate_size,
                self.tp_degree,
                self.intermediate_size_per_rank,
                self.dtype,
            ),
        )

    def _gate_up_4d(self) -> torch.Tensor:
        return self.gate_up_proj_weight.reshape(
            self.num_local_experts,
            self.hidden_size,
            2,
            self.intermediate_size_per_rank,
        )

    def _route(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the expert affinities [T, E] in fp32."""
        # <-- MODEL-SPECIFIC: Linear -> top-k -> softmax over the top-k logits.
        # top_k equals the expert count, so this equals the HF order
        # (softmax over all experts, then top-k, no renormalization).
        if _can_use_nki_router(
            hidden_states, self.num_experts, self.num_experts_per_token
        ):
            # NF.router keeps its kernel gate off for all models in this
            # release (_can_use_kernel in vllm_neuron/functional/moe/router.py
            # returns False, for a Trn3 compile issue). Call the same
            # router_topk kernel here with the same constraints, so that the
            # router matmul does not run in torch.
            affinities, _ = _nki_router_impl(
                hidden_states=hidden_states.to(torch.float32),
                router_weights=self.router_weight.T.contiguous(),
                top_k=self.num_experts_per_token,
                router_bias=None,
                activation="softmax",
                computation_dtype=torch.float32,
                router_computation_order=RouterComputationOrder.PRENORM_LINEAR_TOPK_ACT_SCATTER,
                skip_store_router_logits=True,
                shard_on_tokens=None,
                x_hbm_layout=1,
                x_sb_layout=None,
                use_column_tiling=None,
                use_indirect_dma_scatter=None,
                use_PE_broadcast_w_bias=None,
            )
            return affinities
        # Torch fallback: can_run_kernel() is False, or the token count is not
        # in the kernel range (T <= 128, or T <= 2048 with T % 128 == 0).
        return NF.router(
            hidden_states=hidden_states,
            router_weights=self.router_weight.T,
            top_k=self.num_experts_per_token,
            activation="softmax",
            computation_dtype=torch.float32,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        is_prefill: bool,
    ) -> torch.Tensor:
        if is_prefill:
            return self.forward_prefill(hidden_states, positions)
        return self.forward_decode(hidden_states)

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor | None
    ) -> torch.Tensor:
        """Prefill: blockwise MoE with the CTE kernel.

        >>> PARALLELISM: All-gather from SP -> MoE -> reduce-scatter back to SP <<<
        """
        expert_affinities = self._route(hidden_states)

        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if self.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # Padding mask from positions (True = real token, False = padding).
        padding_mask = None
        if positions is not None:
            last_real_idx = torch.argmax(positions)
            token_indices = torch.arange(positions.shape[0], device=positions.device)
            padding_mask = token_indices <= last_real_idx

        (
            expert_affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=self.num_local_experts,
            num_experts_per_token=self.num_experts_per_token,
            block_size=self.block_size,
            moe_group=self.moe_group,
            tp_degree=self.tp_degree,
            padding_mask=padding_mask,
        )

        output = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=self._gate_up_4d(),
            down_proj_weight=self.down_proj_weight,
            gate_and_up_proj_bias=None,
            down_proj_bias=None,
            # <-- MODEL-SPECIFIC: SiLU(gate) * up
            activation_function=ActFnType.SiLU,
            block_size=self.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        # >>> PARALLELISM: Combine expert partial sums, return to SP layout <<<
        if self.world_size > 1:
            output = _reduce_scatter_fp32(self.moe_group, output)
        return output

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Decode: all-expert MoE with the TKG kernel.

        >>> PARALLELISM: Partial sums over the intermediate shard -> all-reduce <<<
        """
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]
        expert_affinities = self._route(hidden_states)

        if can_run_kernel(hidden_states):
            expert_index = (
                torch.arange(
                    self.num_experts, dtype=torch.int32, device=hidden_states.device
                )
                .unsqueeze(0)
                .expand(tokens, self.num_experts)
                .contiguous()
            )
            output = NF.moe_tkg(
                hidden_input=hidden_states,
                expert_gate_up_weights=self._gate_up_4d(),
                expert_down_weights=self.down_proj_weight,
                expert_affinities=expert_affinities,
                expert_index=expert_index,
                is_all_expert=True,
                rank_id=torch.zeros(
                    (1, 1), dtype=torch.int32, device=hidden_states.device
                ),
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                activation_fn=ActFnType.SiLU,
            )
        else:
            # Torch path: NF.moe_tkg has no torch fallback. It raises when
            # can_run_kernel() is False (CPU mode without the NKI simulator, or
            # VLLM_NEURON_DISABLE_NKI_KERNELS=1).
            output = self._torch_experts(hidden_states, expert_affinities)

        # >>> PARALLELISM: Sum the intermediate-shard partial outputs <<<
        if self.world_size > 1:
            output = _all_reduce_fp32(self.moe_group, output)
        return output

    def _torch_experts(
        self, hidden_states: torch.Tensor, expert_affinities: torch.Tensor
    ) -> torch.Tensor:
        gate_up = self._gate_up_4d()
        output = torch.zeros(
            hidden_states.shape, dtype=torch.float32, device=hidden_states.device
        )
        for e in range(self.num_local_experts):
            gate = hidden_states @ gate_up[e, :, 0, :]
            up = hidden_states @ gate_up[e, :, 1, :]
            inter = (nn.functional.silu(gate.float()) * up.float()).to(self.dtype)
            out_e = (inter @ self.down_proj_weight[e]).float()
            output = output + out_e * expert_affinities[:, e : e + 1].float()
        return output.to(self.dtype)


# =============================================================================
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: post-norm residual structure
# =============================================================================


class FlexOlmoDecoderLayer(nn.Module):
    """Single FlexOlmo decoder layer.

    Architecture: x + post_attn_norm(attn(x)), then h + post_ffn_norm(moe(h)).
    """

    def __init__(self, config: FlexOlmoConfig, layer_idx: int):
        super().__init__()
        self.post_attention_layernorm = FlexOlmoRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_feedforward_layernorm = FlexOlmoRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = FlexOlmoAttention(config, layer_idx=layer_idx)
        self.mlp = FlexOlmoSparseMoeBlock(config)
        self.layer_idx = layer_idx

    def _is_decode(self, attn_metadata) -> bool:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        return max_query_len <= decode_token_threshold

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(
            hidden_states, positions=positions, is_prefill=not is_decode
        )
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (layer stack, norm)
# =============================================================================


class FlexOlmoModel(nn.Module):
    """FlexOlmo transformer backbone.

    >>> PARALLELISM: SP during prefill — embed -> chunk -> layers -> all-gather. <<<
    """

    def __init__(self, config: FlexOlmoConfig):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                FlexOlmoDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = FlexOlmoRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = FlexOlmoRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: The embedding reduce-scatters the tokens in prefill <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        if (
            is_prefill
            and self.world_size > 1
            and inputs_embeds is not None
            and is_token_ids is not None
        ):
            inputs_embeds = shard_select(inputs_embeds, 0, self.tp_group)
            is_token_ids = shard_select(is_token_ids, 0, self.tp_group)
        hidden_states = NF.merge_prompt_embeds(
            hidden_states, inputs_embeds, is_token_ids
        )

        # fp32 cos/sin. The attention applies RoPE in fp32, as HF does.
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=torch.float32
        )

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP — all-gather to the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: LM Head + Weight Loading
# =============================================================================


class FlexOlmoForCausalLM(nn.Module):
    """FlexOlmo model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: Untied lm_head weight.
    """

    def __init__(self, config: FlexOlmoConfig):
        super().__init__()
        self.config = config
        self.model = FlexOlmoModel(config)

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
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "FlexOlmo does not support speculative decoding. "
                "Remove the speculative decoding configuration."
            )
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) for SP."
            )

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )

        # One-token decode is row-aligned. Skip the gather.
        if (
            not is_prefill
            and max_query_len == 1
            and hidden_states.shape[0] == sampling_positions.shape[0]
        ):
            hidden_states_for_logits = hidden_states
        else:
            hidden_states_for_logits = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )

        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        gathered_logits = None
        if self._gather_logits:
            if self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None):
        config = FlexOlmoConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight Loading ────────────────────────────────────────────────────

    def get_weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from model parameter names to HF checkpoint keys."""
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            "lm_head.weight": "lm_head.weight",
            "model.norm.weight": "model.norm.weight",
        }
        num_experts = self.config.num_experts
        for layer_id in range(len(self.model.layers)):
            prefix = f"model.layers.{layer_id}"
            attn = f"{prefix}.self_attn"
            mappings[f"{attn}.qkv_proj_weight"] = [
                f"{attn}.q_proj.weight",
                f"{attn}.k_proj.weight",
                f"{attn}.v_proj.weight",
            ]
            mappings[f"{attn}.o_proj_weight"] = f"{attn}.o_proj.weight"
            mappings[f"{attn}.q_norm_weight"] = f"{attn}.q_norm.weight"
            mappings[f"{attn}.k_norm_weight"] = f"{attn}.k_norm.weight"

            mappings[f"{prefix}.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )
            mappings[f"{prefix}.post_feedforward_layernorm.weight"] = (
                f"{prefix}.post_feedforward_layernorm.weight"
            )

            mlp = f"{prefix}.mlp"
            mappings[f"{mlp}.router_weight"] = f"{mlp}.gate.weight"
            mappings[f"{mlp}.gate_up_proj_weight"] = [
                f"{mlp}.experts.{e}.gate_proj.weight" for e in range(num_experts)
            ] + [f"{mlp}.experts.{e}.up_proj.weight" for e in range(num_experts)]
            mappings[f"{mlp}.down_proj_weight"] = [
                f"{mlp}.experts.{e}.down_proj.weight" for e in range(num_experts)
            ]
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from the FlexOlmo HF checkpoint.

        The loader casts each tensor to the parameter dtype. The router weight
        stays in fp32. All other weights use the model dtype.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.get_weight_mappings(), device
        ).state_dict

        self.load_state_dict(rank_sharded, strict=False, assign=True)
