# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiniCPM BF16 Implementation
===========================

Implementation of MiniCPM (openbmb/MiniCPM-2B-sft-bf16) for the Neuron
native backend, in the structure of ``vllm_neuron/model/qwen3/model.py``.

Reference model: openbmb/MiniCPM-2B-sft-bf16 (dense, 36Q/36KV MHA,
head_dim=64, 40 layers, tied embeddings, vocab 122753).

Parallelism: TP. The TP size must divide the 36 heads and the 5760 MLP
columns, and give an even number of heads per rank (the decode megakernel
needs an even count). Prefill uses an all-reduce, not sequence parallelism.

Differences from Qwen3:
  - No QK-norm.
  - Embedding output times ``scale_emb``.
  - Each residual branch times ``scale_depth / sqrt(num_hidden_layers)``.
  - Final hidden states divided by ``hidden_size / dim_model_base`` before
    the LM head.
  - RMSNorm casts to the input dtype before the weight multiply (HF MiniCPM).
  - The NKI o_proj kernel takes at most ``O_PROJ_MAX_HEADS`` heads. Prefill
    splits a larger head count (18 at TP 2) into equal groups and adds the
    group outputs.
  - Tied LM head. The vocabulary does not divide by TP, so the LM head is
    padded and the pad columns are masked.

Every block computes in the checkpoint dtype (bfloat16), on the NKI kernels
and on their torch fallbacks.
"""

import logging
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.attention.o_proj import (
    MAX_VALIDATED_N_SIZE as O_PROJ_MAX_HEADS,
)
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    build_per_head_block_table,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .bin_checkpoint import open_checkpoint
from .config import MiniCPMConfig

logger = logging.getLogger(__name__)


def _layer_name(layer_idx: int) -> str:
    return f"layers.{layer_idx}.self_attn"


def _o_proj_head_groups(num_heads: int) -> int:
    """Return the smallest group count that splits the heads for the o_proj kernel.

    Each group has the same head count. That count is a maximum of
    O_PROJ_MAX_HEADS.

    Example:
        >>> _o_proj_head_groups(18)
        2
        >>> _o_proj_head_groups(6)
        1
    """
    groups = max(1, math.ceil(num_heads / O_PROJ_MAX_HEADS))
    while num_heads % groups != 0:
        groups += 1
    return groups


def _is_decode_step(attn_metadata, layer_idx: int = 0) -> bool:
    meta = attn_metadata[_layer_name(layer_idx)]
    return meta["max_query_len"] <= meta["decode_token_threshold"]


# =============================================================================
# Section 1: RMS Normalization
# HF MiniCPM normalizes in fp32, casts to the input dtype, and then multiplies
# by the weight in the input dtype.
# =============================================================================


class MiniCPMRMSNorm(nn.Module):
    """RMS normalization with the HF MiniCPM cast order."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return hidden_states.to(input_dtype) * self.weight


# =============================================================================
# Section 2: Rotary Position Embedding
# Standard RoPE (rotate_half), rope_theta = 10000.
# =============================================================================


class MiniCPMRotaryEmbedding(nn.Module):
    """Standard RoPE for MiniCPM (no scaling).

    The angles are computed in fp32. The tables are returned in ``dtype``.
    """

    def __init__(self, config: MiniCPMConfig):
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


# =============================================================================
# Section 3: Attention
# TP head sharding and collectives; MHA, no bias, no QK-norm, no sinks.
# =============================================================================


class MiniCPMAttention(nn.Module):
    """Multi-head attention with TP head sharding.

    - Q/K/V heads sharded across TP ranks (MHA: one KV head per Q head).
    - Prefill: fused QKV + RoPE kernel -> flash attention -> O proj -> all-reduce.
    - Decode: fused attention megakernel -> all-reduce.
    """

    def __init__(self, config: MiniCPMConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        # HF MiniCPM divides by sqrt(head_dim).
        self.scaling = config.head_dim**-0.5

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides "
                f"the head count, for example 2 for MiniCPM-2B."
            )
        if (self.num_attention_heads // self.world_size) % 2 != 0:
            raise ValueError(
                f"The decode megakernel needs an even number of query heads per "
                f"rank. TP size {self.world_size} gives "
                f"{self.num_attention_heads // self.world_size}. Use a TP size "
                f"that gives an even count, for example 2 for MiniCPM-2B."
            )

        # Head sharding
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
            self.num_kv_replicas = 1

        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # QKV weight shapes
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = self.num_attention_heads * self.head_dim // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # The NKI o_proj kernel accepts a maximum of O_PROJ_MAX_HEADS heads.
        # TP 2 gives 18 heads on each rank. Thus the prefill splits the heads
        # into equal groups and adds the group outputs.
        self.o_proj_head_groups = _o_proj_head_groups(self.num_attention_heads_per_rank)

        # KV caches bound externally. The KV cache stays in bfloat16.
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """TP sharding of the QKV and O-proj weights.

        Separate Q, K, V (no bias). HF stores [out, in].
        """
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
                shard_size=self.num_attention_heads * self.head_dim // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _check_kv_cache_dtype(self) -> None:
        if self.k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            raise ValueError(
                f"MiniCPM on Neuron does not support the KV cache dtype "
                f"{self.k_cache.dtype}. Set --kv-cache-dtype auto."
            )

    # ── Forward dispatch ──────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """Dispatch to prefill or decode."""
        if _is_decode_step(attn_metadata, self.layer_idx):
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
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
        self._check_kv_cache_dtype()

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # Step 1: Fused QKV projection + RoPE (NKI qkv kernel). No QK-norm.
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos.to(self.dtype).unsqueeze(0),  # [1, T, Dh]
            sin_cache=sin.to(self.dtype).unsqueeze(0),  # [1, T, Dh]
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Reshape to per-head layout: [T, Nh, Dh] -> [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Step 2: Update KV cache
        meta = attn_metadata[_layer_name(self.layer_idx)]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        cached_seq_len = meta.get("cached_seq_len")
        kv_segment_size = meta.get("kv_segment_size")
        self._write_paged_kv_cache(k, v, slot_mapping, block_size)

        # Step 3: Attention (NKI flash or segmented attention). No sinks.
        if kv_segment_size:
            # Segmented prefill: the chunk attends to the earlier chunks
            # through the paged KV cache.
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

        # Step 4: Output projection (NKI o_proj kernel, one call per head group)
        attn_output = self._o_proj_grouped(attn_output.unsqueeze(0)).squeeze(0)

        # TP all-reduce (no SP on this model)
        if self.world_size > 1:
            attn_output = self.tp_group.all_reduce(attn_output)

        return attn_output.to(self.dtype).contiguous()

    def _write_paged_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write the prefill K/V [kv_heads, T, Dh] to the paged 4D KV cache.

        ``paged_slot_indices`` sends a padding slot (-1) to the null block, so
        a padding token never lands in the block of a live sequence.

        Example:
            >>> attn._write_paged_kv_cache(k, v, slot_mapping, block_size=32)
        """
        nkh = self.num_key_value_heads_per_rank
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=slot_mapping.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (block_indices.repeat(nkh), head_indices, position_indices.repeat(nkh))
        self.k_cache.index_put_(
            index, k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            index, v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        )

    def _o_proj_grouped(self, attn_output: torch.Tensor) -> torch.Tensor:
        """Apply o_proj to the BNdS output [B, N, D, T]. Return [B, T, H].

        With more heads than the NKI o_proj kernel accepts, each group of
        heads goes to its own kernel call. The partial outputs are added in
        fp32, the accumulation dtype of one o_proj matmul, and the sum is
        rounded to the model dtype once. The torch fallback (no NKI kernel)
        takes all the heads in one call.

        Example:
            >>> out = attn._o_proj_grouped(attn_output)  # [1, 18, 64, T]
        """
        groups = self.o_proj_head_groups
        if groups == 1 or not can_run_kernel(attn_output):
            return NF.o_proj(attn_output, self.o_proj_weight, None)

        heads = self.num_attention_heads_per_rank // groups
        rows = heads * self.head_dim
        output = None
        for g in range(groups):
            part = NF.o_proj(
                attn_output[:, g * heads : (g + 1) * heads].contiguous(),
                self.o_proj_weight[g * rows : (g + 1) * rows],
                None,
            ).float()
            output = part if output is None else output + part
        return output.to(self.dtype)

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Fused attention megakernel with TP. No QK-norm, no sinks."""
        self._check_kv_cache_dtype()
        meta = attn_metadata[_layer_name(self.layer_idx)]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({B}); got S_decode={S_decode}"
        )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank

        X = hidden_states.view(B, S_decode, hidden)
        use_kernel = can_run_kernel(X)

        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d]
            .view(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_kernel = (
            sin[:, :half_d]
            .view(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )

        assert positions is not None
        pos_ids = positions.view(1, B * S_decode)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids.to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
        )

        # MHA gives nkh = 18 at TP 2. The NKI megakernel reads the 4D cache
        # through a per-head 3D block table. The torch fallback reads the 4D
        # cache through the shared 2D table.
        if nkh > 1:
            if use_kernel:
                active_blocks_table = build_per_head_block_table(block_table, nkh).to(
                    torch.int32
                )
            else:
                active_blocks_table = block_table.to(torch.int32)
            k_cache = self.k_cache
            v_cache = self.v_cache
        else:
            k_cache = (
                self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            )
            v_cache = (
                self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            )
            active_blocks_table = block_table.to(torch.int32)

        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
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

        if nkh > 1:
            # The torch fallback returns K_new as [d_head, B * kv_heads, S].
            # scatter_new_kv needs the 4D kernel layout [d_head, B, kv_heads, S].
            if K_new.dim() == 3:
                K_new = K_new.reshape(self.head_dim, B, nkh, S_decode)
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
        else:
            self._write_single_head_kv(
                K_new, V_new, slot_mapping, block_size, B, S_decode, hidden_states
            )

        output = output.reshape(tokens, self.hidden_size)

        # TP all-reduce
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)

        return output.to(self.dtype)

    def _write_single_head_kv(
        self, K_new, V_new, slot_mapping, block_size, B, S_decode, hidden_states
    ) -> None:
        """Write the new K/V of a one-KV-head-per-rank layout to the cache."""
        nkh = 1
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        num_tokens = slot_mapping.shape[0]

        k_new = (
            K_new.permute(1, 2, 0)
            .reshape(B, nkh, S_decode, self.head_dim)
            .transpose(0, 1)
            .reshape(nkh, B * S_decode, self.head_dim)
        )
        k_new_flat = k_new.reshape(-1, self.head_dim)
        v_new_flat = V_new.transpose(0, 1).reshape(-1, self.head_dim)

        head_indices_for_put = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(num_tokens)
        block_indices_for_put = block_indices.repeat(nkh)
        position_indices_for_put = position_indices.repeat(nkh)

        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_new_flat.to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_new_flat.to(self.v_cache.dtype),
        )


# =============================================================================
# Section 4: Dense MLP
# TP intermediate sharding, all-reduce; SiLU gate/up/down, no bias.
# =============================================================================


class MiniCPMMLP(nn.Module):
    """Dense MLP with TP intermediate sharding.

    - gate_proj, up_proj: hidden -> intermediate/TP per rank
    - down_proj: intermediate/TP -> hidden per rank
    - Prefill and decode: compute -> all-reduce
    """

    def __init__(self, config: MiniCPMConfig):
        super().__init__()

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )

        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """TP sharding of the MLP weights."""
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

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # down(silu(gate(x)) * up(x)) through the NKI MLP or its torch fallback.
        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        # TP all-reduce
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)

        return output.to(hidden_states.dtype)


# =============================================================================
# Section 5: Decoder Layer
# Pre-norm, scaled residual branches.
# =============================================================================


class MiniCPMDecoderLayer(nn.Module):
    """Single MiniCPM transformer decoder layer.

    hidden -> RMSNorm -> Attention -> residual + out * s ->
    RMSNorm -> MLP -> residual + out * s, with s = scale_depth / sqrt(L).
    """

    def __init__(self, config: MiniCPMConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = MiniCPMRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = MiniCPMRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = MiniCPMAttention(config, layer_idx=layer_idx)
        self.mlp = MiniCPMMLP(config)
        self.layer_idx = layer_idx
        self.residual_scale = config.residual_scale

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states * self.residual_scale

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states * self.residual_scale

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# =============================================================================


class MiniCPMModel(nn.Module):
    """MiniCPM transformer backbone.

    Vocab-sharded embedding with an all-reduce. Every rank holds the full
    token sequence through the layer stack.
    """

    def __init__(self, config: MiniCPMConfig):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # Vocab-sharded embedding. The last rank's shard is padded with zeros.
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
                pad_shard=True,
            ),
        )

        self.layers = nn.ModuleList(
            [
                MiniCPMDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = MiniCPMRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = MiniCPMRotaryEmbedding(config)
        self.scale_emb = config.scale_emb

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # All-reduce of the partial embeddings
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        # HF MiniCPM scales the token embeddings only.
        hidden_states = hidden_states * self.scale_emb

        hidden_states = NF.merge_prompt_embeds(
            hidden_states, inputs_embeds, is_token_ids
        )

        # The kernels take the RoPE tables in the model dtype.
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=self.config.torch_dtype
        )

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )

        return self.norm(hidden_states)


# =============================================================================
# Section 7: LM Head + Weight Loading
# =============================================================================


class MiniCPMForCausalLM(nn.Module):
    """MiniCPM model with a tied, vocab-padded column-parallel LM head.

    The vocabulary (122753) does not divide by TP, so the head is padded to
    ``ceil(V / TP) * TP`` columns. The pad rows of the weight are zero, and
    the pad logits are masked to the dtype minimum before the on-device
    sampler. The returned logits are sliced to ``vocab_size``. The LM head
    reads the embedding table (tied embeddings), and the final hidden states
    are divided by ``hidden_size / dim_model_base`` before it.
    """

    def __init__(self, config: MiniCPMConfig):
        super().__init__()
        self.config = config
        self.model = MiniCPMModel(config)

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

        self.vocab_size = config.vocab_size
        self.vocab_size_per_rank = math.ceil(config.vocab_size / self.world_size)
        self.padded_vocab_size = self.vocab_size_per_rank * self.world_size
        self.logit_divisor = config.logit_divisor

        # Column-parallel LM head over the padded vocab
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            self.padded_vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        # The last rank slice of the checkpoint is short. pad_shard fills the
        # missing rows with zeros.
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    def _mask_vocab_padding(
        self, logits: torch.Tensor, rank: torch.Tensor | None
    ) -> torch.Tensor:
        """Set the pad columns of the local logits shard to the dtype minimum.

        The rank comes from the ``rank`` tensor when the runner supplies it, so
        that all ranks trace the same graph.
        """
        if self.padded_vocab_size == self.vocab_size:
            return logits
        if rank is None:
            start = self.rank * self.vocab_size_per_rank
        else:
            start = rank.to(torch.int64).reshape(()) * self.vocab_size_per_rank
        cols = (
            torch.arange(
                self.vocab_size_per_rank, dtype=torch.int64, device=logits.device
            )
            + start
        )
        pad = (cols >= self.vocab_size).unsqueeze(0)
        return logits.masked_fill(pad, torch.finfo(logits.dtype).min)

    def _pad_logit_mask(self, logit_mask: torch.Tensor | None) -> torch.Tensor | None:
        """Extend a full-vocab structured-output mask to the padded vocab."""
        if (
            logit_mask is None
            or self.padded_vocab_size == self.vocab_size
            or logit_mask.shape[-1] != self.vocab_size
        ):
            return logit_mask
        return F.pad(
            logit_mask, (0, self.padded_vocab_size - self.vocab_size), value=False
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
        positions = positions.to(torch.int32)

        meta = attn_metadata["layers.0.self_attn"]
        max_query_len = meta["max_query_len"]
        is_prefill = max_query_len > meta["decode_token_threshold"]

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )

        # One-token decode is row-aligned by construction (as in Qwen3). Skip
        # the gather in that case.
        if (
            not is_prefill
            and max_query_len == 1
            and spec_decode_metadata is None
            and hidden_states.shape[0] == sampling_positions.shape[0]
        ):
            hidden_states_for_logits = hidden_states
        else:
            hidden_states_for_logits = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )

        # MiniCPM divides by hidden_size / dim_model_base.
        hidden_states_for_logits = hidden_states_for_logits / self.logit_divisor
        logits = self.lm_head(hidden_states_for_logits)

        # ── No on-device sampling: return full-vocab logits ───────────────
        if self.on_device_sampling_config is None:
            if self.padded_vocab_size != self.vocab_size:
                logits = logits[:, : self.vocab_size].contiguous()
            return logits

        logits = self._mask_vocab_padding(logits, rank)
        sampled_tokens = self.sampler(
            logits,
            sampling_params,
            logit_mask=self._pad_logit_mask(logit_mask),
            tp_rank=rank,
        )

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
            if self.padded_vocab_size != self.vocab_size:
                gathered_logits = gathered_logits[:, : self.vocab_size].contiguous()

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = MiniCPMConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            layers.append(
                LayerSpec(
                    name=_layer_name(i),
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
            layer_name = _layer_name(i)
            if layer_name not in kv_caches:
                raise KeyError(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight Loading ────────────────────────────────────────────────────

    def get_weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from parameter names to HF checkpoint keys."""
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            # Tied LM head: it reads the embedding table.
            "lm_head.weight": "model.embed_tokens.weight",
            "model.norm.weight": "model.norm.weight",
        }
        for layer_id in range(len(self.model.layers)):
            prefix = f"model.layers.{layer_id}"
            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )
            mappings[f"{prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )
            mappings[f"{prefix}.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )
            mappings[f"{prefix}.mlp.gate_proj_weight"] = (
                f"{prefix}.mlp.gate_proj.weight"
            )
            mappings[f"{prefix}.mlp.up_proj_weight"] = f"{prefix}.mlp.up_proj.weight"
            mappings[f"{prefix}.mlp.down_proj_weight"] = (
                f"{prefix}.mlp.down_proj.weight"
            )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from the MiniCPM HF checkpoint (.bin or .safetensors).

        The weight loaders handle the TP sharding and the vocab padding.
        """
        checkpoint = open_checkpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.get_weight_mappings(), device
        )
        if result.unexpected_keys:
            raise ValueError(
                f"The MiniCPM checkpoint has tensors that no parameter uses: "
                f"{sorted(result.unexpected_keys)[:8]}. Make sure that the "
                f"checkpoint is a MiniCPM dense checkpoint."
            )

        rank_sharded = result.state_dict
        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
