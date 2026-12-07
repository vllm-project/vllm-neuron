# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Solar-Open Attention
====================

GQA attention with TP head sharding.

>>> PARALLELISM: TP <<<
- Q heads shard across TP ranks. KV heads replicate when TP > KV heads.
- Prefill: all-gather (SP) -> QKV -> flash attention -> O -> reduce-scatter.
- Decode: fused attention megakernel, then a TP all-reduce.

<-- MODEL-SPECIFIC:
- 64 Q heads, 8 KV heads, head_dim 128, no bias, no sinks, no sliding window.
- YaRN RoPE. The cos and sin include the YaRN attention factor.
"""

import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import SolarOpenConfig
from .rope import apply_rotary_pos_emb


class SolarOpenAttention(nn.Module):
    """Multi-head GQA attention with TP head sharding."""

    def __init__(self, config: SolarOpenConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        self._setup_head_sharding()

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]
        self.o_proj_in_features = q_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        # KV caches bind externally through bind_kv_cache().
        self.k_cache = None
        self.v_cache = None
        self._setup_weight_loaders()

    def _setup_head_sharding(self) -> None:
        """>>> PARALLELISM: Calculate the per-rank Q and KV head counts. <<<"""
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) does not divide "
                f"by the TP size ({self.world_size}). Select a different TP size."
            )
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

    def _setup_weight_loaders(self) -> None:
        """Fuse separate Q, K, V checkpoint weights. Shard O on its input dim."""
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
                shard_size=self.o_proj_in_features,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Select the prefill or the decode path from the metadata."""
        meta = attn_metadata[self.layer_name]
        if meta["max_query_len"] <= meta["decode_token_threshold"]:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    def _project_qkv(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return q [Nh, T, Dh], k [Nkv, T, Dh], v [Nkv, T, Dh] for this rank."""
        tokens = hidden_states.shape[0]
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim)
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        return q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)

    def _write_kv_cache(
        self, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor, block_size
    ) -> None:
        """Write the prefill K and V into the paged KV cache of this rank.

        ``paged_slot_indices`` sends a padding slot (-1) or an out-of-range slot
        to the null block, so a padded prefill never writes into a live block.
        """
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        heads = self.num_key_value_heads_per_rank
        head_idx = torch.arange(
            heads, dtype=torch.long, device=k.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (block_indices.repeat(heads), head_idx, position_indices.repeat(heads))
        k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        self.k_cache.index_put_(index, k_flat)
        self.v_cache.index_put_(index, v_flat)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Prefill: QKV, RoPE, KV cache write, flash attention, O projection."""
        hidden_states = hidden_states.to(self.dtype)
        q, k, v = self._project_qkv(hidden_states)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        meta = attn_metadata[self.layer_name]
        block_size = meta["block_size"]
        self._write_kv_cache(k, v, meta["slot_mapping"], block_size)

        if meta.get("kv_segment_size"):
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=meta["block_table_tensor"],
                prior_tokens=meta.get("cached_seq_len"),
                block_size=block_size,
                kv_segment_size=meta["kv_segment_size"],
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
            )  # [Nh, Dh, T]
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
            )  # [Nh, Dh, T]

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)  # [T, H]
        # >>> PARALLELISM: Reduce-scatter to return to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def _kernel_rope(self, rope: torch.Tensor, batch: int, seq: int) -> torch.Tensor:
        """Convert [T, Dh] cos or sin to the megakernel layout [Dh/2, B, S]."""
        half_d = self.head_dim // 2
        rope = rope[:, :half_d].view(batch, seq, half_d)
        return rope.permute(2, 0, 1).contiguous().to(self.dtype)

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Decode: fused megakernel with an in-kernel KV cache update.

        The megakernel computes q * cos + rotate_half(q) * sin. HF multiplies
        both cos and sin by the YaRN attention factor, so the scaled half-dim
        values give the same result.
        """
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]

        batch = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        seq = tokens // batch
        if tokens != batch * seq:
            raise ValueError(
                f"Decode token count ({tokens}) does not divide by the batch "
                f"size ({batch}). Check the decode bucket configuration."
            )
        s_ctx = meta["max_blocks_per_seq"] * block_size
        cos, sin = position_embeddings

        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, tokens).to(torch.float32),
            bs=batch,
            q_head=self.num_attention_heads_per_rank,
            s_active=seq,
            s_prior=s_ctx,
            start_pos=None,
            block_len=block_size,
        )
        output = NF.attention_decode(
            X=hidden_states.to(self.dtype).view(batch, seq, hidden),
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=self._kernel_rope(cos, batch, seq),
            sin=self._kernel_rope(sin, batch, seq),
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(batch, seq).to(torch.uint32),
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )
        # >>> PARALLELISM: TP all-reduce after the megakernel <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output
