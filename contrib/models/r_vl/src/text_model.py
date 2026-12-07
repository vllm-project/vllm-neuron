# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
R-4B text decoder (Qwen3-4B) for the native vLLM Neuron route
=============================================================

Adapted from the BF16 Qwen3-VL text decoder of vLLM Neuron 0.32.0.1.3.0
(``vllm_neuron/model/qwen3_vl/model_bf16.py`` and the backbone ``forward`` of
``vllm_neuron/model/qwen3_vl/model_common.py``). The decoder layers are the
same Qwen3 layers: GQA with a per-head QK RMSNorm before RoPE, a SwiGLU MLP and
pre-norm residuals. The changes for R-4B:

- RoPE is the default 1D RoPE of Qwen3 (``RTextRotaryEmbedding``), computed
  from the token positions. Qwen3-VL computes an interleaved M-RoPE from 3D
  positions; it gives the same values when the three position rows are equal.
- The image embeddings have no deepstack levels, so the merge of the image
  tokens writes the main embedding only.

Kernel paths:

- Prefill attention: ``NF.qkv_proj`` (fused QK RMSNorm and RoPE),
  ``NF.flash_attention`` (one-step prefill) or ``NF.segmented_attention``
  (segmented prefill), ``NF.o_proj``.
- Decode attention: ``NF.attention_decode`` (the fused decode kernel).
- MLP: ``NF.mlp``.

Each NF op has a torch fallback that its eligibility check selects, so the
same code runs in CPU mode.

Parallelism: TP shards the heads and the MLP intermediate dimension. Prefill
runs sequence-parallel (SP): each rank holds ``T / TP`` tokens between the
layers, all-gathers them before attention and the MLP, and reduce-scatters the
outputs. Decode all-reduces. When TP is larger than the KV head count, each
rank holds one KV head and the KV heads are replicated.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from nkilib.core.utils.common_types import NormType
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import RTextConfig


def _is_prefill(attn_metadata, layer_idx: int = 0) -> bool:
    meta = attn_metadata[f"layers.{layer_idx}.self_attn"]
    return meta["max_query_len"] > meta["decode_token_threshold"]


class RTextRMSNorm(nn.Module):
    """RMSNorm in FP32, with the output in the input dtype."""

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


class RTextRotaryEmbedding(nn.Module):
    """Default 1D RoPE of Qwen3 (full head dimension, no scaling).

    ``forward`` returns ``(cos, sin)`` of shape ``[T, head_dim / 2]``. The
    kernels repeat the half to the full head dimension (``rotate_half``
    layout), as the transformers Qwen3 RoPE does with ``cat(freqs, freqs)``.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: RTextConfig):
        super().__init__()
        dim = config.head_dim
        base = config.rope_theta
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        position_ids: torch.Tensor,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the RoPE tables of 1D positions.

        Args:
            position_ids: ``[T]`` token positions.
            device: Unused, kept for the call convention of the backbone.
            dtype: The output dtype.

        Returns:
            ``(cos, sin)``, each ``[T, head_dim / 2]``.
        """
        freqs = position_ids.float()[:, None] * self.inv_freq.float()[None, :]
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


class RTextAttention(nn.Module):
    """GQA attention with a per-head QK RMSNorm before RoPE. No bias."""

    def __init__(self, config: RTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.rms_norm_eps = config.rms_norm_eps
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group and head sharding <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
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

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(
                self.num_attention_heads * self.head_dim // self.world_size,
                self.hidden_size,
                dtype=self.dtype,
            )
        )
        self.q_layernorm = RTextRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        self.k_layernorm = RTextRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

        self.k_cache = None
        self.v_cache = None

        # >>> PARALLELISM: the loaders shard the checkpoint tensors over TP <<<
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=q_size,
                kv_size=kv_size,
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        if not _is_prefill(attn_metadata, self.layer_idx):
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: all-gather the SP shards before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Prefill: QKV projection with QK norm and RoPE, cache write, attention."""
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]

        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            cos_cache=torch.cat((cos, cos), dim=-1).unsqueeze(0),
            sin_cache=torch.cat((sin, sin), dim=-1).unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            d_head=self.head_dim,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.rms_norm_eps,
            qk_norm_pre_rope_q_gamma=self.q_layernorm.weight.unsqueeze(0),
            qk_norm_pre_rope_k_gamma=self.k_layernorm.weight.unsqueeze(0),
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim)
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)

        # Write K and V into the paged cache. paged_slot_indices sends the
        # padding slots (-1) to the null block.
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        heads = torch.arange(
            self.num_key_value_heads_per_rank,
            dtype=torch.long,
            device=hidden_states.device,
        ).repeat_interleave(slot_mapping.shape[0])
        blocks = block_indices.repeat(self.num_key_value_heads_per_rank)
        offsets = position_indices.repeat(self.num_key_value_heads_per_rank)
        self.k_cache.index_put_((blocks, heads, offsets), k.reshape(-1, self.head_dim))
        self.v_cache.index_put_((blocks, heads, offsets), v.reshape(-1, self.head_dim))

        # With segmented prefill, the queries of this segment attend to every
        # earlier token through the paged cache. Without it, the whole prompt
        # is in this step, and flash attention over its tokens is complete.
        kv_segment_size = meta.get("kv_segment_size")
        if kv_segment_size:
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=meta["block_table_tensor"],
                prior_tokens=meta.get("cached_seq_len"),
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

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight).squeeze(0)

        # >>> PARALLELISM: reduce-scatter back to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Decode: the fused kernel (QKV, QK norm, RoPE, attention, O proj)."""
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        block_table = meta["block_table_tensor"]
        batch = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        steps = tokens // batch
        assert tokens == batch * steps

        half = self.head_dim // 2
        cos, sin = position_embeddings
        cos = cos[:, :half].view(batch, steps, half).permute(2, 0, 1).contiguous()
        sin = sin[:, :half].view(batch, steps, half).permute(2, 0, 1).contiguous()

        output = NF.attention_decode(
            X=hidden_states.to(self.dtype).view(batch, steps, hidden),
            W_qkv=self.qkv_proj_weight,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_W_Q=self.q_layernorm.weight.view(self.head_dim, 1),
            rmsnorm_QK_pre_rope_W_K=self.k_layernorm.weight.view(self.head_dim, 1),
            cos=cos.to(self.dtype),
            sin=sin.to(self.dtype),
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=positions.view(batch, steps).to(torch.float32),
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            update_cache=True,
            kv_cache_update_idx=meta["slot_mapping"]
            .view(batch, steps)
            .to(torch.uint32),
            W_out=self.o_proj_weight,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: all-reduce the row-parallel output <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


class RTextMLP(nn.Module):
    """SwiGLU MLP, ``down(silu(gate(x)) * up(x))``. No bias."""

    def __init__(self, config: RTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        # >>> PARALLELISM: the intermediate dimension is sharded over TP <<<
        per_rank = config.intermediate_size // self.world_size
        hidden, dtype = config.hidden_size, config.torch_dtype
        self.gate_proj_weight = nn.Parameter(torch.empty(hidden, per_rank, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(hidden, per_rank, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(per_rank, hidden, dtype=dtype))

        gate_up = sharding_weight_loader(
            shard_dim=1,
            shard_size=per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up)
        set_weight_loader(self.up_proj_weight, gate_up)
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # >>> PARALLELISM: all-gather the SP shards in prefill <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )
        # >>> PARALLELISM: reduce-scatter (prefill) or all-reduce (decode) <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output


class RTextDecoderLayer(nn.Module):
    """Pre-norm decoder layer: RMSNorm, attention, residual, RMSNorm, MLP."""

    def __init__(self, config: RTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = RTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = RTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = RTextAttention(config, layer_idx)
        self.mlp = RTextMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata, self.layer_idx)
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states),
            positions,
            position_embeddings,
            attn_metadata,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(
            self.post_attention_layernorm(hidden_states), is_prefill
        )
        return residual + hidden_states


class RTextModel(nn.Module):
    """Text backbone: vocab-sharded embedding, decoder layers, final norm."""

    def __init__(self, config: RTextConfig):
        super().__init__()
        self.config = config
        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: vocab-sharded embedding <<<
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
                num_shards=self.embed_tokens.tp_size,
                is_storage_transposed=False,
            ),
        )
        self.layers = nn.ModuleList(
            [RTextDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = RTextRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the decoder over one step.

        Args:
            input_ids: ``[T]`` token ids.
            positions: ``[T]`` token positions (KV positions and RoPE).
            attn_metadata: The per-layer attention metadata.
            rank: The TP rank as a device tensor (SP slicing).
            encoder_embedding_buffer: The on-device encoder cache buffer,
                ``[num_blocks, block_size, hidden_size]`` (prefill only).
            encoder_slot_mapping: ``[T]`` int32 cache row of each image
                position, or a value at or above ``num_blocks * block_size``
                for a text position (prefill only).

        Returns:
            The hidden states, ``[T, hidden_size]``.
        """
        is_prefill = _is_prefill(attn_metadata)

        # >>> PARALLELISM: the embedding scatters to the SP layout in prefill <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            hidden_states, deepstack = merge_multimodal_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
            )
            # The cache width is the text hidden size: no deepstack levels.
            assert deepstack is None

        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: all-gather the SP shards into the full sequence <<<
        if is_prefill:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states
