# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mage-VL text decoder (BF16): a dense Qwen3 decoder with 1D RoPE.

GQA attention with a per-head RMSNorm on Q and K before the RoPE, a SwiGLU
MLP, no bias, RMSNorm before each block. Prefill runs sequence parallel (SP):
each TP rank holds ``T / tp`` tokens between the blocks. In prefill the
encoder tokens of the on-device encoder cache replace the embeddings of the
``<|image_pad|>`` tokens. The positions are the 1D token positions, also for
the image tokens, as in the checkpoint's model code.

Adapted from ``vllm_neuron/model/qwen3_vl/model_bf16.py`` and the text
backbone of ``vllm_neuron/model/qwen3_vl/model_common.py`` of vLLM Neuron
0.32.0.1.3.0. The differences:

* The RoPE is the 1D RoPE, not M-RoPE.
* There are no deepstack levels: the encoder cache holds the main image
  tokens only.
* The MLP pads the intermediate dim of each rank to a multiple of 128 with
  zeros (``MageVLTextMLP``).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Mage-VL-specific.
"""

from __future__ import annotations

import math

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
    sharding_weight_loader_with_padding,
)

from .config import MageVLTextConfig

#: The MLP kernel tiles the intermediate dim of each rank in units of this
#: size, so each rank's shard is padded to a multiple of it.
MLP_INTERMEDIATE_ALIGN = 128


def is_decode_step(attn_metadata: dict, layer_name: str = "layers.0.self_attn") -> bool:
    """Return True for a decode step (every query at most the decode threshold)."""
    meta = attn_metadata[layer_name]
    return meta["max_query_len"] <= meta["decode_token_threshold"]


class MageVLTextRMSNorm(nn.Module):
    """RMSNorm that computes in FP32 and returns the input dtype."""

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


class MageVLTextRotaryEmbedding(nn.Module):
    """1D RoPE over the full head dim.

    ``forward`` returns the half-dim tables. The attention doubles them, as in
    ``cat((freqs, freqs))`` of the HF rotary embedding.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: MageVLTextConfig):
        super().__init__()
        dim = config.head_dim
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.Tensor, dtype: torch.dtype = torch.bfloat16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cos, sin)``, each ``[T, head_dim / 2]``, for ``[T]`` positions."""
        freqs = (
            self.inv_freq[:, None].float() @ position_ids.reshape(1, -1).float()
        ).transpose(0, 1)
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


class MageVLTextAttention(nn.Module):
    """GQA attention with a per-head QK RMSNorm before the RoPE.

    Prefill: SP all-gather, ``NF.qkv_proj`` with the fused QK norm and RoPE,
    the KV cache write, ``NF.flash_attention`` over the tokens of the step (or
    ``NF.segmented_attention`` over the paged cache when segmented prefill is
    on), ``NF.o_proj``, then a reduce-scatter. Decode: the fused
    ``NF.attention_decode`` kernel, then an all-reduce.

    >>> PARALLELISM: The Q heads are sharded over the TP ranks. When the TP
    degree is at least the KV head count, each rank holds one KV head
    (replicated). <<<
    """

    def __init__(self, config: MageVLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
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
        self.q_size, self.kv_size = q_size, kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )
        self.q_layernorm = MageVLTextRMSNorm(
            self.head_dim, self.rms_norm_eps, self.dtype
        )
        self.k_layernorm = MageVLTextRMSNorm(
            self.head_dim, self.rms_norm_eps, self.dtype
        )

        self.k_cache = None
        self.v_cache = None

        # >>> PARALLELISM: The weight loaders shard the checkpoint tensors <<<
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
                shard_size=q_size,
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
        meta = attn_metadata[self.layer_name]
        if meta["max_query_len"] <= meta["decode_token_threshold"]:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, meta
            )
        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, meta)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        meta: dict,
    ) -> torch.Tensor:
        """QKV projection with QK norm and RoPE, KV write, attention, O proj."""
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

        # KV cache write. paged_slot_indices sends a padding slot (-1) to the
        # null block.
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        kv_heads = self.num_key_value_heads_per_rank
        head_indices = torch.arange(
            kv_heads, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        put_index = (
            block_indices.repeat(kv_heads),
            head_indices,
            position_indices.repeat(kv_heads),
        )
        self.k_cache.index_put_(put_index, k.reshape(-1, self.head_dim))
        self.v_cache.index_put_(put_index, v.reshape(-1, self.head_dim))

        kv_segment_size = meta.get("kv_segment_size")
        if kv_segment_size:
            # Segmented prefill: the chunk attends to the cached context.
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
            # One-step prefill: attend over the tokens of this step. The
            # factory rejects a chunked prefill without segmented prefill.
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
        # >>> PARALLELISM: Reduce-scatter back to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        meta: dict,
    ) -> torch.Tensor:
        """Decode through the fused attention kernel with QK norm and RoPE."""
        block_table = meta["block_table_tensor"]
        batch = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        s_decode = tokens // batch

        x = hidden_states.to(self.dtype).view(batch, s_decode, hidden)
        cos, sin = position_embeddings
        half = self.head_dim // 2
        # [T, head_dim / 2] -> the kernel layout [head_dim / 2, B, S].
        cos_kernel = (
            cos[:, :half].view(batch, s_decode, half).permute(2, 0, 1).contiguous()
        ).to(self.dtype)
        sin_kernel = (
            sin[:, :half].view(batch, s_decode, half).permute(2, 0, 1).contiguous()
        ).to(self.dtype)

        # The shared 2D block table and the [B, S] slots: attention_decode
        # builds the per-head kernel mapping. The kernel writes the new K and V
        # into the bound caches in place.
        output = NF.attention_decode(
            X=x,
            W_qkv=self.qkv_proj_weight,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_W_Q=self.q_layernorm.weight.view(self.head_dim, 1),
            rmsnorm_QK_pre_rope_W_K=self.k_layernorm.weight.view(self.head_dim, 1),
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=positions.view(batch, s_decode).to(torch.float32),
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            update_cache=True,
            kv_cache_update_idx=meta["slot_mapping"]
            .view(batch, s_decode)
            .to(torch.uint32),
            W_out=self.o_proj_weight,
            transposed_out=False,
            out_in_sb=False,
        )
        # >>> PARALLELISM: All-reduce after the decode kernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


class MageVLTextMLP(nn.Module):
    """SwiGLU MLP ``down(silu(gate(x)) * up(x))`` with a padded rank shard.

    The intermediate size 9728 gives 608 channels per rank at TP 16, which is
    not a multiple of ``MLP_INTERMEDIATE_ALIGN``. The loaders pad each rank's
    shard with zeros to 640 channels. A zero gate and up column gives a zero
    activation, and a zero down row adds nothing, so the output does not
    change.

    >>> PARALLELISM: gate and up are sharded on the intermediate dim (output),
    down on the intermediate dim (input). Prefill: SP all-gather before and a
    reduce-scatter after. Decode: an all-reduce after. <<<
    """

    def __init__(self, config: MageVLTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The intermediate_size {config.intermediate_size} does not divide "
                f"by the TP degree {self.world_size}."
            )
        self.unpadded_intermediate_per_rank = (
            config.intermediate_size // self.world_size
        )
        self.intermediate_size_per_rank = (
            math.ceil(self.unpadded_intermediate_per_rank / MLP_INTERMEDIATE_ALIGN)
            * MLP_INTERMEDIATE_ALIGN
        )

        hidden, per_rank, dtype = (
            config.hidden_size,
            self.intermediate_size_per_rank,
            config.torch_dtype,
        )
        self.gate_proj_weight = nn.Parameter(torch.empty(hidden, per_rank, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(hidden, per_rank, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(per_rank, hidden, dtype=dtype))

        unpadded = self.unpadded_intermediate_per_rank
        gate_up_loader = sharding_weight_loader_with_padding(
            shard_dim=1,
            shard_size=unpadded,
            num_shards=self.world_size,
            is_storage_transposed=True,
            pad_dim=1,
            padded_size=per_rank,
            unpadded_size=unpadded,
        )
        down_loader = sharding_weight_loader_with_padding(
            shard_dim=0,
            shard_size=unpadded,
            num_shards=self.world_size,
            is_storage_transposed=True,
            pad_dim=0,
            padded_size=per_rank,
            unpadded_size=unpadded,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )
        # >>> PARALLELISM: Combine the TP shards <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output


class MageVLTextDecoderLayer(nn.Module):
    """Pre-norm decoder layer: RMSNorm -> attention -> RMSNorm -> MLP."""

    def __init__(self, config: MageVLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = MageVLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = MageVLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = MageVLTextAttention(config, layer_idx=layer_idx)
        self.mlp = MageVLTextMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        is_prefill = not is_decode_step(attn_metadata, self.self_attn.layer_name)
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
            self.post_attention_layernorm(hidden_states), is_prefill=is_prefill
        )
        return residual + hidden_states


class MageVLTextModel(nn.Module):
    """Text backbone: vocab-sharded embedding, decoder layers, final RMSNorm."""

    def __init__(self, config: MageVLTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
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
            [MageVLTextDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = MageVLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = MageVLTextRotaryEmbedding(config)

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
            positions: ``[T]`` token positions, for the RoPE and the KV cache.
            attn_metadata: The attention metadata of each layer.
            rank: The TP rank tensor.
            encoder_embedding_buffer: The on-device encoder cache,
                ``[num_blocks, block_size, D]`` (prefill only).
            encoder_slot_mapping: ``[T]`` int32 flat cache slot of each
                position, or a value at or above ``num_blocks * block_size``
                for a text position.

        Returns:
            ``[T, hidden_size]`` (the full sequence, also in prefill).
        """
        is_prefill = not is_decode_step(attn_metadata)

        # >>> PARALLELISM: VocabDimShardedEmbedding scatters the SP shards <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        # <-- MODEL-SPECIFIC: the image tokens replace the <|image_pad|>
        # embeddings in prefill. Mage-VL has no deepstack levels.
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            hidden_states, _ = merge_multimodal_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
            )

        position_embeddings = self.rotary_emb(positions, dtype=hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather to rebuild the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states
