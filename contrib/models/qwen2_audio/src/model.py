# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen2-Audio composed model (BF16).

``Qwen2AudioForConditionalGeneration``: the Whisper-style audio encoder and
projector, the Qwen2 text decoder, and the merge of the audio embeddings into
the ``<|AUDIO|>`` positions.

The text decoder is a dense Qwen2-7B: 32 Q heads and 32 KV heads, head_dim
128, a Q, K and V bias, no output-projection bias, a SiLU gated MLP, standard
1D RoPE (theta 10000), no QK-norm and an untied lm_head.

Kernel paths (text decoder):
  - Prefill: ``NF.qkv_proj`` (fused RMSNorm, QKV bias and RoPE),
    ``NF.flash_attention`` or ``NF.segmented_attention``, ``NF.o_proj``,
    ``NF.mlp`` (CTE).
  - Decode: ``NF.attention_decode`` (fused attention block with the QKV bias
    and the in-kernel cache update), ``NF.mlp`` (TKG, fused residual add and
    RMSNorm).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Qwen2-Audio specific.
"""

from __future__ import annotations

import logging
import math
import time as _time

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import NormType
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .audio_encoder import Qwen2AudioEncoder
from .audio_merge import merge_audio_embeddings
from .config import (
    NUM_MEL_FRAMES_PER_WINDOW,
    Qwen2AudioConfig,
    Qwen2AudioTextConfig,
    conv_output_len,
    encoder_block_buckets,
    padded_intermediate_size,
    pooled_output_len,
)
from .weight_loaders import text_qkv_bias_loader

logger = logging.getLogger(__name__)

# HF checkpoint prefixes.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"


def audio_cache_write_indices(
    embed_lens: list[int],
    item_cache_blocks: list[list[int]],
    cache_block_size: int,
    scratch_block_id: int,
    num_blocks: int,
    window_embeds: int,
) -> torch.Tensor:
    """Map each encoder output row to its flat encoder-cache row.

    The encoder gives ``window_embeds`` rows for each of its ``num_blocks``
    blocks, one clip for each block. The embeddings of a clip are the first
    ``embed_lens[i]`` rows of its block, and the clip stores them densely in
    its cache blocks: embedding ``j`` goes to row
    ``blocks[j // cache_block_size] * cache_block_size + j % cache_block_size``.
    The other rows (the pad tail of a clip and the rows of a padding block)
    go to the scratch block.

    Args:
        embed_lens: Valid embeddings of each clip.
        item_cache_blocks: Cache blocks of each clip, from
            ``EncoderCacheBlocks.allocate``.
        cache_block_size: Embedding rows in one cache block.
        scratch_block_id: The cache block that takes the padding rows.
        num_blocks: Encoder blocks of this run (at least the clip count).
        window_embeds: Output rows of one block (750).

    Returns:
        ``[num_blocks * window_embeds]`` int64 flat cache rows.

    Example:
        >>> audio_cache_write_indices([3], [[2]], 4, 9, 2, 4).tolist()
        [8, 9, 10, 36, 36, 36, 36, 36]
    """
    rows = torch.full(
        (num_blocks * window_embeds,),
        scratch_block_id * cache_block_size,
        dtype=torch.int64,
    )
    for clip, (n, blocks) in enumerate(zip(embed_lens, item_cache_blocks)):
        run = torch.as_tensor(blocks, dtype=torch.int64)
        j = torch.arange(n, dtype=torch.int64)
        start = clip * window_embeds
        rows[start : start + n] = (
            run[j // cache_block_size] * cache_block_size + j % cache_block_size
        )
    return rows


# =============================================================================
# Text decoder
# =============================================================================


class Qwen2AudioTextRMSNorm(nn.Module):
    """RMS normalization, as HF ``Qwen2RMSNorm``. The kernels fuse it."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states.to(input_dtype)).to(input_dtype)


class Qwen2AudioTextRotaryEmbedding(nn.Module):
    """Standard RoPE (rotate_half). <-- MODEL-SPECIFIC: rope_theta 10000."""

    def __init__(self, config: Qwen2AudioTextConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        freqs = (inv_freq[:, None] @ position_ids[None, :].float()).transpose(0, 1)
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


class Qwen2AudioTextAttention(nn.Module):
    """Multi-head attention with TP head sharding and a QKV bias.

    >>> PARALLELISM: TP + SP <<<
    - Prefill: all-gather from SP -> QKV kernel (fused RMSNorm, bias, RoPE)
      -> KV cache write -> attention -> O proj -> reduce-scatter to SP.
    - Decode: fused attention block (fused RMSNorm, QKV bias, RoPE, cache
      update, O proj) -> all-reduce.

    <-- MODEL-SPECIFIC:
    - 32 Q heads and 32 KV heads. TP 4 gives 8 Q and 8 KV heads on each rank.
    - The checkpoint has q/k/v biases and no o_proj bias.
    - No QK-norm, no sinks, no sliding window.
    """

    def __init__(self, config: Qwen2AudioTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Head sharding <<<
        if (
            self.num_attention_heads % self.world_size != 0
            or self.num_key_value_heads % self.world_size != 0
        ):
            raise ValueError(
                f"tp_size ({self.world_size}) does not divide the "
                f"{self.num_attention_heads} Q heads and the "
                f"{self.num_key_value_heads} KV heads. Use --tensor-parallel-size 4."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank = self.num_key_value_heads // self.world_size
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = self.num_attention_heads * self.head_dim // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: fused [q | k | v] bias of this rank.
        self.qkv_proj_bias = nn.Parameter(torch.empty(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # Pre-attention RMSNorm. The QKV kernel and the decode kernel fuse it.
        self.input_layernorm = Qwen2AudioTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, self.dtype
        )

        # The runner binds the KV caches.
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the QKV and O-proj weights. <<<"""
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                shard_dim=1,
                num_shards=self.world_size,
                is_storage_transposed=True,
                num_kv_replicas=1,
            ),
        )
        set_weight_loader(
            self.qkv_proj_bias, text_qkv_bias_loader(self.q_size, self.kv_size)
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
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<

        This module owns ``input_layernorm``. The caller must not normalize
        ``hidden_states`` first.
        """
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

    # -- Prefill path ---------------------------------------------------------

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
        tokens, _ = hidden_states.shape

        # Fused input RMSNorm + QKV projection + bias + RoPE. The kernel adds
        # the bias before RoPE, the same order as HF Qwen2.
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias.unsqueeze(0),
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            norm_type=NormType.RMS_NORM,
            norm_weights=self.input_layernorm.weight.view(1, -1),
            eps=self.input_layernorm.variance_epsilon,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        # [T, Nh, Dh] -> [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # KV cache write. paged_slot_indices sends the padding slots (-1) to
        # the null block.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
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

        # Causal attention. No sinks, no sliding window.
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

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """>>> PARALLELISM: Fused attention block with TP. <<<

        <-- MODEL-SPECIFIC: ``bias_qkv`` carries the QKV bias. QK-norm is off.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        if tokens != B * S_decode:
            raise ValueError(
                f"The decode token count ({tokens}) is not a multiple of the batch "
                f"size ({B}). Give the same token count for each sequence."
            )
        if positions is None:
            raise ValueError(
                "Decode has no positions. The causal decode mask needs positions."
            )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        X = hidden_states.view(B, S_decode, hidden)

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

        # The mask layout depends on the KV heads of the cache it reads.
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S_decode).to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )

        # Pass vLLM's shared KV mapping as is: the 2D block table and the slots
        # [B, S]. attention_decode builds the kernel's per-head mapping from
        # them. Pass the bound 4D cache itself, not a view of it, because the
        # kernel writes the new K and V into it in place (update_cache=True).
        active_blocks_table = block_table.to(torch.int32)
        kv_cache_update_idx = slot_mapping.view(B, S_decode).to(torch.uint32)

        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=True,
            rmsnorm_X_eps=self.input_layernorm.variance_epsilon,
            rmsnorm_X_gamma=self.input_layernorm.weight.view(1, -1),
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_proj_bias.unsqueeze(0),
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


class Qwen2AudioTextMLP(nn.Module):
    """Dense SwiGLU MLP with TP intermediate sharding.

    >>> PARALLELISM: TP + SP <<<
    - Prefill: norm on the SP shard -> all-gather -> MLP kernel -> reduce-scatter.
    - Decode: MLP kernel with the fused RMSNorm and residual add -> all-reduce.

    <-- MODEL-SPECIFIC: down(silu(gate(x)) * up(x)), no bias. The per-rank
    intermediate size is zero-padded to a multiple of 128 for the kernel
    (``padded_intermediate_size``).
    """

    def __init__(self, config: Qwen2AudioTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.hidden_size = config.hidden_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) does not divide by "
                f"tp_size ({self.world_size}). Use --tensor-parallel-size 4."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        self.padded_intermediate_size_per_rank = padded_intermediate_size(
            config.intermediate_size, self.world_size
        )
        dtype = config.torch_dtype
        padded = self.padded_intermediate_size_per_rank

        self.post_attention_layernorm = Qwen2AudioTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, dtype
        )
        self.gate_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, padded, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, padded, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(padded, self.hidden_size, dtype=dtype)
        )
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding, then zero padding of each shard. <<<"""
        common = dict(
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
            padded_size=self.padded_intermediate_size_per_rank,
            unpadded_size=self.intermediate_size_per_rank,
        )
        gate_up_loader = sharding_weight_loader_with_padding(
            shard_dim=1, pad_dim=1, **common
        )
        down_loader = sharding_weight_loader_with_padding(
            shard_dim=0, pad_dim=0, **common
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        *,
        fused_add_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the MLP. Decode can fuse the residual add.

        This module owns ``post_attention_layernorm``. When ``fused_add_tensor``
        is given, the return is ``(output, residual_sum)``.
        """
        if is_prefill and fused_add_tensor is not None:
            raise ValueError(
                "The prefill path must not fuse the residual add. Give "
                "fused_add_tensor on decode only."
            )

        if is_prefill:
            hidden_states = self.post_attention_layernorm(hidden_states)
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            norm_type = NormType.NO_NORM
            ln_w = None
        else:
            norm_type = NormType.RMS_NORM
            ln_w = self.post_attention_layernorm.weight.view(1, -1)

        result = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            column_tiling=False,
            eps=self.post_attention_layernorm.variance_epsilon,
            ln_w=ln_w,
            norm_type=norm_type,
            fused_add_tensor=fused_add_tensor,
            store_fused_add_result=fused_add_tensor is not None,
        )
        if fused_add_tensor is not None:
            output, fused_add_result = result
        else:
            output, fused_add_result = result, None

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        if fused_add_result is not None:
            return output, fused_add_result
        return output


class Qwen2AudioTextDecoderLayer(nn.Module):
    """One Qwen2 decoder layer: attention + residual, MLP + residual."""

    def __init__(self, config: Qwen2AudioTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Qwen2AudioTextAttention(config, layer_idx=layer_idx)
        self.mlp = Qwen2AudioTextMLP(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        is_decode = (
            attn_metadata[layer_name]["max_query_len"]
            <= attn_metadata[layer_name]["decode_token_threshold"]
        )

        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        # Decode gives the attention residual to the MLP kernel. The kernel adds
        # it before the norm and returns the sum.
        if is_decode:
            hidden_states, residual = self.mlp(
                hidden_states, is_prefill=False, fused_add_tensor=residual
            )
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.mlp(hidden_states, is_prefill=True)
        return residual + hidden_states


class Qwen2AudioTextModel(nn.Module):
    """Qwen2 text decoder backbone.

    >>> PARALLELISM: TP + sequence parallelism (SP) on the prefill residual. <<<
    SP needs ``T % world_size == 0`` and ``T > world_size``.
    """

    def __init__(self, config: Qwen2AudioTextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                Qwen2AudioTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen2AudioTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Qwen2AudioTextRotaryEmbedding(config)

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
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first = attn_metadata["layers.0.self_attn"]
        is_prefill = first["max_query_len"] > first["decode_token_threshold"]

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # Audio merge (prefill only). Scatter the encoder outputs from the
        # on-device cache into the audio placeholder positions. The slot
        # mapping gives one flat cache row for each batch position.
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            hidden_states = merge_audio_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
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

        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )
        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather of the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Composed model
# =============================================================================


class Qwen2AudioForConditionalGeneration(nn.Module):
    """Composed Qwen2-Audio model: audio encoder + Qwen2 text decoder.

    ``get_encoder`` and ``build_encoder_synthetic_inputs`` are the encoder
    warmup methods that the Neuron worker calls (``SupportsEncoderWarmup``).
    """

    def __init__(self, config: Qwen2AudioConfig):
        super().__init__()

        # >>> PARALLELISM: encoder/LM pool role flags <<<
        audio_neuron_config = (
            config.audio_config.neuron_config if config.audio_config else None
        )
        self.mm_encoder_only = bool(
            audio_neuron_config and audio_neuron_config.mm_encoder_only
        )
        self.mm_language_model_only = bool(
            audio_neuron_config and audio_neuron_config.mm_language_model_only
        )

        self.config = config
        self.text_config = config.text_config

        # The runner compiles the tower under this exact attribute name.
        if config.audio_config is not None and not self.mm_language_model_only:
            self.audio_tower = Qwen2AudioEncoder(config.audio_config)
        else:
            self.audio_tower = None

        if not self.mm_encoder_only:
            self.language_model = Qwen2AudioTextModel(config.text_config)
        else:
            self.language_model = None

        # >>> PARALLELISM: text TP group (lm_head + logits gather) <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        if not self.mm_encoder_only:
            # >>> PARALLELISM: vocab-sharded lm_head (column parallel) <<<
            self.lm_head = neuron_nn.ColumnParallelLinear(
                config.text_config.hidden_size,
                config.text_config.vocab_size,
                bias=False,
                dtype=config.text_config.torch_dtype,
                gather_output=not self.on_device_sampling_config,
                tp_group=self.tp_group.device_group,
                weight_layout="in_out",
            )
            transposed = self.lm_head.weight_layout == "in_out"
            set_weight_loader(
                self.lm_head.weight,
                sharding_weight_loader_with_padding(
                    shard_dim=1 if transposed else 0,
                    shard_size=self.text_config.vocab_size // self.world_size,
                    num_shards=self.world_size,
                    is_storage_transposed=transposed,
                    pad_dim=0 if transposed else 1,
                    padded_size=self.text_config.hidden_size,
                    unpadded_size=self.text_config.hidden_size,
                ),
            )
            if self.on_device_sampling_config is not None:
                self.sampler = Sampler(
                    self.on_device_sampling_config,
                    process_group=self.tp_group.device_group,
                )
            else:
                self.sampler = None
        else:
            self.lm_head = None
            self.sampler = None

    # ------------------------------------------------------------------
    # Compiler arguments
    # ------------------------------------------------------------------

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc arguments.

        The decode graph and the audio encoder graph compile at ``-O3``.
        Prefill keeps the base level.

        Example:
            >>> model.compiler_args_for("decode", None, ["-O2"])  # doctest: +SKIP
            ['-O3']
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Scope the resolved arguments of this graph for an in-process compile."""
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig = None,
        encoder_neuron_config: EncoderNeuronConfig = None,
    ):
        """Build the composed model from the HF config and the neuron configs."""
        config = Qwen2AudioConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            audio_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill step (with the audio merge) or one decode step."""
        positions = positions.to(torch.int32)
        first = attn_metadata["layers.0.self_attn"]
        is_prefill = first["max_query_len"] > first["decode_token_threshold"]

        T = input_ids.shape[0]
        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length {T} is not valid for sequence parallelism "
                f"(world_size={self.world_size}). Use a length that is larger "
                f"than {self.world_size} and a multiple of {self.world_size}."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        gathered_logits = None
        if self._gather_logits:
            # A dim-1 all-gather gives a non-contiguous view. The runner runs
            # vLLM's sampler on these logits for logprobs, and its penalty ops
            # need a contiguous tensor.
            gathered_logits = self.tp_group.all_gather(logits, dim=1).contiguous()

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ------------------------------------------------------------------
    # KV cache wiring
    # ------------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        if self.language_model is None:
            return KVSpec(layers=[])
        layers = []
        for i, layer in enumerate(self.language_model.layers):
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
        if self.language_model is None:
            return
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Call bind_kv_cache() before the first forward pass."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_text_weight_mappings(
        cls, num_hidden_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Map each text parameter name to its HF checkpoint key or keys."""
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{HF_TEXT_PREFIX}.embed_tokens.weight",
            "language_model.norm.weight": f"{HF_TEXT_PREFIX}.norm.weight",
            "lm_head.weight": (
                f"{HF_TEXT_PREFIX}.embed_tokens.weight"
                if tie_word_embeddings
                else HF_LM_HEAD_KEY
            ),
        }
        for layer_id in range(num_hidden_layers):
            our = f"language_model.layers.{layer_id}"
            hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"
            mappings[f"{our}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{our}.self_attn.qkv_proj_bias"] = [
                f"{hf}.self_attn.q_proj.bias",
                f"{hf}.self_attn.k_proj.bias",
                f"{hf}.self_attn.v_proj.bias",
            ]
            mappings[f"{our}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"
            mappings[f"{our}.self_attn.input_layernorm.weight"] = (
                f"{hf}.input_layernorm.weight"
            )
            mappings[f"{our}.mlp.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )
            mappings[f"{our}.mlp.gate_proj_weight"] = f"{hf}.mlp.gate_proj.weight"
            mappings[f"{our}.mlp.up_proj_weight"] = f"{hf}.mlp.up_proj.weight"
            mappings[f"{our}.mlp.down_proj_weight"] = f"{hf}.mlp.down_proj.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the text weights, then the audio tower and projector weights."""
        if not self.mm_encoder_only:
            mappings = self.build_text_weight_mappings(
                len(self.language_model.layers),
                self.text_config.tie_word_embeddings,
            )
            checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
            rank_sharded = checkpoint.load_sharded_pipelined(
                self.rank,
                self.world_size,
                self,
                mappings,
                device,
                strict=False,
            ).state_dict
            for name, tensor in rank_sharded.items():
                if tensor.dtype != self.text_config.torch_dtype:
                    rank_sharded[name] = tensor.to(self.text_config.torch_dtype)
            self.load_state_dict(rank_sharded, strict=False, assign=True)

        # The audio tower loads its own weights on the encoder TP group.
        if self.audio_tower is not None:
            self.audio_tower.load_weights(checkpoint_path, "cpu", cache_dir)

    # ------------------------------------------------------------------
    # Encoder warmup (SupportsEncoderWarmup)
    # ------------------------------------------------------------------

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the audio tower. None on a language-only pool."""
        return self.audio_tower

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Make shape-only inputs for ``audio_tower(**kwargs)``.

        A bucket counts encoder blocks. One block of the attention block size
        (1536 tokens) holds one clip. The worker adds the
        ``encoder_cache_buffer`` argument.
        """
        ac = self.config.audio_config
        block_size = encoder_neuron_config.encoder_attention_block_size
        dp = encoder_neuron_config.dp_size
        num_blocks = math.ceil(bucket / dp) * dp
        return {
            "input_features": torch.zeros(
                num_blocks,
                ac.num_mel_bins,
                NUM_MEL_FRAMES_PER_WINDOW,
                dtype=ac.torch_dtype,
                device=device,
            ),
            "bound_min": torch.zeros(
                num_blocks, block_size, 1, dtype=torch.int32, device=device
            ),
            "bound_max": torch.full(
                (num_blocks, block_size, 1),
                ac.window_tokens,
                dtype=torch.int32,
                device=device,
            ),
            "write_indices": torch.zeros(
                num_blocks * ac.window_embeds, dtype=torch.int64, device=device
            ),
        }

    # ------------------------------------------------------------------
    # Audio encode path
    # ------------------------------------------------------------------

    def embed_multimodal(
        self,
        input_features: torch.Tensor | list[torch.Tensor] | None = None,
        feature_attention_mask: torch.Tensor | list[torch.Tensor] | None = None,
        audio_embeds: torch.Tensor | list[torch.Tensor] | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode the audio clips and write them into the on-device cache.

        Each clip uses one encoder block. A clip gives
        ``pooled_output_len(mel_len)`` embeddings, as many as the processor
        puts ``<|AUDIO|>`` tokens in the prompt, and stores them densely in
        its own cache blocks, so any cache block size works. The clips go to
        the encoder in groups of at most the largest bucket. A padding block
        writes into the scratch block.

        Args:
            input_features: ``[num_clips, num_mel_bins, 3000]`` log-mel, or a
                list of ``[num_mel_bins, 3000]`` tensors.
            feature_attention_mask: ``[num_clips, 3000]`` valid mel frames.
            audio_embeds: Precomputed embeddings. This path does not support them.
            encoder_cache: ``EncoderCacheBlocks`` (buffer, block_size, allocate,
                scratch_block_id).
            mm_hashes: One identifier for each clip, in clip order.
        """
        if audio_embeds is not None:
            raise NotImplementedError(
                "Qwen2-Audio on Neuron does not support audio_embeds input. "
                "Send the raw audio, so the processor makes input_features."
            )
        if input_features is None or feature_attention_mask is None:
            raise ValueError(
                "embed_multimodal got no input_features or no "
                "feature_attention_mask. Send audio through the Qwen2-Audio "
                "processor."
            )
        if self.audio_tower is None:
            raise RuntimeError(
                "embed_multimodal got audio on a language-only pool. Send audio "
                "to a pool that builds the audio tower."
            )

        t_start = _time.perf_counter()
        ac = self.config.audio_config
        enc_cfg = ac.neuron_config
        block_size = enc_cfg.encoder_attention_block_size

        if isinstance(input_features, (list, tuple)):
            input_features = torch.stack(
                [f.reshape(f.shape[-2:]) for f in input_features]
            )
        if isinstance(feature_attention_mask, (list, tuple)):
            feature_attention_mask = torch.stack(
                [m.reshape(m.shape[-1]) for m in feature_attention_mask]
            )
        if input_features.shape[-1] != NUM_MEL_FRAMES_PER_WINDOW:
            raise ValueError(
                f"input_features has {input_features.shape[-1]} mel frames. The "
                f"encoder needs {NUM_MEL_FRAMES_PER_WINDOW}. Use the Qwen2-Audio "
                "processor, which pads each clip to 30 s."
            )
        num_clips = input_features.shape[0]
        if mm_hashes is None or len(mm_hashes) != num_clips:
            raise ValueError(
                f"embed_multimodal got {0 if mm_hashes is None else len(mm_hashes)} "
                f"mm_hashes for {num_clips} clips. Give one hash for each clip."
            )

        mel_lens = [int(v) for v in feature_attention_mask.sum(-1).tolist()]
        conv_lens = [conv_output_len(m) for m in mel_lens]
        embed_lens = [pooled_output_len(m) for m in mel_lens]

        dp = enc_cfg.dp_size
        bucket_blocks = sorted(
            math.ceil(b / dp) * dp for b in encoder_block_buckets(enc_cfg)
        )
        if not bucket_blocks:
            raise ValueError(
                "The encoder config has no buckets. Set "
                '"encoder_graph_shapes": [[1536, 1]] in encoder_neuron_config.'
            )
        max_blocks = bucket_blocks[-1]

        device = next(self.audio_tower.parameters()).device
        for start in range(0, num_clips, max_blocks):
            end = min(start + max_blocks, num_clips)
            n = end - start
            num_blocks = next(b for b in bucket_blocks if b >= n)

            # 1. Reserve the cache blocks of each clip. The embeddings of a
            #    clip fill its blocks densely.
            item_cache_blocks = [
                encoder_cache.allocate(
                    mm_hashes[i],
                    encoder_cache.dense_tokens_per_block(
                        embed_lens[i], encoder_cache.block_size
                    ),
                )
                for i in range(start, end)
            ]

            # 2. Build the padded inputs. A padding block holds zeros, attends
            #    to all 1500 of its tokens (so that no row is fully masked),
            #    and writes into the scratch block.
            features = input_features.new_zeros(
                num_blocks, ac.num_mel_bins, NUM_MEL_FRAMES_PER_WINDOW
            )
            features[:n] = input_features[start:end]
            bound_min = torch.zeros(num_blocks, block_size, 1, dtype=torch.int32)
            bound_max = torch.full(
                (num_blocks, block_size, 1), ac.window_tokens, dtype=torch.int32
            )
            bound_max[:n] = torch.tensor(conv_lens[start:end], dtype=torch.int32).view(
                -1, 1, 1
            )
            write_indices = audio_cache_write_indices(
                embed_lens[start:end],
                item_cache_blocks,
                encoder_cache.block_size,
                encoder_cache.scratch_block_id,
                num_blocks,
                ac.window_embeds,
            )

            # 3. Run the encoder in cache-write mode, with the keyword
            #    arguments of the encoder warmup.
            with self._scoped_compiler_args("encoder"):
                self.audio_tower(
                    input_features=features.to(dtype=ac.torch_dtype, device=device),
                    bound_min=bound_min.to(device),
                    bound_max=bound_max.to(device),
                    write_indices=write_indices.to(device),
                    encoder_cache_buffer=encoder_cache.buffer,
                )

        logger.debug(
            "[embed_multimodal] %d clips: %.1fms",
            num_clips,
            (_time.perf_counter() - t_start) * 1000,
        )
