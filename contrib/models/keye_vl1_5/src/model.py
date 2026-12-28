# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Keye-VL-1.5 (BF16) for vLLM on Neuron.

The text decoder is a dense Qwen3 decoder: GQA with a per-head QK RMSNorm
before the RoPE, a SwiGLU MLP and no bias. Its RoPE is the 3D M-RoPE of
Keye-VL-1.5: each of the ``mrope_section`` chunks of the rotary frequencies
takes its position from one axis, in the order (temporal, height, width). For
text tokens the three axes are equal, so the RoPE is the 1D RoPE. The vision
encoder (``vision_encoder.py``) writes the image tokens into the on-device
encoder cache, and the prefill graph merges them into the prompt embeddings.

The text decoder, the generation wiring (LM head, on-device sampler, encoder
cache, M-RoPE inputs, KV cache spec) and the per-graph compiler arguments are
adapted from ``vllm_neuron/model/qwen3_vl/model_bf16.py`` and
``vllm_neuron/model/qwen3_vl/model_common.py`` of vLLM Neuron 0.32.0.1.3.0.
The differences:

- The M-RoPE frequency layout is chunked ``[TTT...HHH...WWW]``, not
  interleaved.
- There are no deepstack levels: the encoder cache holds the main image
  tokens only.
- The encoder cache blocks of an image can end with unused rows, because the
  plugin gives a contrib model cache blocks of ``encoder_attention_block_size``
  rows (see ``embed_multimodal``).
- The model takes images only. A video input raises a ``ValueError``.
- The checkpoint keys are ``model.*`` and ``lm_head.weight``.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Keye-VL-1.5-specific.
"""

from __future__ import annotations

import itertools
import logging
import time

import torch
import torch.nn as nn
from nkilib.core.utils.common_types import NormType
from vllm.distributed.parallel_state import get_tp_group
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.v1.utils import record_function_or_nullcontext

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from vllm_neuron.model.interfaces import SupportsEncoderWarmup, SupportsMRoPE
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, compiled_block_count
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import KeyeVL1_5Config, KeyeVL1_5TextConfig
from .vision_encoder import KeyeVisionModel
from .vision_inputs import (
    compute_mrope_positions,
    compute_rotary_pos_emb,
    keye_position_indices_and_weights,
    raster_to_window,
)
from .vision_packing import (
    BlockAssignment,
    BlockPackBuffer,
    compute_block_bounds,
    compute_cache_scatter_indices,
    pack_into_blocks,
    pack_vision_run,
    split_items_for_bucket,
)

logger = logging.getLogger(__name__)

#: Checkpoint prefix of the text decoder.
HF_TEXT_PREFIX = "model"

VIDEO_UNSUPPORTED = (
    "Keye-VL-1.5 on Neuron takes image inputs only, not video. "
    'Set --limit-mm-per-prompt \'{"image": 1, "video": 0}\'.'
)


# ---------------------------------------------------------------------------
# Text decoder
# ---------------------------------------------------------------------------


class KeyeTextRMSNorm(nn.Module):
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


class KeyeTextRotaryEmbedding(nn.Module):
    """3D M-RoPE with chunked (temporal, height, width) frequency sections.

    The checkpoint's attention splits the doubled ``cos`` and ``sin`` into
    ``mrope_section * 2`` chunks and takes chunk ``i`` from axis ``i % 3``.
    This module selects the same chunks on the half-dimension frequencies, and
    the attention doubles them, so the two forms are equal.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: KeyeVL1_5TextConfig):
        super().__init__()
        dim = config.head_dim
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = list(config.mrope_section)

    @staticmethod
    def select_mrope_sections(
        freqs: torch.Tensor, mrope_section: list[int]
    ) -> torch.Tensor:
        """Take chunk ``i`` of the frequencies from axis ``i % 3``.

        Args:
            freqs: ``[3, bs, seq_len, head_dim / 2]`` frequencies of each axis.
            mrope_section: The frequency pairs of each chunk, for example
                ``[16, 24, 24]``.

        Returns:
            ``[bs, seq_len, head_dim / 2]`` frequencies.
        """
        chunks = freqs.split(list(mrope_section), dim=-1)
        return torch.cat([chunk[i % 3] for i, chunk in enumerate(chunks)], dim=-1)

    def forward(
        self, position_ids: torch.Tensor, dtype: torch.dtype = torch.bfloat16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cos, sin)``, each ``[T, head_dim / 2]``.

        Args:
            position_ids: ``[T]`` text positions, or ``[3, T]`` M-RoPE positions.
            dtype: The output dtype.
        """
        if position_ids.ndim == 1:
            position_ids = position_ids[None, None, :].expand(3, 1, -1)
        else:
            position_ids = position_ids.unsqueeze(1)  # [3, 1, T]
        inv_freq = self.inv_freq[None, None, :, None].float().expand(3, 1, -1, 1)
        freqs = (inv_freq @ position_ids[:, :, None, :].float()).transpose(2, 3)
        # <-- MODEL-SPECIFIC: chunked M-RoPE sections.
        freqs = self.select_mrope_sections(freqs, self.mrope_section)[0]
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


class KeyeTextAttention(nn.Module):
    """GQA attention with a per-head QK RMSNorm before the M-RoPE.

    Prefill: SP all-gather, ``NF.qkv_proj`` with the fused QK norm and RoPE,
    the KV cache write, ``NF.flash_attention`` over the tokens of the step (or
    ``NF.segmented_attention`` over the paged cache when segmented prefill is
    on), ``NF.o_proj``, then a reduce-scatter. Decode: the fused
    ``NF.attention_decode`` kernel, then an all-reduce.

    Parallelism: the Q heads shard over the TP ranks. When the TP degree is at
    least the KV head count, each rank holds one KV head (replicated).
    """

    def __init__(self, config: KeyeVL1_5TextConfig, layer_idx: int):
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
        self.q_layernorm = KeyeTextRMSNorm(self.head_dim, self.rms_norm_eps, self.dtype)
        self.k_layernorm = KeyeTextRMSNorm(self.head_dim, self.rms_norm_eps, self.dtype)

        self.k_cache = None
        self.v_cache = None

        # >>> PARALLELISM: weight loaders shard the checkpoint tensors <<<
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
        """QKV proj with QK norm and RoPE, KV write, attention, O proj."""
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
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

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


class KeyeTextMLP(nn.Module):
    """SwiGLU MLP ``down(silu(gate(x)) * up(x))`` with TP intermediate shards."""

    def __init__(self, config: KeyeVL1_5TextConfig):
        super().__init__()
        # >>> PARALLELISM: TP group and intermediate sharding <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        per_rank = config.intermediate_size // self.world_size
        dtype, h = config.torch_dtype, config.hidden_size

        self.gate_proj_weight = nn.Parameter(torch.empty(h, per_rank, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(h, per_rank, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(per_rank, h, dtype=dtype))

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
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


class KeyeTextDecoderLayer(nn.Module):
    """Pre-norm decoder layer: RMSNorm, attention, residual, RMSNorm, MLP."""

    def __init__(self, config: KeyeVL1_5TextConfig, layer_idx: int):
        super().__init__()
        h, eps, dtype = config.hidden_size, config.rms_norm_eps, config.torch_dtype
        self.input_layernorm = KeyeTextRMSNorm(h, eps, dtype)
        self.post_attention_layernorm = KeyeTextRMSNorm(h, eps, dtype)
        self.self_attn = KeyeTextAttention(config, layer_idx)
        self.mlp = KeyeTextMLP(config)
        self.layer_name = f"layers.{layer_idx}.self_attn"

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]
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


class KeyeTextModel(nn.Module):
    """Text backbone: vocab-sharded embedding, image merge, layers, final norm.

    In prefill the embedding gives the sequence-parallel (SP) shard of each
    rank, and the image tokens from the encoder cache replace the embeddings
    of the image placeholder positions. After the last layer an all-gather
    rebuilds the full sequence.
    """

    def __init__(self, config: KeyeVL1_5TextConfig):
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
            [KeyeTextDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = KeyeTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = KeyeTextRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        rotary_position_ids: torch.Tensor | None,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the backbone.

        Args:
            input_ids: ``[T]`` token ids.
            positions: ``[T]`` sequence positions (KV cache and decode mask).
            rotary_position_ids: ``[3, T]`` M-RoPE positions, or None for 1D
                positions.
            attn_metadata: The per-layer attention metadata.
            rank: The TP rank tensor.
            encoder_embedding_buffer: ``[num_blocks, block_size, hidden]``
                encoder cache buffer (prefill only).
            encoder_slot_mapping: ``[T]`` int32 cache slot of each position, or
                a value at or above ``num_blocks * block_size`` for text.
        """
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        # >>> PARALLELISM: the embedding scatters the SP shard in prefill <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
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

        rope_positions = (
            positions if rotary_position_ids is None else rotary_position_ids
        )
        position_embeddings = self.rotary_emb(rope_positions, dtype=hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather of the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------


def _vision_pack_buffers(
    encoder_neuron_config: EncoderNeuronConfig | None,
) -> dict[int, dict[str, BlockPackBuffer]]:
    """Return the reused CPU pack buffers, one set for each attention block size.

    Each buffer reserves the block count of the largest graph at its size.
    """
    reserve: dict[int, int] = {}
    if encoder_neuron_config and encoder_neuron_config.num_encoder_input_buckets:
        for shape in encoder_neuron_config.get_encoder_graph_shapes():
            reserve[shape.block_size] = max(
                reserve.get(shape.block_size, 0), shape.num_blocks
            )
    return {
        block_size: {
            name: BlockPackBuffer(reserve_blocks=blocks)
            for name in ("pixels", "cos", "sin", "idx", "weight")
        }
        for block_size, blocks in reserve.items()
    }


def _pack(
    buffer: BlockPackBuffer, sources: list[torch.Tensor], assignment: BlockAssignment
) -> torch.Tensor:
    """Pack ``[tokens, ...]`` sources into a view of the reused block buffer."""
    view = buffer.get(
        assignment.num_blocks,
        assignment.block_size,
        tuple(sources[0].shape[1:]),
        sources[0].dtype,
    )
    return pack_into_blocks(sources, assignment, view)


class KeyeVL1_5ForConditionalGeneration(
    nn.Module, SupportsEncoderWarmup, SupportsMRoPE
):
    """Keye-VL-1.5: vision encoder, text decoder, LM head and sampler."""

    def __init__(self, config: KeyeVL1_5Config):
        super().__init__()
        encoder_neuron_config = config.vision_config.neuron_config
        # The construction roles of a disaggregated encoder setup. Both are
        # False for one engine that runs the encoder and the text decoder.
        self.mm_encoder_only = bool(
            encoder_neuron_config and encoder_neuron_config.mm_encoder_only
        )
        self.mm_language_model_only = bool(
            encoder_neuron_config and encoder_neuron_config.mm_language_model_only
        )
        self.config = config
        self.text_config = config.text_config
        self._vision_pack_buffers = _vision_pack_buffers(encoder_neuron_config)

        self.visual = (
            None
            if self.mm_language_model_only
            else KeyeVisionModel(config.vision_config, dtype=torch.bfloat16)
        )
        self.language_model = (
            None if self.mm_encoder_only else KeyeTextModel(config.text_config)
        )

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )

        self.lm_head = None
        self.sampler = None
        if not self.mm_encoder_only:
            tc = config.text_config
            # >>> PARALLELISM: Column-parallel LM head, sharded on the vocab <<<
            self.lm_head = neuron_nn.ColumnParallelLinear(
                tc.hidden_size,
                tc.vocab_size,
                bias=False,
                dtype=tc.torch_dtype,
                gather_output=not self.on_device_sampling_config,
                tp_group=self.tp_group.device_group,
                weight_layout="in_out",
            )
            set_weight_loader(
                self.lm_head.weight,
                sharding_weight_loader_with_padding(
                    shard_dim=1,
                    shard_size=tc.vocab_size // self.world_size,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                    pad_dim=0,
                    padded_size=tc.hidden_size,
                    unpadded_size=tc.hidden_size,
                ),
            )
            if self.on_device_sampling_config is not None:
                self.sampler = Sampler(
                    self.on_device_sampling_config,
                    process_group=self.tp_group.device_group,
                )

    @classmethod
    def from_configs(
        cls,
        hf_config,
        text_neuron_config=None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> KeyeVL1_5ForConditionalGeneration:
        """Build the model from the HF config and the NeuronConfigs."""
        return cls(
            KeyeVL1_5Config.from_configs(
                hf_config,
                text_neuron_config=text_neuron_config,
                encoder_neuron_config=encoder_neuron_config,
            )
        )

    # ── Compiler arguments ──────────────────────────────────────────────

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Return the neuronx-cc arguments of one graph.

        The decode graph and the encoder graph compile at ``-O3``. The prefill
        graph keeps the base arguments. An explicit ``--optimization-level``
        of the caller wins, because the runner then does not call this policy.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Scope the arguments of one graph for an in-process compile."""
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ── Forward ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        rotary_position_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        positions = positions.to(torch.int32)
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]
        num_tokens = input_ids.shape[0]
        if is_prefill and (
            num_tokens <= self.world_size or num_tokens % self.world_size != 0
        ):
            raise ValueError(
                f"The prefill length {num_tokens} must be larger than and a "
                f"multiple of the TP degree {self.world_size} for sequence "
                "parallelism. Use prefill buckets that are multiples of it."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            rotary_position_ids,
            attn_metadata,
            rank=rank,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )
        hidden_states = torch.index_select(hidden_states, 0, sampling_positions)
        logits = self.lm_head(hidden_states)

        # >>> PARALLELISM: Gather the sharded logits for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)
        return sampled_tokens, gathered_logits

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        """Return the ``[3, seq_len]`` M-RoPE positions and the decode delta.

        The model runner calls this method when it adds a request.

        Raises:
            ValueError: For a video input.
        """
        merge = self.config.vision_config.spatial_merge_size
        items = []
        for feature in mm_features:
            if feature.modality != "image":
                raise ValueError(VIDEO_UNSUPPORTED)
            t, h, w = feature.data["image_grid_thw"].data.reshape(-1).tolist()
            items.append((feature.mm_position.offset, int(t), h // merge, w // merge))
        return compute_mrope_positions(input_tokens, items)

    # ── Vision encoder ──────────────────────────────────────────────────

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """Encode images and write their tokens into the on-device cache.

        Args:
            pixel_values: ``[total_patches, 3, 14, 14]`` raster-order patches
                of all images, as the Keye image processor gives them.
            image_grid_thw: ``[num_images, 3]`` (t, h, w) patch grid of each
                image.
            encoder_cache: The ``EncoderCacheBlocks`` of the model runner.
            mm_hashes: One mm_hash for each image, in order.

        Raises:
            ValueError: For video inputs, image embeddings, an image grid with
                ``t != 1``, or images that no encoder bucket holds. Every check
                runs before the first cache block is allocated.
        """
        if pixel_values_videos is not None or video_grid_thw is not None:
            raise ValueError(VIDEO_UNSUPPORTED)
        if kwargs.get("image_embeds") is not None:
            raise ValueError(
                "Precomputed image_embeds are not supported for Keye-VL-1.5 on "
                "Neuron. Supply the image pixels."
            )
        if pixel_values is None or image_grid_thw is None:
            raise ValueError("embed_multimodal needs pixel_values and image_grid_thw.")
        grid_rows = [[int(v) for v in row] for row in image_grid_thw.tolist()]
        if len(mm_hashes) != len(grid_rows):
            raise ValueError(
                f"mm_hashes has {len(mm_hashes)} entries for {len(grid_rows)} "
                "images. Supply one hash for each image."
            )
        for t, h, w in grid_rows:
            if t != 1:
                raise ValueError(
                    f"An image grid has t={t}. Keye-VL-1.5 images have t=1. Use "
                    "the Keye image processor."
                )

        vc = self.config.vision_config
        enc = vc.neuron_config
        block_sizes = enc.get_attention_block_sizes()
        buckets_by_size = enc.get_buckets_by_block_size()

        # The images of one step can need more attention blocks than one
        # bucket holds. Encode each run of images in its own call, before any
        # cache block is allocated.
        tokens_per_image = [t * h * w for t, h, w in grid_rows]
        runs = split_items_for_bucket(
            [[n] for n in tokens_per_image],
            block_sizes,
            enc.num_encoder_input_buckets,
            dp_size=enc.dp_size,
            buckets_by_size=buckets_by_size,
        )
        if len(runs) > 1:
            row_ends = list(itertools.accumulate(tokens_per_image))
            logger.info(
                "[embed_multimodal] %d images do not fit one bucket together. "
                "Encode them in %d runs.",
                len(grid_rows),
                len(runs),
            )
            for run in runs:
                first, last = run[0], run[-1]
                start = row_ends[first - 1] if first > 0 else 0
                self.embed_multimodal(
                    pixel_values=pixel_values[start : row_ends[last]],
                    image_grid_thw=image_grid_thw[first : last + 1],
                    encoder_cache=encoder_cache,
                    mm_hashes=mm_hashes[first : last + 1],
                )
            return

        t_start = time.perf_counter()
        # FFD packing and the bucket. This raises before any allocation when
        # no bucket holds the images.
        _bucket, assignment = pack_vision_run(
            tokens_per_image,
            block_sizes,
            enc.num_encoder_input_buckets,
            dp_size=enc.dp_size,
            buckets_by_size=buckets_by_size,
        )

        # <-- MODEL-SPECIFIC: raster-order patches -> window-order rows.
        flat = pixel_values.reshape(pixel_values.shape[0], -1).to(torch.bfloat16)
        if flat.shape[0] != sum(tokens_per_image) or flat.shape[1] != vc.patch_dim:
            raise ValueError(
                f"pixel_values has shape {tuple(pixel_values.shape)}, but the grid "
                f"gives {sum(tokens_per_image)} patches of {vc.patch_dim} values. "
                "Supply the pixels of the Keye image processor."
            )
        merge = vc.spatial_merge_size
        pixel_sources = [
            raster_to_window(rows, t, h, w, merge)
            for rows, (t, h, w) in zip(flat.split(tokens_per_image), grid_rows)
        ]

        # Allocate the cache blocks of each image. An image fills its blocks
        # densely. The plugin finds the encoder-cache layout hooks of a model
        # through its own registry, which does not hold contrib models, so a
        # cache block has encoder_attention_block_size rows (merge factor 1).
        # Those blocks can hold more rows than an image has, and the tail of
        # the last block of an image stays unused. EncoderCacheBlocks records
        # the real rows of each block, and the readers skip the tail.
        cache_block_size = encoder_cache.block_size
        merged_per_image = [n // merge**2 for n in tokens_per_image]
        per_image_blocks = [
            encoder_cache.allocate(
                mm_hash,
                encoder_cache.dense_tokens_per_block(merged, cache_block_size),
            )
            for mm_hash, merged in zip(mm_hashes, merged_per_image)
        ]

        grid = torch.tensor(grid_rows, dtype=torch.int64)
        cos, sin = compute_rotary_pos_emb(grid, vc.head_dim, merge, theta=vc.rope_theta)
        pos_idx, pos_weight = keye_position_indices_and_weights(
            grid, vc.num_grid_per_side, merge
        )
        bound_min, bound_max = compute_block_bounds(tokens_per_image, assignment, grid)

        buffers = self._vision_pack_buffers[assignment.block_size]
        packed_pixels = _pack(buffers["pixels"], pixel_sources, assignment)
        packed_cos = _pack(
            buffers["cos"], list(cos.split(tokens_per_image)), assignment
        )
        packed_sin = _pack(
            buffers["sin"], list(sin.split(tokens_per_image)), assignment
        )
        # The encoder takes idx and weight channels first: [4, num_blocks, block_size].
        packed_idx = (
            _pack(buffers["idx"], list(pos_idx.T.split(tokens_per_image)), assignment)
            .permute(2, 0, 1)
            .contiguous()
        )
        packed_weight = (
            _pack(
                buffers["weight"],
                list(pos_weight.T.split(tokens_per_image)),
                assignment,
            )
            .permute(2, 0, 1)
            .contiguous()
        )
        write_indices = compute_cache_scatter_indices(
            tokens_per_image,
            assignment,
            per_image_blocks,
            merge,
            cache_block_size,
            encoder_cache.scratch_block_id,
        )
        t_preprocess = time.perf_counter()

        # Keep the copies blocking: the next call reuses the CPU buffers. Scope
        # the "encoder" compiler arguments, so the graph hashes to the same
        # arguments as the warmup.
        with record_function_or_nullcontext("embed_multimodal: device_execution"):
            device = next(self.visual.parameters()).device
            with self._scoped_compiler_args("encoder"):
                self.visual(
                    packed_pixels.to(device),
                    packed_idx.to(device),
                    packed_weight.to(device),
                    packed_cos.to(device),
                    packed_sin.to(device),
                    bound_min.to(device),
                    bound_max.to(device),
                    encoder_cache.buffer,
                    write_indices.to(device),
                )
        logger.debug(
            "[embed_multimodal] %d images, %d patches, block_size=%d, "
            "num_blocks=%d: cpu_preprocess=%.1fms, device_exec=%.1fms",
            len(grid_rows),
            sum(tokens_per_image),
            assignment.block_size,
            assignment.num_blocks,
            (t_preprocess - t_start) * 1000,
            (time.perf_counter() - t_preprocess) * 1000,
        )

    def get_encoder(self) -> nn.Module | None:
        """Return the vision tower. None on a language-only pool."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Return shape-only inputs of the vision encoder for one bucket.

        The runner adds ``encoder_cache_buffer``. The dtypes are those of
        ``embed_multimodal``: FP32 position weights and RoPE tables.
        """
        vc = self.config.vision_config
        block_size = encoder_neuron_config.encoder_attention_block_size
        num_blocks = compiled_block_count(
            bucket, block_size, encoder_neuron_config.dp_size
        )
        merged_bs = block_size // vc.spatial_merge_size**2

        def zeros(*shape, dtype):
            return torch.zeros(*shape, dtype=dtype, device=device)

        return {
            "pixel_values": zeros(
                num_blocks, block_size, vc.patch_dim, dtype=torch.bfloat16
            ),
            "pos_emb_idx": zeros(4, num_blocks, block_size, dtype=torch.int32),
            "pos_emb_weight": zeros(4, num_blocks, block_size, dtype=torch.float32),
            "cos": zeros(num_blocks, block_size, vc.head_dim, dtype=torch.float32),
            "sin": zeros(num_blocks, block_size, vc.head_dim, dtype=torch.float32),
            "bound_min": zeros(num_blocks, block_size, 1, dtype=torch.int32),
            "bound_max": zeros(num_blocks, block_size, 1, dtype=torch.int32),
            "write_indices": zeros(num_blocks * merged_bs, dtype=torch.int64),
        }

    # ── KV cache ────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the per-rank KV head count <<<

    def get_kv_spec(self) -> KVSpec:
        if self.language_model is None:
            return KVSpec(layers=[])
        return KVSpec(
            layers=[
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
                for i, layer in enumerate(self.language_model.layers)
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        if self.language_model is None:
            return
        for i, layer in enumerate(self.language_model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise KeyError(f"The KV cache of layer {name} is not initialized.")
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]

    # ── Weight loading ──────────────────────────────────────────────────

    @staticmethod
    def build_text_weight_mappings(
        num_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Return the text parameter name to checkpoint key mappings.

        Example:
            >>> m = KeyeVL1_5ForConditionalGeneration.build_text_weight_mappings(36, False)
            >>> m["lm_head.weight"]
            'lm_head.weight'
        """
        p = HF_TEXT_PREFIX
        mappings: dict[str, str | list[str]] = {}
        for i in range(num_layers):
            hf = f"{p}.layers.{i}"
            ours = f"language_model.layers.{i}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.{x}_proj.weight" for x in "qkv"
            ]
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{hf}.self_attn.o_proj.weight"
            )
            mappings[f"{ours}.self_attn.q_layernorm.weight"] = (
                f"{hf}.self_attn.q_norm.weight"
            )
            mappings[f"{ours}.self_attn.k_layernorm.weight"] = (
                f"{hf}.self_attn.k_norm.weight"
            )
            for norm in ("input_layernorm", "post_attention_layernorm"):
                mappings[f"{ours}.{norm}.weight"] = f"{hf}.{norm}.weight"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{ours}.mlp.{proj}_weight"] = f"{hf}.mlp.{proj}.weight"
        mappings["language_model.embed_tokens.weight"] = f"{p}.embed_tokens.weight"
        mappings["language_model.norm.weight"] = f"{p}.norm.weight"
        mappings["lm_head.weight"] = (
            f"{p}.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight"
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text and vision weights of this rank.

        >>> PARALLELISM: the weight loaders shard each tensor for its rank <<<
        The vision weights follow the vision TP group.
        """
        if not self.mm_encoder_only:
            mappings = self.build_text_weight_mappings(
                len(self.language_model.layers), self.text_config.tie_word_embeddings
            )
            checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
            result = checkpoint.load_sharded_pipelined(
                self.rank, self.world_size, self, mappings, device, strict=False
            )
            # The vision parameters load below, from the vision TP group.
            missing = [k for k in result.missing_keys if not k.startswith("visual.")]
            if missing:
                raise RuntimeError(
                    f"The checkpoint has no tensors for {missing[:4]}. Supply the "
                    "Keye-VL-1.5 checkpoint."
                )
            state_dict = result.state_dict
            target_dtype = self.text_config.torch_dtype
            for name, tensor in state_dict.items():
                if tensor.dtype != target_dtype:
                    state_dict[name] = tensor.to(target_dtype)
            self.load_state_dict(state_dict, strict=False, assign=True)

        if not self.mm_language_model_only:
            self.visual.load_weights(checkpoint_path, device="cpu")
