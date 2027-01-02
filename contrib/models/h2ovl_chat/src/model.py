# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
H2OVL-Mississippi Model
=======================

Vision-language model: InternViT-300M vision encoder, MLP projector, and a
Mistral-style text decoder (GQA, RoPE, SwiGLU, RMSNorm, untied LM head).

The structure follows the HuggingFace remote code of
``h2oai/h2ovl-mississippi-2b`` (``H2OVLChatModel``). The model writes the image
tokens into the on-device encoder cache. The text backbone merges them at the
``<IMG_CONTEXT>`` positions of the prompt.

Text decoder notes:
- The checkpoint head_dim is 80. The model pads each head to 128 with the
  split-half layout of ``weight_loaders.pad_head_dim``. The softmax scale stays
  ``80 ** -0.5``. The RoPE tables hold 40 real frequencies and 24 pad slots
  (cos 1, sin 0) in each half.
- The vocab (32010) does not divide by 16. The LM head pads each vocab shard
  to a multiple of 128 columns (2048 at TP 16) and sets the logits of the pad
  columns to the lowest value of the dtype. The gathered logits keep the 32010
  real columns.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.utils import record_function_or_nullcontext

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from vllm_neuron.model.interfaces import SupportsEncoderWarmup
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    build_per_head_block_table,
    build_per_head_slot_mapping,
    paged_slot_indices,
)
from vllm_neuron.model.neuron_config import (
    EncoderNeuronConfig,
    NeuronConfig,
    compiled_block_count,
)
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import PADDED_HEAD_DIM, H2OVLChatConfig, H2OVLTextConfig
from .mlp_fp32_out import mlp_fp32_out
from .vision_encoder import H2OVLVisionModel, unfold_pixel_values
from .weight_loaders import padded_o_proj_weight_loader, padded_qkv_weight_loader

# HF checkpoint prefix of the text decoder (MistralForCausalLM in the remote code)
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"

# Column alignment of each LM head vocab shard
_VOCAB_SHARD_ALIGN = 128


def _round_up(value: int, multiple: int) -> int:
    """Round ``value`` up to a multiple of ``multiple``.

    Example:
        >>> _round_up(2001, 128)
        2048
    """
    return -(-value // multiple) * multiple


# ---------------------------------------------------------------------------
# Section 1: RMSNorm
# ---------------------------------------------------------------------------


class H2OVLRMSNorm(nn.Module):
    """Mistral RMSNorm. The model computes it in float32."""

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


# ---------------------------------------------------------------------------
# Section 2: RoPE for the padded head
# ---------------------------------------------------------------------------


def padded_rope_half(
    positions: torch.Tensor,
    head_dim: int,
    padded_head_dim: int,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the half cos/sin tables ``[T, padded_head_dim // 2]``.

    Slot ``j < head_dim // 2`` holds the real frequency ``j`` of a head_dim of
    ``head_dim``. Each pad slot has angle 0 (cos 1, sin 0). The full table is
    ``cat(half, half)``. This matches the split-half pad layout of
    ``pad_head_dim``.

    Example:
        >>> cos, sin = padded_rope_half(torch.arange(4), 80, 128, 10000.0)
        >>> cos.shape
        torch.Size([4, 64])
    """
    half = head_dim // 2
    padded_half = padded_head_dim // 2
    inv_freq = 1.0 / (
        rope_theta
        ** (
            torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device)
            / head_dim
        )
    )
    inv_freq = F.pad(inv_freq, (0, padded_half - half))
    freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    return freqs.cos(), freqs.sin()


class H2OVLRotaryEmbedding(nn.Module):
    """Standard (non-scaled) RoPE on the padded head layout."""

    def __init__(self, config: H2OVLTextConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta

    def forward(
        self, positions: torch.Tensor, dtype: torch.dtype = torch.bfloat16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = padded_rope_half(
            positions, self.head_dim, PADDED_HEAD_DIM, self.rope_theta
        )
        return cos.to(dtype), sin.to(dtype)


# ---------------------------------------------------------------------------
# Section 3: Attention
# ---------------------------------------------------------------------------


class H2OVLTextAttention(nn.Module):
    """GQA attention with a padded head (80 -> 128). No bias, no QK-norm.

    Parallelism:
    - Q/K/V heads sharded across TP ranks. KV heads replicated when fewer
      than the TP size.
    - Prefill: SP all-gather -> compute -> reduce-scatter.
    - Decode: fused megakernel, then a TP all-reduce.
    """

    def __init__(self, config: H2OVLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.real_head_dim = config.head_dim
        # <-- MODEL-SPECIFIC: the kernels run on the padded head
        self.head_dim = PADDED_HEAD_DIM
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        # <-- MODEL-SPECIFIC: the scale uses the real head_dim
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Head sharding calculation <<<
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads {self.num_attention_heads} does not divide "
                f"by tp_size {self.world_size}. Use a tp_size that divides it."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            if self.world_size % self.num_key_value_heads != 0:
                raise ValueError(
                    f"tp_size {self.world_size} does not divide by "
                    f"num_key_value_heads {self.num_key_value_heads}. "
                    "Use a tp_size that is a multiple of it."
                )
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
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        self.k_cache = None
        self.v_cache = None

        # >>> PARALLELISM: Weight loaders shard heads and pad each head <<<
        set_weight_loader(
            self.qkv_proj_weight,
            padded_qkv_weight_loader(
                self.num_attention_heads_per_rank,
                self.num_key_value_heads_per_rank,
                self.num_kv_replicas,
                self.real_head_dim,
                self.head_dim,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            padded_o_proj_weight_loader(
                self.num_attention_heads_per_rank, self.real_head_dim, self.head_dim
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: QKV proj with fused RoPE -> KV write -> attention -> O proj."""
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        cos, sin = position_embeddings
        cos_cache = torch.cat((cos, cos), dim=-1).unsqueeze(0)
        sin_cache = torch.cat((sin, sin), dim=-1).unsqueeze(0)

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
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

        # KV cache update
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = self.num_key_value_heads_per_rank
        head_indices_for_put = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (
            block_indices.repeat(nkh),
            head_indices_for_put,
            position_indices.repeat(nkh),
        )
        self.k_cache.index_put_(index, k.reshape(-1, self.head_dim))
        self.v_cache.index_put_(index, v.reshape(-1, self.head_dim))

        # Segmented prefill reads prior KV from the paged cache. A one-shot
        # prefill attends over the current tokens only.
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

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Decode: fused megakernel (QKV + RoPE + attention + O proj)."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        nkh = self.num_key_value_heads_per_rank
        X = hidden_states.view(B, S_decode, hidden)

        # [T, Hd/2] -> [Hd/2, B, S] for the kernel
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)
        sin_kernel = (
            sin[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)
        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        # The NKI kernel needs the per-head table and the per-head slots for
        # GQA (nkh > 1). The torch fallback reads the 4D cache with the shared
        # 2D table and the flat slots, so give it those when no kernel can run.
        if nkh > 1 and not can_run_kernel(X):
            active_blocks_table = block_table
            kv_cache_update_idx = slot_mapping.view(B, S_decode)
        else:
            active_blocks_table = build_per_head_block_table(block_table, nkh)
            kv_cache_update_idx = build_per_head_slot_mapping(
                slot_mapping, block_size, nkh, B
            )

        output = NF.attention_decode(
            X=X,
            W_qkv=self.qkv_proj_weight,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=self.o_proj_weight,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: TP all-reduce after megakernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# ---------------------------------------------------------------------------
# Section 4: MLP
# ---------------------------------------------------------------------------


class H2OVLTextMLP(nn.Module):
    """Dense SwiGLU MLP with TP intermediate sharding. No bias."""

    def __init__(self, config: H2OVLTextConfig):
        super().__init__()
        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size {config.intermediate_size} does not divide by "
                f"tp_size {self.world_size}. Use a tp_size that divides it."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        dtype = config.torch_dtype
        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, config.hidden_size, dtype=dtype
            )
        )

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # >>> PARALLELISM: All-gather from SP for full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: keep the partial down projection of each rank in
        # fp32. A bf16 partial adds one rounding on each rank, and the bf16 sum
        # adds more. At TP 16 this error is larger than the error of the bf16
        # reference. mlp_fp32_out uses the CTE kernel for the fp32 output in
        # prefill and decode, and returns T rows for any token count.
        dtype = hidden_states.dtype
        if self.world_size > 1:
            output = mlp_fp32_out(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
            )
        else:
            output = NF.mlp(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
            )

        # >>> PARALLELISM: Combine TP shards <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
            output = output.to(dtype)
        return output


# ---------------------------------------------------------------------------
# Section 5: Decoder layer and backbone
# ---------------------------------------------------------------------------


class H2OVLTextDecoderLayer(nn.Module):
    """Pre-norm decoder layer: RMSNorm -> attention -> RMSNorm -> MLP."""

    def __init__(self, config: H2OVLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = H2OVLRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = H2OVLRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = H2OVLTextAttention(config, layer_idx)
        self.mlp = H2OVLTextMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        is_prefill = (
            attn_metadata[layer_name]["max_query_len"]
            > attn_metadata[layer_name]["decode_token_threshold"]
        )

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states, positions, position_embeddings, attn_metadata
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=is_prefill)
        return residual + hidden_states


class H2OVLTextModel(nn.Module):
    """Text backbone: vocab-sharded embedding -> image merge -> layers -> norm."""

    def __init__(self, config: H2OVLTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding. Its own loader pads the
        # last shard when vocab_size does not divide by tp_size. <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                H2OVLTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = H2OVLRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = H2OVLRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        is_prefill = (
            attn_metadata[first_layer_name]["max_query_len"]
            > attn_metadata[first_layer_name]["decode_token_threshold"]
        )

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # Image token merge (prefill only). The model has no deepstack levels,
        # so the second result is None.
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

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather to rebuild the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# ---------------------------------------------------------------------------
# Section 6: Encoder runs and encoder cache rows
# ---------------------------------------------------------------------------


def select_encoder_tiles(
    num_tiles: int, encoder_neuron_config: EncoderNeuronConfig
) -> int:
    """Return the tile count of the smallest encoder bucket that holds the tiles.

    Adapted from ``select_vision_bucket`` in
    ``vllm_neuron/model/qwen3_vl/utils/vision_block_packing.py``. One encoder
    attention block holds one tile, and the graph pads its block count to a
    multiple of the encoder DP degree (``compiled_block_count``).

    Raises:
        ValueError: No bucket holds the tiles.

    Example:
        >>> # buckets [16384], block 1024, DP 4: 5 tiles run in the 16-tile graph.
        >>> # select_encoder_tiles(5, encoder_neuron_config) -> 16
    """
    block_size = encoder_neuron_config.encoder_attention_block_size
    needed = num_tiles * block_size
    buckets = sorted(encoder_neuron_config.num_encoder_input_buckets or [])
    for bucket in buckets:
        if bucket >= needed:
            return compiled_block_count(
                bucket, block_size, encoder_neuron_config.dp_size
            )
    raise ValueError(
        f"The images have {num_tiles} tiles ({needed} patches), more than the "
        f"largest encoder bucket ({buckets[-1] if buckets else None}). Add a "
        "larger encoder bucket, or reduce max_dynamic_patch."
    )


def encoder_runs(tiles_per_image: list[int], max_tiles: int) -> list[list[int]]:
    """Split images, in order, into encoder runs of at most ``max_tiles`` tiles.

    Args:
        tiles_per_image: The tile count of each image.
        max_tiles: The tiles of the largest encoder bucket.

    Returns:
        The image indices of each run.

    Raises:
        ValueError: An image has more tiles than the largest bucket.

    Example:
        >>> encoder_runs([5, 7, 5], 16)
        [[0, 1], [2]]
    """
    runs: list[list[int]] = []
    run_tiles = 0
    for index, tiles in enumerate(tiles_per_image):
        if tiles > max_tiles:
            raise ValueError(
                f"An image has {tiles} tiles. The largest encoder bucket holds "
                f"{max_tiles}. Add a larger encoder bucket, or reduce "
                "max_dynamic_patch."
            )
        if runs and run_tiles + tiles <= max_tiles:
            runs[-1].append(index)
            run_tiles += tiles
        else:
            runs.append([index])
            run_tiles = tiles
    return runs


def image_cache_rows(cache, mm_hash: str, image_tokens: int) -> torch.Tensor:
    """Allocate the encoder cache blocks of one image and return its rows.

    The image fills ``ceil(image_tokens / block_size)`` blocks densely, in
    token order. The last block can be partial: ``allocate`` records the real
    row count of each block, and the model runner reads only those rows. This
    holds for any cache block size, for example the 1024-row blocks that the
    runner gives a contrib model and the 256-row blocks of one tile each.

    Args:
        cache: The ``EncoderCacheBlocks`` of the runner.
        mm_hash: The hash of the image.
        image_tokens: The image tokens of the image (256 for each tile).

    Returns:
        ``[image_tokens]`` int64 flat rows (``block_id * block_size + offset``).

    Example:
        >>> # block_size 1024, 5 tiles: rows 0..1023 of one block, then rows
        >>> # 0..255 of a second block.
        >>> # image_cache_rows(cache, "h", 1280)
    """
    block_size = cache.block_size
    tokens_per_block = cache.dense_tokens_per_block(image_tokens, block_size)
    block_ids = cache.allocate(mm_hash, tokens_per_block)
    token = torch.arange(image_tokens, dtype=torch.int64)
    block = torch.as_tensor(block_ids, dtype=torch.int64)[token // block_size]
    return block * block_size + token % block_size


# ---------------------------------------------------------------------------
# Section 7: Top-level model
# ---------------------------------------------------------------------------


class H2OVLChatModel(nn.Module, SupportsEncoderWarmup):
    """H2OVL-Mississippi: vision encoder + projector + text decoder + LM head."""

    def __init__(self, config: H2OVLChatConfig):
        super().__init__()
        self.config = config
        self.text_config = config.text_config

        self.visual = H2OVLVisionModel(config, dtype=torch.bfloat16)
        self.language_model = H2OVLTextModel(config.text_config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # <-- MODEL-SPECIFIC: pad the vocab to a multiple of the TP degree.
        # Also pad each shard to a multiple of _VOCAB_SHARD_ALIGN columns. At
        # TP 16 the unaligned shard has 2001 columns (4002 bytes in BF16); the
        # aligned shard has 2048. The pad columns are masked to the lowest
        # value, and the gathered logits keep the real columns only.
        self.vocab_size = config.text_config.vocab_size
        self.vocab_size_per_rank = _round_up(
            math.ceil(self.vocab_size / self.world_size), _VOCAB_SHARD_ALIGN
        )
        self.padded_vocab_size = self.vocab_size_per_rank * self.world_size

        # >>> PARALLELISM: Column-parallel LM head (local logits) <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.text_config.hidden_size,
            self.padded_vocab_size,
            bias=False,
            dtype=config.text_config.torch_dtype,
            gather_output=False,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
                pad_shard=True,
            ),
        )
        self.sampler = (
            Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )
            if self.on_device_sampling_config is not None
            else None
        )

    # ── Compiler arguments ──────────────────────────────────────────────

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc compiler arguments.

        Compile the encoder graph at ``-O3``. Prefill and decode keep the base
        level. An explicit ``--optimization-level`` wins, and the runner then
        does not call this policy.

        Example:
            >>> model.compiler_args_for("decode", None, ["-O2"])
            ['-O2']
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type == "encoder":
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Scope the resolved compiler arguments of a graph for an in-process compile."""
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ── Forward ─────────────────────────────────────────────────────────

    def _mask_pad_vocab(self, logits: torch.Tensor) -> torch.Tensor:
        """Set the logits of the pad vocab columns on this rank to the lowest value."""
        if self.padded_vocab_size == self.vocab_size:
            return logits
        cols = (
            torch.arange(
                self.vocab_size_per_rank, device=logits.device, dtype=torch.int64
            )
            + self.tp_group.rank_in_group_tensor.to(torch.int64)
            * self.vocab_size_per_rank
        )
        return torch.where(
            (cols >= self.vocab_size).unsqueeze(0),
            torch.finfo(logits.dtype).min,
            logits,
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        rotary_position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # <-- MODEL-SPECIFIC: 1D RoPE. The runner gives rotary_position_ids
        # only to an M-RoPE model, so this model ignores the argument.
        del rotary_position_ids
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        is_prefill = (
            attn_metadata[first_layer_name]["max_query_len"]
            > attn_metadata[first_layer_name]["decode_token_threshold"]
        )
        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill length {T} is not valid for sequence parallelism. "
                f"Use a prefill bucket that is larger than and divisible by "
                f"tp_size {self.world_size}."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self._mask_pad_vocab(self.lm_head(hidden_states_for_logits))

        # >>> PARALLELISM: Gather sharded logits. Drop the pad vocab columns. <<<
        gathered_logits = None
        if self._gather_logits or self.on_device_sampling_config is None:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)[
                :, : self.vocab_size
            ]

        if self.on_device_sampling_config is None:
            return gathered_logits

        # The grammar mask covers the real vocab. Pad it to the padded vocab, so
        # that each rank can take its shard.
        if logit_mask is not None and logit_mask.shape[-1] == self.vocab_size:
            logit_mask = F.pad(
                logit_mask, (0, self.padded_vocab_size - self.vocab_size), value=False
            )

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, (gathered_logits if self._gather_logits else None)

    # ── Vision encoder ──────────────────────────────────────────────────

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the vision tower that the encoder warmup compiles."""
        return self.visual

    def _bounds(
        self, num_tiles: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the key bounds: every row attends to the tile's CLS + patches."""
        seq = self.visual.tile_seq_len
        real = self.config.vision_config.num_patches + 1
        bound_min = torch.zeros(num_tiles, seq, 1, dtype=torch.int32, device=device)
        bound_max = torch.full(
            (num_tiles, seq, 1), real, dtype=torch.int32, device=device
        )
        return bound_min, bound_max

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Build shape-only inputs for the vision encoder forward.

        The runner adds ``encoder_cache_buffer``.
        """
        vc = self.config.vision_config
        num_tiles = compiled_block_count(
            bucket,
            encoder_neuron_config.encoder_attention_block_size,
            encoder_neuron_config.dp_size,
        )
        bound_min, bound_max = self._bounds(num_tiles, device)
        return {
            "pixel_values": torch.zeros(
                num_tiles,
                vc.num_patches,
                vc.patch_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            "bound_min": bound_min,
            "bound_max": bound_max,
            "write_indices": torch.zeros(
                num_tiles * self.config.num_image_token,
                dtype=torch.int64,
                device=device,
            ),
        }

    def embed_multimodal(
        self,
        pixel_values_flat: torch.Tensor | list[torch.Tensor] | None = None,
        image_num_patches: torch.Tensor | list[int] | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        image_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """Encode the image tiles and write them into the on-device encoder cache.

        Args:
            pixel_values_flat: ``[total_tiles, 3, 448, 448]`` for all images.
            image_num_patches: Tile count of each image.
            encoder_cache: The EncoderCacheBlocks instance (buffer, allocate,
                scratch_block_id).
            mm_hashes: The mm_hash of each image, in item order.
            image_embeds: Precomputed embeddings. Not supported.
            **kwargs: Other processor fields (for example ``image_token_id``).
                The runner places only the ``<IMG_CONTEXT>`` rows, so the model
                does not read them.
        """
        if image_embeds is not None:
            raise ValueError(
                "Precomputed image_embeds are not supported. "
                "Send the image pixels instead."
            )
        if pixel_values_flat is None or image_num_patches is None:
            raise ValueError(
                "embed_multimodal needs pixel_values_flat and image_num_patches. "
                "Send an image input."
            )
        if isinstance(pixel_values_flat, (list, tuple)):
            pixel_values_flat = torch.cat(list(pixel_values_flat), dim=0)
        tiles_per_image = [
            int(n) for n in torch.as_tensor(image_num_patches).flatten().tolist()
        ]

        total_tiles = sum(tiles_per_image)
        if pixel_values_flat.shape[0] != total_tiles:
            raise ValueError(
                f"pixel_values_flat has {pixel_values_flat.shape[0]} tiles, but "
                f"image_num_patches gives {total_tiles}. Check the processor output."
            )
        if mm_hashes is None or len(mm_hashes) != len(tiles_per_image):
            raise ValueError(
                f"mm_hashes has {0 if mm_hashes is None else len(mm_hashes)} "
                f"entries for {len(tiles_per_image)} images. Send one hash for "
                "each image."
            )

        # The model runner can give several images in one call. Split them
        # into encoder runs that each fit the largest bucket. Check every image
        # before the first allocation, so a rejected image leaves no orphan
        # blocks.
        encoder_neuron_config = self.config.vision_config.neuron_config
        max_tiles = (
            max(encoder_neuron_config.num_encoder_input_buckets or [0])
            // encoder_neuron_config.encoder_attention_block_size
        )
        groups = encoder_runs(tiles_per_image, max_tiles)
        starts = [0]
        for tiles in tiles_per_image:
            starts.append(starts[-1] + tiles)
        for group in groups:
            first, last = group[0], group[-1]
            self._encode_images(
                pixel_values_flat[starts[first] : starts[last + 1]],
                [tiles_per_image[i] for i in group],
                [mm_hashes[i] for i in group],
                encoder_cache,
            )

    def _encode_images(
        self,
        pixel_values_flat: torch.Tensor,
        tiles_per_image: list[int],
        mm_hashes: list[str],
        cache,
    ) -> None:
        """Run the encoder once for images that fit one bucket together."""
        vc = self.config.vision_config
        tokens_per_tile = self.config.num_image_token
        num_tiles = sum(tiles_per_image)
        bucket_tiles = select_encoder_tiles(num_tiles, vc.neuron_config)

        # 1. Allocate the cache blocks of each image and build the flat cache
        #    row of each output token. An image fills its blocks densely, and
        #    the tail of its last block stays unused (the runner reads only
        #    the real rows of each block). Pad tiles write the scratch block.
        write_rows = [
            image_cache_rows(cache, mm_hash, tiles * tokens_per_tile)
            for mm_hash, tiles in zip(mm_hashes, tiles_per_image)
        ]
        pad_rows = (bucket_tiles - num_tiles) * tokens_per_tile
        if pad_rows > 0:
            write_rows.append(
                cache.scratch_block_id * cache.block_size
                + torch.arange(pad_rows, dtype=torch.int64) % cache.block_size
            )
        write_indices = torch.cat(write_rows)

        # 2. Unfold the tiles into patches and pad to the bucket tile count.
        patches = unfold_pixel_values(
            pixel_values_flat.to(torch.bfloat16), vc.patch_size
        )
        if bucket_tiles > num_tiles:
            patches = F.pad(patches, (0, 0, 0, 0, 0, bucket_tiles - num_tiles))

        # 3. Run the encoder graph. Scope the "encoder" compiler arguments, so
        #    the graph hashes to the same arguments as the warmup.
        with record_function_or_nullcontext("embed_multimodal: device_execution"):
            device = next(self.visual.parameters()).device
            bound_min, bound_max = self._bounds(bucket_tiles, device)
            with self._scoped_compiler_args("encoder"):
                self.visual(
                    patches.to(device),
                    bound_min,
                    bound_max,
                    cache.buffer,
                    write_indices.to(device),
                )

    # ── Construction ────────────────────────────────────────────────────

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> "H2OVLChatModel":
        config = H2OVLChatConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ── KV cache ────────────────────────────────────────────────────────
    # >>> PARALLELISM: KV spec uses per-rank head counts (TP-sharded) <<<

    def get_kv_spec(self) -> KVSpec:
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Allocate the KV cache before the model binds it."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight loading ──────────────────────────────────────────────────

    @staticmethod
    def build_text_weight_mappings(
        num_layers: int, tie_word_embeddings: bool = False
    ) -> dict[str, str | list[str]]:
        """Map each text parameter name to its checkpoint key (or keys)."""
        mappings: dict[str, str | list[str]] = {}
        for i in range(num_layers):
            hf = f"{HF_TEXT_PREFIX}.layers.{i}"
            ours = f"language_model.layers.{i}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{hf}.self_attn.o_proj.weight"
            )
            mappings[f"{ours}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
            mappings[f"{ours}.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )
            mappings[f"{ours}.mlp.gate_proj_weight"] = f"{hf}.mlp.gate_proj.weight"
            mappings[f"{ours}.mlp.up_proj_weight"] = f"{hf}.mlp.up_proj.weight"
            mappings[f"{ours}.mlp.down_proj_weight"] = f"{hf}.mlp.down_proj.weight"
        mappings["language_model.embed_tokens.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        )
        mappings["language_model.norm.weight"] = f"{HF_TEXT_PREFIX}.norm.weight"
        mappings["lm_head.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
            if tie_word_embeddings
            else HF_LM_HEAD_KEY
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text and vision weights from the HF checkpoint.

        The text tower uses the text TP group. The vision tower uses the
        encoder TP group.
        """
        mappings = self.build_text_weight_mappings(
            len(self.language_model.layers), self.text_config.tie_word_embeddings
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

        missing = sorted(set(mappings) - set(rank_sharded))
        if missing:
            raise RuntimeError(
                f"The checkpoint did not give {len(missing)} text parameters, "
                f"for example {missing[:4]}. Use the h2ovl-mississippi checkpoint."
            )

        target_dtype = self.text_config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

        self.visual.load_weights(checkpoint_path, device="cpu", cpu_mode=True)
