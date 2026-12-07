# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Skywork-R1V Multimodal Model (BF16)
===================================

Qwen2 text decoder plus an InternViT-style vision encoder. The text decoder
is dense GQA with a bias on the Q, K and V projections, SwiGLU MLP and 1D
RoPE. The vision encoder writes its projected tokens into the on-device
encoder cache. The text prefill graph merges these rows at the IMG_CONTEXT
positions.

The computation follows the HF ``SkyworkR1VChatModel``
(``modeling_skywork_chat.py`` of the checkpoint) and the transformers
``Qwen2ForCausalLM`` that it builds from ``llm_config``.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep as-is.
  # <-- MODEL-SPECIFIC: ...    Skywork-R1V specific.
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn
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
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import SkyworkR1VConfig, SkyworkR1VTextConfig
from .vision_encoder import SkyworkR1VVisionModel
from .weight_loaders import text_qkv_bias_loader

logger = logging.getLogger(__name__)

# HF checkpoint prefixes of the text model.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD = "language_model.lm_head.weight"

# The encoder takes one 448x448 tile in each attention block. The block size
# is the patch count of one tile (32 * 32).
REQUIRED_ENCODER_ATTENTION_BLOCK_SIZE = 1024


# ---------------------------------------------------------------------------
# Section 1: RMSNorm and RoPE
# ---------------------------------------------------------------------------


class SkyworkR1VTextRMSNorm(nn.Module):
    """Qwen2 RMSNorm: normalize in fp32, multiply by the weight, then cast."""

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


class SkyworkR1VTextRotaryEmbedding(nn.Module):
    """Default 1D RoPE (rotate-half convention) of Qwen2.

    Returns ``(cos, sin)``, each ``[T, head_dim / 2]``.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: SkyworkR1VTextConfig):
        super().__init__()
        if config.rope_scaling:
            rope_type = config.rope_scaling.get(
                "rope_type", config.rope_scaling.get("type")
            )
            if rope_type not in (None, "default"):
                raise ValueError(
                    f"RoPE scaling type {rope_type!r} is not supported for "
                    "Skywork-R1V. Remove rope_scaling from the config."
                )
        dim = config.head_dim
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, positions: torch.Tensor, dtype: torch.dtype = torch.bfloat16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.reshape(-1, 1).float() * self.inv_freq[None, :].float()
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


# ---------------------------------------------------------------------------
# Section 2: Attention
# ---------------------------------------------------------------------------
# GQA with a bias on Q, K and V. 40 Q heads and 8 KV heads. No QK norm, no
# sliding window. Prefill uses NF.qkv_proj with fused RoPE and bias, then
# flash attention (or segmented attention). Decode uses the fused
# attention_decode megakernel with the QKV bias.


class SkyworkR1VTextAttention(nn.Module):
    """GQA attention with a QKV bias.

    Parallelism:
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size
    - Prefill: SP all-gather -> compute -> reduce-scatter
    - Decode: fused megakernel -> TP all-reduce
    """

    def __init__(self, config: SkyworkR1VTextConfig, layer_idx: int):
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

        # >>> PARALLELISM: Head sharding calculation <<<
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"The attention head count ({self.num_attention_heads}) does not "
                f"divide by the TP degree ({self.world_size}). Use a TP degree "
                "that divides the head count."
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

        # >>> PARALLELISM: QKV weight shapes for TP <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = q_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: Qwen2 has a bias on Q, K and V.
        self.qkv_bias = nn.Parameter(torch.empty(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: Weight loaders handle TP sharding. <<<"""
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
            self.qkv_bias,
            text_qkv_bias_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """Dispatch to prefill or decode path based on metadata."""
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
        """Prefill: QKV proj + bias + RoPE -> attention -> O proj."""
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: Fused QKV projection + bias + RoPE
        cos, sin = position_embeddings
        cos_cache = torch.cat((cos, cos), dim=-1).unsqueeze(0)
        sin_cache = torch.cat((sin, sin), dim=-1).unsqueeze(0)

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_bias.unsqueeze(0),
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            d_head=self.head_dim,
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

        # Step 2: Update KV cache
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        k_flat = k.reshape(-1, self.head_dim)
        v_flat = v.reshape(-1, self.head_dim)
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

        # Step 3: Attention. A segmented prefill reads the prior KV from the
        # paged cache. A one-shot prefill attends over the current tokens only.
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

        # Step 4: Output projection (no bias)
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight).squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def _decode_cos_sin(
        self,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        B: int,
        S_decode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reshape ``[T, head_dim / 2]`` cos/sin to the kernel ``[half_d, B, S]``."""
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d]
            .reshape(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_kernel = (
            sin[:, :half_d]
            .reshape(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        return cos_kernel, sin_kernel

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Decode: fused megakernel (QKV + bias + RoPE + attention + O proj)."""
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
        cos_kernel, sin_kernel = self._decode_cos_sin(position_embeddings, B, S_decode)
        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        # The per-head table and slot mapping use the same block numbering
        # (base_block * nkh + h). See the Qwen3-VL decode path.
        active_blocks_table = build_per_head_block_table(block_table, nkh)
        kv_cache_update_idx = build_per_head_slot_mapping(
            slot_mapping, block_size, nkh, B
        )

        output = NF.attention_decode(
            X=X,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_bias.unsqueeze(0),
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
            output = self.tp_group.all_reduce(output)
        return output


# ---------------------------------------------------------------------------
# Section 3: MLP
# ---------------------------------------------------------------------------


class SkyworkR1VTextMLP(nn.Module):
    """Dense SwiGLU MLP: ``down(silu(gate(x)) * up(x))``. No bias.

    Parallelism:
    - gate/up/down projections sharded on intermediate dim across TP
    - Prefill: SP all-gather -> compute -> reduce-scatter
    - Decode: compute -> all-reduce
    """

    def __init__(self, config: SkyworkR1VTextConfig):
        super().__init__()
        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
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
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of MLP weights. <<<"""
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

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # >>> PARALLELISM: All-gather from SP for full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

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
                output = self.tp_group.all_reduce(output)
        return output


# ---------------------------------------------------------------------------
# Section 4: Decoder layer and backbone
# ---------------------------------------------------------------------------


class SkyworkR1VTextDecoderLayer(nn.Module):
    """Pre-norm decoder layer: attention and MLP, each with a residual."""

    def __init__(self, config: SkyworkR1VTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = SkyworkR1VTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = SkyworkR1VTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = SkyworkR1VTextAttention(config, layer_idx=layer_idx)
        self.mlp = SkyworkR1VTextMLP(config)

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
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states
        return hidden_states


class SkyworkR1VTextModel(nn.Module):
    """Qwen2 text backbone with the on-device encoder-cache merge.

    Vocab-sharded embedding -> merge of the image rows (prefill only) ->
    decoder layers -> final RMSNorm. SP: the embedding reduce-scatters during
    prefill. After all layers, an all-gather gives the full sequence.
    """

    def __init__(self, config: SkyworkR1VTextConfig):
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
            [
                SkyworkR1VTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = SkyworkR1VTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = SkyworkR1VTextRotaryEmbedding(config)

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
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # Image merge (prefill only). Skywork-R1V has no deepstack levels, so
        # the second result is None.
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

        # >>> PARALLELISM: SP all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


def max_encoder_tiles(encoder_neuron_config: EncoderNeuronConfig) -> int:
    """Return the tiles that one encoder run holds: the largest bucket."""
    block_size = encoder_neuron_config.encoder_attention_block_size
    buckets = encoder_neuron_config.num_encoder_input_buckets or []
    if not buckets:
        raise ValueError(
            "encoder_neuron_config has no num_encoder_input_buckets. Set "
            "num_encoder_input_buckets to whole tiles of 1024 patches."
        )
    return max(buckets) // block_size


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
        >>> encoder_runs([1, 1, 1], 2)
        [[0, 1], [2]]
    """
    runs: list[list[int]] = []
    run_tiles = 0
    for index, tiles in enumerate(tiles_per_image):
        if tiles > max_tiles:
            raise ValueError(
                f"An image has {tiles} tiles. The largest encoder bucket holds "
                f"{max_tiles}. Decrease max_dynamic_patch, or add a larger "
                "encoder bucket."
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
    runner gives a contrib model (one 256-token tile in each block) and the
    256-row blocks of a merge factor of 4.

    Args:
        cache: The ``EncoderCacheBlocks`` of the runner.
        mm_hash: The hash of the image.
        image_tokens: The projected tokens of the image (256 for each tile).

    Returns:
        ``[image_tokens]`` int64 flat rows (``block_id * block_size + offset``).

    Example:
        >>> # block_size 1024, one tile: one block, rows 0..255 of that block.
        >>> # image_cache_rows(cache, "h", 256) -> block * 1024 + arange(256)
    """
    block_size = cache.block_size
    tokens_per_block = [
        min(block_size, image_tokens - start)
        for start in range(0, image_tokens, block_size)
    ]
    block_ids = cache.allocate(mm_hash, tokens_per_block)
    token = torch.arange(image_tokens, dtype=torch.int64)
    block = torch.as_tensor(block_ids, dtype=torch.int64)[token // block_size]
    return block * block_size + token % block_size


# ---------------------------------------------------------------------------
# Section 5: Top-level multimodal model
# ---------------------------------------------------------------------------


class SkyworkR1VChatModel(nn.Module, SupportsEncoderWarmup):
    """Skywork-R1V multimodal model with the LM head and the sampler.

    The forward signature takes the encoder cache inputs, which the runner
    supplies only for a prefill of a request with an image.
    """

    def __init__(self, config: SkyworkR1VConfig):
        super().__init__()
        self.config = config
        self.text_config = config.text_config

        self.visual = SkyworkR1VVisionModel(config.vision_config, dtype=torch.bfloat16)
        self.language_model = SkyworkR1VTextModel(config.text_config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        self._warn_unsharded_encoder()

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Column-parallel LM head <<<
        if self.text_config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"The vocabulary size ({self.text_config.vocab_size}) does not "
                f"divide by the TP degree ({self.world_size}). Use a TP degree "
                "that divides it."
            )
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

    # ── Compiler arguments ───────────────────────────────────────────────

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc compiler arguments.

        Compile the decode graph and the encoder graph at ``-O3``, as in
        Qwen3-VL. Prefill keeps the base level. An explicit
        ``--optimization-level`` from the caller wins, because the runner then
        does not call this policy.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Scope the resolved compiler arguments of one graph."""
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ── Forward ──────────────────────────────────────────────────────────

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
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) must be larger than and divisible by the "
                f"TP degree ({self.world_size}) for SP. Use a prefill bucket "
                "that meets this condition."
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
        logits = self.lm_head(hidden_states_for_logits)

        # >>> PARALLELISM: Gather sharded logits for logprobs computation <<<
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

    # ── Vision encoder ───────────────────────────────────────────────────

    def _select_encoder_blocks(
        self, num_tiles: int, encoder_neuron_config: EncoderNeuronConfig
    ) -> int:
        """Return the encoder block count of the smallest bucket for the tiles."""
        block_size = encoder_neuron_config.encoder_attention_block_size
        needed = num_tiles * block_size
        buckets = sorted(encoder_neuron_config.num_encoder_input_buckets or [])
        fitting = [b for b in buckets if b >= needed]
        if not fitting:
            raise ValueError(
                f"The request has {num_tiles} image tiles ({needed} patch "
                f"tokens). This is larger than the largest encoder bucket "
                f"({buckets[-1] if buckets else None}). Decrease "
                "max_dynamic_patch, or add a larger encoder bucket."
            )
        dp = encoder_neuron_config.dp_size
        return math.ceil(math.ceil(fitting[0] / block_size) / dp) * dp

    def embed_multimodal(
        self,
        pixel_values_flat: torch.Tensor | None = None,
        image_num_patches: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode the image tiles and write them into the on-device cache.

        Args:
            pixel_values_flat: ``[num_tiles, 3, 448, 448]``. The tiles of all
                images in order.
            image_num_patches: ``[num_images]``. The tile count of each image.
            encoder_cache: EncoderCacheBlocks instance (buffer, allocate,
                scratch_block_id).
            mm_hashes: One mm_hash for each image, in the same order.
            **kwargs: Other processor fields (for example ``image_token_id``).
                The runner places only the IMG_CONTEXT rows, so the model
                does not read them.
        """
        if kwargs.get("image_embeds") is not None:
            raise ValueError(
                "Precomputed image_embeds are not supported for Skywork-R1V on "
                "Neuron. Supply the image pixels."
            )
        if pixel_values_flat is None or image_num_patches is None:
            raise ValueError(
                "embed_multimodal requires pixel_values_flat and image_num_patches."
            )

        cache = encoder_cache
        vc = self.config.vision_config
        encoder_neuron_config = vc.neuron_config

        tiles_per_image = [int(n) for n in torch.as_tensor(image_num_patches).tolist()]
        num_tiles = sum(tiles_per_image)
        if pixel_values_flat.shape[0] != num_tiles:
            raise ValueError(
                f"pixel_values_flat has {pixel_values_flat.shape[0]} tiles, but "
                f"image_num_patches gives {num_tiles}. Supply pixels that agree "
                "with the tile counts."
            )
        if len(mm_hashes) != len(tiles_per_image):
            raise ValueError(
                f"mm_hashes has {len(mm_hashes)} entries for "
                f"{len(tiles_per_image)} images. Supply one hash for each image."
            )

        # The model runner can give several images in one call (for example
        # the images of several requests in one step). Split them into
        # encoder runs that each fit the largest bucket. Check every image
        # before the first allocation, so a rejected image leaves no orphan
        # blocks.
        groups = encoder_runs(tiles_per_image, max_encoder_tiles(encoder_neuron_config))
        starts = [0]
        for tiles in tiles_per_image:
            starts.append(starts[-1] + tiles)
        for group in groups:
            first, last = group[0], group[-1]
            self._encode_images(
                pixel_values_flat[starts[first] : starts[last + 1]],
                [tiles_per_image[i] for i in group],
                [mm_hashes[i] for i in group],
                cache,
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
        num_tiles = sum(tiles_per_image)
        num_blocks = self._select_encoder_blocks(num_tiles, vc.neuron_config)

        # 1. Allocate the cache blocks of each image and build the flat cache
        #    slot of each output row. An image fills its blocks densely, and
        #    the tail of its last block stays unused (the runner reads only
        #    the real rows of each block). Pad tiles map to the scratch block.
        tokens_per_tile = vc.tokens_per_tile
        cache_block_size = cache.block_size
        write_rows: list[torch.Tensor] = []
        for mm_hash, tiles in zip(mm_hashes, tiles_per_image):
            write_rows.append(image_cache_rows(cache, mm_hash, tiles * tokens_per_tile))
        pad_rows = (num_blocks - num_tiles) * tokens_per_tile
        if pad_rows > 0:
            write_rows.append(
                cache.scratch_block_id * cache_block_size
                + torch.arange(pad_rows, dtype=torch.int64) % cache_block_size
            )
        write_indices = torch.cat(write_rows)

        # 2. Pad the tiles to the bucket.
        pixels = pixel_values_flat.to(torch.bfloat16)
        if num_blocks > num_tiles:
            pixels = torch.cat(
                [
                    pixels,
                    pixels.new_zeros((num_blocks - num_tiles, *pixels.shape[1:])),
                ]
            )

        # 3. Run the encoder in cache-write mode. Scope the "encoder" graph
        #    arguments, so the graph hashes to the same arguments as the warmup.
        with record_function_or_nullcontext("embed_multimodal: device_execution"):
            device = next(self.visual.parameters()).device
            with self._scoped_compiler_args("encoder"):
                self.visual(
                    pixels.to(device),
                    cache.buffer,
                    write_indices.to(device),
                )

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the vision tower that the encoder warmup compiles."""
        return self.visual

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
        block_size = encoder_neuron_config.encoder_attention_block_size
        dp = encoder_neuron_config.dp_size
        num_blocks = math.ceil(math.ceil(bucket / block_size) / dp) * dp
        return {
            "pixel_values": torch.zeros(
                num_blocks,
                vc.num_channels,
                vc.image_size,
                vc.image_size,
                dtype=torch.bfloat16,
                device=device,
            ),
            "write_indices": torch.zeros(
                num_blocks * vc.tokens_per_tile, dtype=torch.int64, device=device
            ),
        }

    @classmethod
    def from_configs(
        cls,
        hf_config,
        text_neuron_config: NeuronConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ):
        """Build the model from the HF config and the NeuronConfigs."""
        config = SkyworkR1VConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ── KV cache ─────────────────────────────────────────────────────────
    # >>> PARALLELISM: KV spec uses per-rank head counts (TP-sharded) <<<

    def get_kv_spec(self):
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
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Initialize the KV cache before the model runs."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight loading ───────────────────────────────────────────────────

    @staticmethod
    def build_text_weight_mappings(
        num_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Build the text parameter name to checkpoint key mappings."""
        mappings: dict[str, str | list[str]] = {}
        for layer_id in range(num_layers):
            hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"
            ours = f"language_model.layers.{layer_id}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{ours}.self_attn.qkv_bias"] = [
                f"{hf}.self_attn.q_proj.bias",
                f"{hf}.self_attn.k_proj.bias",
                f"{hf}.self_attn.v_proj.bias",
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
        if tie_word_embeddings:
            mappings["lm_head.weight"] = f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        else:
            mappings["lm_head.weight"] = HF_LM_HEAD
        return mappings

    def _warn_unsharded_encoder(self) -> None:
        """Log a warning when the text model uses TP and the encoder does not.

        Without ``tp_size`` in ``encoder_neuron_config``, the platform resolves
        encoder TP 1 and encoder DP to the world size. Each rank then holds the
        full vision tower (about 11 GB in BF16) next to its text shard.
        """
        if self.world_size == 1:
            return
        encoder_tp = self.visual.layers[0].attn.world_size
        if encoder_tp > 1:
            return
        visual_bytes = sum(
            p.numel() * p.element_size() for p in self.visual.parameters()
        )
        logger.warning(
            "The vision encoder is not sharded: encoder TP is %d and text TP is "
            "%d. Each rank holds %.2f GB of vision weights. Set "
            '"tp_size": %d in encoder_neuron_config to shard the encoder.',
            encoder_tp,
            self.world_size,
            visual_bytes / 1e9,
            self.world_size,
        )

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text weights (text TP) and the vision weights (vision TP).

        >>> PARALLELISM: Weight loaders handle TP sharding <<<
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
            raise ValueError(
                f"The checkpoint has no tensor for {len(missing)} text "
                f"parameters (first: {missing[:3]}). Supply the full "
                "Skywork-R1V checkpoint."
            )
        target_dtype = self.text_config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

        # The vision weights use the vision TP group.
        self.visual.load_weights(checkpoint_path, device="cpu", cpu_mode=True)
