# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""BLIP-2 composed model (BF16): image encoder + OPT text decoder.

The encoder (``self.visual``, ``vision_encoder.py``) runs the ViT-g vision
tower, the Q-Former and the language projection. It writes 32 embeddings for
each image into the on-device encoder cache. The OPT decoder merges these
embeddings into the ``<image>`` token positions during prefill.

The model runner gives the encoder-cache inputs (``encoder_embedding_buffer``
and ``encoder_slot_mapping``) to every prefill step, with or without an image.
A text position of the slot mapping is out of range, so the merge leaves it
alone, and a text-only prompt runs the plain OPT path.

OPT decoder (opt-2.7b): 32 layers, 32 heads (head_dim 80, no GQA), pre-LN
LayerNorm with bias, biases on each projection, ReLU MLP, learned absolute
positions with an offset of 2, and an LM head tied to ``embed_tokens``.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    BLIP-2/OPT-specific code.
"""

from __future__ import annotations

import logging
import math

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import ActFnType, NormType
from vllm_neuron.functional.attention.attention_decode import (
    _torch_attention_decode_impl,
)
from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from vllm_neuron.model.interfaces import SupportsEncoderWarmup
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

from .config import Blip2Config, Blip2TextConfig
from .kernel_routing import use_attention_decode_kernel, use_mlp_kernel
from .vision_encoder import Blip2Encoder, layer_norm_fp32_stats
from .weight_loaders import fused_qkv_bias_loader

logger = logging.getLogger(__name__)

HF_TEXT_PREFIX = "language_model.model.decoder"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"
ENCODER_PARAM_PREFIX = "visual."


def _is_decode(attn_metadata, layer_idx: int = 0) -> bool:
    layer_name = f"layers.{layer_idx}.self_attn"
    meta = attn_metadata[layer_name]
    return meta["max_query_len"] <= meta["decode_token_threshold"]


# =============================================================================
# Text decoder (OPT)
# =============================================================================


class Blip2TextAttention(nn.Module):
    """OPT multi-head attention with TP head sharding.

    >>> PARALLELISM: TP + SP <<<
    - Q/K/V heads are sharded across the TP ranks. OPT has no GQA.
    - Prefill: all-gather from SP -> QKV (fused LayerNorm) -> attention ->
      O proj -> reduce-scatter to SP -> add the O bias.
    - Decode: LayerNorm -> decode attention (QKV, cache write, attention,
      O proj) -> all-reduce -> add the O bias.

    <-- MODEL-SPECIFIC:
    - LayerNorm with bias. The decode attention fuses RMSNorm only, so decode
      applies the LayerNorm before the attention.
    - Biases on Q, K, V and O.
    - No RoPE.
    - Head dimension 80. The decode kernel accepts 64 or 128 only
      (``kernel_routing.py``), so OPT-2.7B decodes with the torch
      implementation of the decode attention.
    """

    def __init__(self, config: Blip2TextConfig, layer_idx: int):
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
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides "
                "the head count."
            )

        # >>> PARALLELISM: Head sharding. MHA, so each rank owns its KV heads. <<<
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank = self.num_attention_heads_per_rank
        self.num_kv_replicas = 1

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.qkv_proj_bias = nn.Parameter(
            torch.empty(q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )
        self.o_proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=self.dtype))

        # <-- MODEL-SPECIFIC: OPT self_attn_layer_norm (LayerNorm with bias).
        self.self_attn_layer_norm = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=self.dtype
        )

        # KV caches bound externally.
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the QKV and O weights. <<<"""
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
            self.qkv_proj_bias,
            fused_qkv_bias_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                num_shards=self.world_size,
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
        attn_metadata: dict | None = None,
    ) -> torch.Tensor:
        """Dispatch to prefill or decode. This module owns the pre-attention norm."""
        if _is_decode(attn_metadata, self.layer_idx):
            return self.forward_decode(hidden_states, positions, attn_metadata)
        # >>> PARALLELISM: All-gather from SP. LayerNorm is per token. <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, attn_metadata)

    # ── Prefill path ──────────────────────────────────────────────────────

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: dict | None = None,
    ) -> torch.Tensor:
        """Prefill one whole prompt (the factory rejects chunked prefill)."""
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: Fused LayerNorm + QKV projection + QKV bias. No RoPE.
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            norm_weights=self.self_attn_layer_norm.weight.view(1, -1),
            eps=self.self_attn_layer_norm.eps,
            norm_type=NormType.LAYER_NORM,
            bias=self.qkv_proj_bias.view(1, -1),
            norm_b=self.self_attn_layer_norm.bias.view(1, -1),
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        hq, hkv, hd = (
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
            self.head_dim,
        )
        q = q.view(tokens, hq, hd).transpose(0, 1)
        k = k.view(tokens, hkv, hd).transpose(0, 1)
        v = v.view(tokens, hkv, hd).transpose(0, 1)

        # Step 2: Write the KV cache. paged_slot_indices sends a padding slot
        # (-1) to the null block.
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        slot_mapping = meta["slot_mapping"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, meta["block_size"], self.k_cache.shape[0]
        )
        k_flat = k.reshape(-1, hd).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, hd).to(self.v_cache.dtype)
        head_indices_for_put = torch.arange(
            hkv, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(hkv)
        position_indices_for_put = position_indices.repeat(hkv)
        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_flat,
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_flat,
        )

        # Step 3: Causal attention over the tokens of this step, which hold the
        # whole prompt.
        attn_output = NF.flash_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v,
            scale=self.scaling,
            tp_q=False,
            tp_out=True,
        )

        # Step 4: Output projection.
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP, then add the bias one time. <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return (attn_output + self.o_proj_bias).contiguous()

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        """>>> PARALLELISM: decode attention with TP. <<<

        <-- MODEL-SPECIFIC: LayerNorm runs before the attention. The attention
        gets the QKV bias and no rotation. The O bias is added after the
        all-reduce, so that it is not multiplied by the TP size.

        Both routes take vLLM's shared block table ``[B, num_blocks]`` and the
        flat write slots, and both write the 4D KV cache in place.
        """
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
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

        hidden_states = layer_norm_fp32_stats(
            self.self_attn_layer_norm, hidden_states.to(self.dtype)
        )
        X = hidden_states.view(B, S_decode, hidden)
        S_ctx = max_blocks_per_seq * block_size

        pos_ids = positions.view(1, B * S_decode)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids.to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )
        active_blocks_table = block_table.to(torch.int32)
        common = dict(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_proj_bias.view(1, -1),
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            rope_contiguous_layout=True,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            W_out=self.o_proj_weight,
            bias_out=None,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        if use_attention_decode_kernel(X, self.head_dim):
            # <-- MODEL-SPECIFIC: No RoPE. The kernel computes
            # q * cos + rotate_half(q) * sin, so cos=1 and sin=0 keep q unchanged.
            half_d = self.head_dim // 2
            output = NF.attention_decode(
                **common,
                cos=torch.ones(half_d, B, S_decode, dtype=self.dtype, device=X.device),
                sin=torch.zeros(half_d, B, S_decode, dtype=self.dtype, device=X.device),
                K_cache_transposed=False,
                kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
                transposed_out=False,
                out_in_sb=False,
            )
        else:
            # The torch implementation that NF.attention_decode runs when the
            # kernel cannot. With cos and sin None it skips the rotation. It
            # sends a padding slot (-1) to the last cache slot, which no
            # sequence reads.
            output = _torch_attention_decode_impl(
                **common,
                cos=None,
                sin=None,
                kv_cache_update_idx=slot_mapping.view(B, S_decode),
            )

        # >>> PARALLELISM: TP all-reduce, then add the bias one time. <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        output = output.view(tokens, hidden)
        return output + self.o_proj_bias


class Blip2TextMLP(nn.Module):
    """OPT MLP: fc1 -> ReLU -> fc2.

    >>> PARALLELISM: TP + SP <<<
    - fc1 is column-parallel. fc2 is row-parallel.
    - Prefill: LayerNorm on the SP shard -> all-gather -> MLP -> reduce-scatter.
    - Decode: LayerNorm -> MLP -> all-reduce.
    - The fc2 bias is added after the reduce.

    <-- MODEL-SPECIFIC: No gate projection. A long prefill runs ``NF.mlp`` with
    ``skip_gate=True`` and ``ActFnType.ReLU`` (the CTE MLP kernel). Decode, a
    short prefill and the CPU run the same math in torch
    (``kernel_routing.use_mlp_kernel``).
    """

    def __init__(self, config: Blip2TextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.ffn_dim % self.world_size != 0:
            raise ValueError(
                f"ffn_dim ({config.ffn_dim}) is not divisible by the TP size "
                f"({self.world_size}). Use a TP size that divides ffn_dim."
            )
        self.hidden_size = config.hidden_size
        self.ffn_dim_per_rank = config.ffn_dim // self.world_size
        dtype = config.torch_dtype

        self.final_layer_norm = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )
        self.fc1_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.ffn_dim_per_rank, dtype=dtype)
        )
        self.fc1_bias = nn.Parameter(torch.empty(self.ffn_dim_per_rank, dtype=dtype))
        self.fc2_weight = nn.Parameter(
            torch.empty(self.ffn_dim_per_rank, self.hidden_size, dtype=dtype)
        )
        self.fc2_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=dtype))

        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.ffn_dim_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.ffn_dim_per_rank,
                num_shards=self.world_size,
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.ffn_dim_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _mlp(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """fc1 + bias -> ReLU -> fc2 on this rank's shard, without the fc2 bias."""
        fc1_bias = self.fc1_bias.view(1, -1)
        if use_mlp_kernel(hidden_states, self.fc1_weight, fc1_bias):
            return NF.mlp(
                hidden_states,
                self.fc1_weight,
                self.fc1_weight,
                self.fc2_weight,
                skip_gate=True,
                act_fn=ActFnType.ReLU,
                up_b=fc1_bias,
                column_tiling=False,
                norm_type=NormType.NO_NORM,
            )
        up = torch.relu(hidden_states @ self.fc1_weight + self.fc1_bias)
        return up @ self.fc2_weight

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        hidden_states = layer_norm_fp32_stats(self.final_layer_norm, hidden_states)
        if not is_prefill:
            output = self._mlp(hidden_states)
            if self.world_size > 1:
                self.tp_group.all_reduce(output)
            return output + self.fc2_bias

        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        output = self._mlp(hidden_states)
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output + self.fc2_bias


class Blip2TextDecoderLayer(nn.Module):
    """Pre-LN OPT decoder layer.

    h = h + attn(LN1(h)); h = h + mlp(LN2(h)). ``self_attn`` owns LN1 and
    ``mlp`` owns LN2.
    """

    def __init__(self, config: Blip2TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = Blip2TextAttention(config, layer_idx=layer_idx)
        self.mlp = Blip2TextMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
    ) -> torch.Tensor:
        is_prefill = not _is_decode(attn_metadata, self.layer_idx)
        hidden_states = hidden_states + self.self_attn(
            hidden_states, positions, attn_metadata
        )
        return hidden_states + self.mlp(hidden_states, is_prefill=is_prefill)


class Blip2TextModel(nn.Module):
    """OPT decoder backbone.

    >>> PARALLELISM: TP + sequence parallelism (SP) on the prefill residual. <<<
    Prefill shards the residual on dim 0. Decode is TP only.
    """

    def __init__(self, config: Blip2TextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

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
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

        # <-- MODEL-SPECIFIC: learned absolute positions, replicated on each rank.
        self.position_offset = config.position_offset
        self.embed_positions = nn.Embedding(
            config.max_position_embeddings + config.position_offset,
            config.hidden_size,
            dtype=config.torch_dtype,
        )

        self.layers = nn.ModuleList(
            [Blip2TextDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.final_layer_norm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=config.torch_dtype
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = not _is_decode(attn_metadata)

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # Image embedding merge (prefill only). The merge reads the positions of
        # this SP rank itself, so it runs on the SP-sharded hidden states.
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

        # <-- MODEL-SPECIFIC: OPT adds the learned positions after the image
        # merge. HF uses position + 2 as the row index.
        pos_embeds = torch.index_select(
            self.embed_positions.weight,
            0,
            positions.to(torch.int64) + self.position_offset,
        )
        if is_prefill and self.world_size > 1:
            pos_embeds = shard_select(pos_embeds, 0, self.tp_group)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)

        for layer in self.layers:
            hidden_states = layer(hidden_states, positions, attn_metadata)

        hidden_states = layer_norm_fp32_stats(self.final_layer_norm, hidden_states)

        # >>> PARALLELISM: SP all-gather to rebuild the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Composed model
# =============================================================================


def check_checkpoint_coverage(checkpoint_keys: set[str], read_keys: set[str]) -> None:
    """Check that the model reads every checkpoint tensor and that each exists.

    Args:
        checkpoint_keys: The tensor names of the checkpoint.
        read_keys: The checkpoint keys that the weight mappings read.

    Raises:
        ValueError: A read key is not in the checkpoint, or a checkpoint key is
            not read. Both mean a checkpoint of another layout.

    Example:
        >>> check_checkpoint_coverage({"a", "b"}, {"a", "b"})
    """
    missing = sorted(read_keys - checkpoint_keys)
    if missing:
        raise ValueError(
            f"The checkpoint does not have {len(missing)} keys that BLIP-2 reads, "
            f"for example {missing[:5]}. Use a Blip2ForConditionalGeneration "
            "checkpoint with an OPT text model."
        )
    unread = sorted(checkpoint_keys - read_keys)
    if unread:
        raise ValueError(
            f"The checkpoint has {len(unread)} keys that BLIP-2 does not read, for "
            f"example {unread[:5]}. Use a Blip2ForConditionalGeneration checkpoint "
            "with an OPT text model."
        )


def encoder_blocks_for_bucket(bucket: int, encoder_neuron_config) -> int:
    """Return the image count (one cache block each) of an encoder bucket.

    Example:
        >>> from types import SimpleNamespace
        >>> encoder_blocks_for_bucket(64, SimpleNamespace(encoder_attention_block_size=32))
        2
    """
    return math.ceil(bucket / encoder_neuron_config.encoder_attention_block_size)


class Blip2ForConditionalGeneration(nn.Module, SupportsEncoderWarmup):
    """Composed BLIP-2 model: image encoder + OPT text decoder + sampler."""

    def __init__(self, config: Blip2Config):
        super().__init__()
        self.config = config
        self.text_config = config.text_config
        if config.vision_config is None or config.vision_config.neuron_config is None:
            raise ValueError(
                "BLIP-2 needs an encoder NeuronConfig. Set "
                "additional_config['encoder_neuron_config']."
            )

        self.visual = Blip2Encoder(config)
        self.language_model = Blip2TextModel(config.text_config)

        # >>> PARALLELISM: text TP group (lm_head and logits gather) <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        vocab = config.text_config.vocab_size
        if vocab % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({vocab}) is not divisible by the TP size "
                f"({self.world_size}). Use a TP size that divides the vocab size."
            )
        # >>> PARALLELISM: vocab-sharded lm_head (column parallel) <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.text_config.hidden_size,
            vocab,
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
                shard_size=vocab // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=transposed,
                pad_dim=0 if transposed else 1,
                padded_size=self.text_config.hidden_size,
                unpadded_size=self.text_config.hidden_size,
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

    # ------------------------------------------------------------------
    # Compiler arguments
    # ------------------------------------------------------------------

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its neuronx-cc arguments.

        BLIP-2 keeps the base arguments for each graph.

        Example:
            >>> model.compiler_args_for("decode", None, ["-O2"])  # doctest: +SKIP
            ['-O2']
        """
        del graph_type, example_inputs
        return list(base or [])

    def _scoped_compiler_args(self, graph_type):
        """Scope the resolved arguments of a graph for an in-process compile."""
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
    ) -> "Blip2ForConditionalGeneration":
        """Build the composed model from the HF config and the neuron configs."""
        config = Blip2Config.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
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
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        rotary_position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step. Return logits or sampled tokens."""
        # <-- MODEL-SPECIFIC: learned absolute positions, no M-RoPE.
        del rotary_position_ids
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "BLIP-2 on Neuron does not support speculative decoding."
            )
        positions = positions.to(torch.int32)
        is_prefill = not _is_decode(attn_metadata)
        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length {T} is too short or not aligned for sequence "
                f"parallelism (world_size={self.world_size}). Use a prefill bucket "
                f"that is larger than {self.world_size} and divisible by it."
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
            if self.lm_head.gather_output:
                gathered_logits = logits
            else:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)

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
                raise KeyError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Call bind_kv_cache() before the first forward pass."
                )
            k_cache, v_cache = kv_caches[layer_name][0], kv_caches[layer_name][1]
            if k_cache.dim() != 4 or v_cache.dim() != 4:
                raise NotImplementedError(
                    f"{layer_name}: the KV cache has the shapes {tuple(k_cache.shape)} "
                    f"and {tuple(v_cache.shape)}. BLIP-2 uses a BF16 KV cache "
                    "[num_blocks, kv_heads, block_size, head_dim]. Unset fp8_packed_kv."
                )
            if k_cache.dtype != layer.self_attn.dtype:
                raise NotImplementedError(
                    f"{layer_name}: the KV cache is {k_cache.dtype}. BLIP-2 uses a "
                    "BF16 KV cache. Leave --kv-cache-dtype unset."
                )
            layer.self_attn.k_cache = k_cache
            layer.self_attn.v_cache = v_cache

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_text_weight_mappings(
        cls, num_hidden_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Map each text parameter name to its HF checkpoint key or keys.

        Example:
            >>> m = Blip2ForConditionalGeneration.build_text_weight_mappings(1, True)
            >>> m["lm_head.weight"]
            'language_model.model.decoder.embed_tokens.weight'
        """
        p = HF_TEXT_PREFIX
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{p}.embed_tokens.weight",
            "language_model.embed_positions.weight": f"{p}.embed_positions.weight",
            "language_model.final_layer_norm.weight": f"{p}.final_layer_norm.weight",
            "language_model.final_layer_norm.bias": f"{p}.final_layer_norm.bias",
        }
        # <-- MODEL-SPECIFIC: the LM head shares the embed_tokens weight.
        mappings["lm_head.weight"] = (
            f"{p}.embed_tokens.weight" if tie_word_embeddings else HF_LM_HEAD_KEY
        )

        for i in range(num_hidden_layers):
            ours, hf = f"language_model.layers.{i}", f"{p}.layers.{i}"
            mappings.update(
                {
                    f"{ours}.self_attn.qkv_proj_weight": [
                        f"{hf}.self_attn.q_proj.weight",
                        f"{hf}.self_attn.k_proj.weight",
                        f"{hf}.self_attn.v_proj.weight",
                    ],
                    f"{ours}.self_attn.qkv_proj_bias": [
                        f"{hf}.self_attn.q_proj.bias",
                        f"{hf}.self_attn.k_proj.bias",
                        f"{hf}.self_attn.v_proj.bias",
                    ],
                    f"{ours}.self_attn.o_proj_weight": f"{hf}.self_attn.out_proj.weight",
                    f"{ours}.self_attn.o_proj_bias": f"{hf}.self_attn.out_proj.bias",
                    f"{ours}.self_attn.self_attn_layer_norm.weight": (
                        f"{hf}.self_attn_layer_norm.weight"
                    ),
                    f"{ours}.self_attn.self_attn_layer_norm.bias": (
                        f"{hf}.self_attn_layer_norm.bias"
                    ),
                    f"{ours}.mlp.final_layer_norm.weight": f"{hf}.final_layer_norm.weight",
                    f"{ours}.mlp.final_layer_norm.bias": f"{hf}.final_layer_norm.bias",
                    f"{ours}.mlp.fc1_weight": f"{hf}.fc1.weight",
                    f"{ours}.mlp.fc1_bias": f"{hf}.fc1.bias",
                    f"{ours}.mlp.fc2_weight": f"{hf}.fc2.weight",
                    f"{ours}.mlp.fc2_bias": f"{hf}.fc2.bias",
                }
            )
        return mappings

    def checkpoint_keys_read(self) -> set[str]:
        """Return the checkpoint keys that ``load_weights`` reads."""
        keys: set[str] = set()
        text = self.build_text_weight_mappings(
            len(self.language_model.layers), self.text_config.tie_word_embeddings
        )
        encoder = self.visual.build_weight_mappings(len(self.visual.layers))
        sources = list(text.values()) + [
            encoder.get(name, name) for name, _ in self.visual.named_parameters()
        ]
        for source in sources:
            keys.update(source if isinstance(source, list) else [source])
        return keys

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the text weights, then let the encoder load its own weights.

        The text loader casts each FP32 checkpoint tensor to BF16. A checkpoint
        key that the model does not read, or a missing key, raises an error. The
        encoder shards with the encoder TP group.
        """
        mappings = self.build_text_weight_mappings(
            len(self.language_model.layers),
            self.text_config.tie_word_embeddings,
        )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        check_checkpoint_coverage(
            set(checkpoint.get_tensor_names()), self.checkpoint_keys_read()
        )
        result = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        )
        # The encoder parameters load below. Every other key must exist.
        missing = [
            k for k in result.missing_keys if not k.startswith(ENCODER_PARAM_PREFIX)
        ]
        if missing:
            raise ValueError(
                f"Text checkpoint keys are missing for {len(missing)} "
                f"parameters, for example {missing[:5]}. Check the checkpoint "
                "and the weight mappings."
            )
        rank_sharded = result.state_dict
        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.text_config.torch_dtype:
                rank_sharded[name] = tensor.to(self.text_config.torch_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

        self.visual.load_weights(checkpoint_path, device="cpu", cpu_mode=True)

    # ------------------------------------------------------------------
    # Encoder path
    # ------------------------------------------------------------------

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor] | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode the images and write them into the on-device encoder cache.

        One image fills one cache block (``num_query_tokens`` real tokens).
        The images go to the device in runs that each fill one compiled bucket.
        The pad images of a run write the scratch block.

        Args:
            pixel_values: ``[n, 3, 224, 224]``, or a list of ``[3, 224, 224]``.
            encoder_cache: The ``EncoderCacheBlocks`` of the model runner.
            mm_hashes: One identifier for each image, in image order.
            **kwargs: Other processor fields. Precomputed ``image_embeds`` are
                refused.
        """
        if kwargs.get("image_embeds") is not None:
            raise ValueError(
                "Precomputed image_embeds are not supported for BLIP-2 on Neuron. "
                "Send the image pixels."
            )
        if pixel_values is None:
            raise ValueError(
                "embed_multimodal got no pixel_values. BLIP-2 supports the image "
                "modality only. Send the image as pixel_values."
            )
        if isinstance(pixel_values, (list, tuple)):
            pixel_values = torch.cat(
                [p.reshape(-1, *p.shape[-3:]) for p in pixel_values], dim=0
            )
        pixel_values = pixel_values.reshape(-1, *pixel_values.shape[-3:])
        num_images = pixel_values.shape[0]
        if mm_hashes is None or len(mm_hashes) != num_images:
            raise ValueError(
                f"embed_multimodal got {0 if mm_hashes is None else len(mm_hashes)} "
                f"mm_hashes for {num_images} images. Give one mm_hash for each image."
            )

        cache = encoder_cache
        enc = self.config.vision_config.neuron_config
        n_query = self.config.num_query_tokens
        bucket_blocks = sorted(
            {encoder_blocks_for_bucket(b, enc) for b in enc.num_encoder_input_buckets}
        )
        max_blocks = bucket_blocks[-1]

        # Cast on the host. An eager dtype cast on a Neuron device fails, and a
        # move to the device with a dtype change also fails. The warmup compiles
        # the encoder with pixels in the vision dtype.
        vision_dtype = self.config.vision_config.torch_dtype
        if pixel_values.dtype != vision_dtype:
            pixel_values = pixel_values.cpu().to(vision_dtype)

        device = next(self.visual.parameters()).device
        for start in range(0, num_images, max_blocks):
            chunk = pixel_values[start : start + max_blocks]
            count = chunk.shape[0]
            num_blocks = next(b for b in bucket_blocks if b >= count)
            block_ids = []
            for i in range(count):
                blocks = cache.allocate(
                    mm_hashes[start + i],
                    cache.dense_tokens_per_block(n_query, cache.block_size),
                )
                if len(blocks) != 1:
                    raise ValueError(
                        f"One image took {len(blocks)} encoder cache blocks. "
                        f"Set encoder_attention_block_size to {n_query}."
                    )
                block_ids.extend(blocks)
            if num_blocks > count:
                pad = chunk.new_zeros(num_blocks - count, *chunk.shape[1:])
                chunk = torch.cat([chunk, pad], dim=0)
                block_ids.extend([cache.scratch_block_id] * (num_blocks - count))
            write_block_ids = torch.tensor(block_ids, dtype=torch.int64)
            with self._scoped_compiler_args("encoder"):
                self.visual(
                    chunk.to(device),
                    cache.buffer,
                    write_block_ids.to(device),
                )

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the image encoder that the encoder warmup compiles."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Build shape-only encoder inputs for the warmup of one bucket.

        The runner adds ``encoder_cache_buffer``.
        """
        vc = self.config.vision_config
        num_blocks = encoder_blocks_for_bucket(bucket, encoder_neuron_config)
        return {
            "pixel_values": torch.zeros(
                num_blocks,
                vc.num_channels,
                vc.image_size,
                vc.image_size,
                dtype=vc.torch_dtype,
                device=device,
            ),
            "write_block_ids": torch.zeros(
                num_blocks, dtype=torch.int64, device=device
            ),
        }
