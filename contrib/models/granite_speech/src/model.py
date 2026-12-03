# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Granite Speech text decoder (BF16).

The text decoder of ``GraniteSpeechForConditionalGeneration``: a Granite
decoder with GQA (32 Q heads, 8 KV heads, head_dim 128), a SiLU-gated MLP and
the default RoPE (``rope_theta`` 1e7). It has four scalar multipliers that a
Llama decoder does not have:

- ``embedding_multiplier`` (12) scales the input embeddings.
- ``attention_multiplier`` (1/128) is the attention softmax scale.
- ``residual_multiplier`` (0.22) scales each sublayer output before its
  residual add.
- ``logits_scaling`` (16) is in the config, but the model does not apply it.
  The HF ``GraniteSpeechForConditionalGeneration.forward`` (transformers 5.17)
  gives ``lm_head(hidden)`` without the division. Only ``GraniteForCausalLM``
  divides, and the speech model does not use it.

The checkpoint also has a LoRA adapter on ``q_proj`` and ``v_proj``
(``adapter_model.safetensors``). HF enables it only for a prompt with audio,
so a text prompt runs the base weights, and this model loads the base weights
only. The audio encoder and the projector of the checkpoint are not
implemented.

PARALLELISM:
  Tensor parallelism over the heads, the MLP intermediate dim and the
  vocabulary, with sequence parallelism on the prefill residual stream. With a
  TP size above the KV head count, each KV head is on
  ``tp // num_key_value_heads`` ranks.
"""

from __future__ import annotations

import logging
import os

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import GraniteSpeechTextConfig

logger = logging.getLogger(__name__)

# HF checkpoint prefix of the text decoder. The checkpoint has no lm_head key,
# because the lm_head is tied to the embedding.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"

# The decode mask is the same for every layer of one step. The first layer
# stores it in the step's attention metadata, and the other layers read it.
_DECODE_MASK_CACHE_KEY = "_granite_speech_decode_mask"


def resolve_checkpoint_dir(checkpoint_path: str, cache_dir: str | None = None) -> str:
    """Return a local directory with the safetensors of the configured revision.

    The Neuron model runner gives ``load_weights`` the ``--model`` value. For
    a Hub id, the shared safetensors loader of vLLM Neuron downloads the files
    of the Hub's default branch, while vLLM reads the config and the tokenizer
    at ``--revision``. This function downloads the safetensors and JSON files
    at the revision of the engine's model config instead, so the weights and
    the config are of the same revision. A local directory, or an engine
    without a revision, is returned unchanged.

    Args:
        checkpoint_path: A local checkpoint directory or a Hub id.
        cache_dir: The download directory of the engine, or None.

    Returns:
        The directory or Hub id to read the weights from.

    Example:
        >>> resolve_checkpoint_dir("/tmp")
        '/tmp'
    """
    if os.path.isdir(checkpoint_path):
        return checkpoint_path
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    revision = getattr(model_config, "revision", None)
    if revision is None:
        return checkpoint_path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        checkpoint_path,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=["model-*.safetensors", "*.json"],
        ignore_patterns=["adapter_*"],
    )


# =============================================================================
# Text decoder
# =============================================================================


class GraniteSpeechTextRMSNorm(nn.Module):
    """RMS normalization of the Granite decoder (HF ``GraniteRMSNorm``)."""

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


class GraniteSpeechTextRotaryEmbedding(nn.Module):
    """Default RoPE (``rotate_half`` layout), no scaling."""

    def __init__(self, config: GraniteSpeechTextConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``cos`` and ``sin``, each ``[T, head_dim]``."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        positions = position_ids[None, :].float()
        freqs = (inv_freq[:, None] @ positions).transpose(0, 1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


class GraniteSpeechTextAttention(nn.Module):
    """GQA attention with TP head sharding. The input is already normalized.

    - Prefill: all-gather from SP, QKV projection with fused RoPE, flash
      attention over the tokens of the step (segmented attention over the
      cached context when segmented prefill is on), output projection,
      reduce-scatter to SP.
    - Decode: the fused decode kernel (QKV projection, RoPE, KV cache write,
      attention over the paged context and output projection), then
      all-reduce.

    The softmax scale is ``attention_multiplier``. No QK norm, no bias, no
    sliding window.
    """

    def __init__(self, config: GraniteSpeechTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        # The Granite scale, not head_dim ** -0.5.
        self.scaling = config.attention_multiplier

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) does not divide "
                f"by the TP size ({self.world_size}). Use a TP size that divides "
                "the head count."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            if self.world_size % self.num_key_value_heads != 0:
                raise ValueError(
                    f"The TP size ({self.world_size}) is not a multiple of "
                    f"num_key_value_heads ({self.num_key_value_heads}). Use a TP "
                    "size that divides the KV head count, or a multiple of it."
                )
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            if self.num_key_value_heads % self.world_size != 0:
                raise ValueError(
                    f"num_key_value_heads ({self.num_key_value_heads}) does not "
                    f"divide by the TP size ({self.world_size})."
                )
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
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Dispatch to prefill or decode."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def _write_kv(self, k_flat, v_flat, slot_mapping, block_size, device) -> None:
        """Write the new K/V rows into the paged cache.

        ``k_flat`` and ``v_flat`` are ``[num_kv_heads * T, head_dim]``, head
        major. ``paged_slot_indices`` maps a padding slot (-1) to the null
        block, so a padding token does not overwrite a cache block.
        """
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        num_kv = self.num_key_value_heads_per_rank
        head_indices = torch.arange(
            num_kv, dtype=torch.long, device=device
        ).repeat_interleave(slot_mapping.shape[0])
        block_put = block_indices.repeat(num_kv)
        position_put = position_indices.repeat(num_kv)
        self.k_cache.index_put_(
            (block_put, head_indices, position_put), k_flat.to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            (block_put, head_indices, position_put), v_flat.to(self.v_cache.dtype)
        )

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]

        # QKV projection with fused RoPE. The input norm ran in the layer.
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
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

        # Write the new K/V into the paged cache.
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        cached_seq_len = meta.get("cached_seq_len")
        kv_segment_size = meta.get("kv_segment_size")
        self._write_kv(
            k.reshape(-1, self.head_dim),
            v.reshape(-1, self.head_dim),
            slot_mapping,
            block_size,
            hidden_states.device,
        )

        if kv_segment_size:
            # Segmented prefill: attend to the cached context of the earlier
            # chunks and to this chunk.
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
                allow_vector_exp=False,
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
                allow_vector_exp=False,
            )

        # attn_output: [Nh, Dh, T] (BNdS with B = 1 after the unsqueeze).
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Run the fused decode kernel, then the TP all-reduce."""
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        if tokens != B * S_decode:
            raise ValueError(
                f"The decode token count ({tokens}) is not a multiple of the "
                f"batch size ({B}). Give the same token count to each sequence."
            )
        hidden_states = hidden_states.to(self.dtype)

        # RoPE in the kernel layout: [T, Dh] -> [Dh / 2, B, S].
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

        attention_mask = attn_metadata.get(_DECODE_MASK_CACHE_KEY)
        if attention_mask is None:
            attention_mask = NF.gen_attention_decode_mask(
                pos_ids=positions.view(1, B * S_decode).to(torch.float32),
                bs=B,
                q_head=self.num_attention_heads_per_rank,
                s_active=S_decode,
                s_prior=max_blocks_per_seq * block_size,
                start_pos=None,
                block_len=block_size,
                kv_heads=NF.cache_kv_heads(self.v_cache),
            )
            attn_metadata[_DECODE_MASK_CACHE_KEY] = attention_mask

        # The kernel writes the new K/V into the cache in place
        # (update_cache=True) and returns the output projection of this rank.
        output = NF.attention_decode(
            X=hidden_states.view(B, S_decode, hidden),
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
            active_blocks_table=block_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


class GraniteSpeechTextMLP(nn.Module):
    """SiLU-gated MLP with TP intermediate sharding. The input is already normalized.

    Prefill: all-gather from SP, MLP, reduce-scatter. Decode: MLP, all-reduce.
    """

    def __init__(self, config: GraniteSpeechTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.dtype = config.torch_dtype
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) does not divide "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        shape_in = (config.hidden_size, self.intermediate_size_per_rank)
        self.gate_proj_weight = nn.Parameter(torch.empty(*shape_in, dtype=self.dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(*shape_in, dtype=self.dtype))
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, config.hidden_size, dtype=self.dtype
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
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output


class GraniteSpeechTextDecoderLayer(nn.Module):
    """Granite decoder layer.

    ``h = h + attn(norm(h)) * m``, then ``h = h + mlp(norm(h)) * m``, with
    ``m = residual_multiplier``.
    """

    def __init__(self, config: GraniteSpeechTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.residual_multiplier = config.residual_multiplier
        self.input_layernorm = GraniteSpeechTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = GraniteSpeechTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = GraniteSpeechTextAttention(config, layer_idx)
        self.mlp = GraniteSpeechTextMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        # Granite scales the sublayer output before the residual add.
        hidden_states = residual + hidden_states * self.residual_multiplier

        residual = hidden_states
        hidden_states = self.mlp(
            self.post_attention_layernorm(hidden_states), is_prefill=is_prefill
        )
        return residual + hidden_states * self.residual_multiplier


class GraniteSpeechTextModel(nn.Module):
    """Granite text decoder backbone. TP + SP on the prefill residual, TP at decode."""

    def __init__(self, config: GraniteSpeechTextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.embedding_multiplier = config.embedding_multiplier

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                GraniteSpeechTextDecoderLayer(config, i)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = GraniteSpeechTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = GraniteSpeechTextRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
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
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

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

        # Granite scales the input embeddings.
        hidden_states = hidden_states * self.embedding_multiplier

        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )
        hidden_states = self.norm(hidden_states)

        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Model with the lm_head and the sampler
# =============================================================================


class GraniteSpeechTextForCausalLM(nn.Module):
    """Granite Speech text decoder with the vocab-sharded ``lm_head``."""

    def __init__(self, config: GraniteSpeechTextConfig):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) does not divide by the TP "
                f"size ({self.world_size}). Use a TP size that divides it."
            )

        self.language_model = GraniteSpeechTextModel(config)
        self.vocab_size = config.vocab_size

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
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
        self.sampler = None
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
    ) -> "GraniteSpeechTextForCausalLM":
        """Build the model from an HF config and the Neuron config."""
        return cls(GraniteSpeechTextConfig.from_configs(hf_config, neuron_config))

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
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step, then sample.

        The logits are ``lm_head(hidden)``, not divided by ``logits_scaling``,
        as in the HF ``GraniteSpeechForConditionalGeneration.forward``.
        """
        positions = positions.to(torch.int32)
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length {T} is too short for sequence parallelism "
                f"(world_size={self.world_size}). Use a prompt with length > "
                f"{self.world_size} and divisible by {self.world_size}."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )
        hidden_states = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states)

        if self.on_device_sampling_config is None:
            return logits

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ------------------------------------------------------------------
    # KV cache
    # ------------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.language_model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise KeyError(
                    f"KV cache for layer {name} is not initialized. Call "
                    "bind_kv_cache() before the first forward pass."
                )
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_weight_mappings(
        cls, num_hidden_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Map each parameter name to its checkpoint key or keys."""
        embed = f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": embed,
            "language_model.norm.weight": f"{HF_TEXT_PREFIX}.norm.weight",
            "lm_head.weight": embed if tie_word_embeddings else HF_LM_HEAD_KEY,
        }
        for i in range(num_hidden_layers):
            our = f"language_model.layers.{i}"
            hf = f"{HF_TEXT_PREFIX}.layers.{i}"
            mappings[f"{our}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{our}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"
            mappings[f"{our}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
            mappings[f"{our}.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )
            mappings[f"{our}.mlp.gate_proj_weight"] = f"{hf}.mlp.gate_proj.weight"
            mappings[f"{our}.mlp.up_proj_weight"] = f"{hf}.mlp.up_proj.weight"
            mappings[f"{our}.mlp.down_proj_weight"] = f"{hf}.mlp.down_proj.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the text decoder weights of this rank.

        The audio encoder, the projector and the LoRA adapter of the checkpoint
        are not read.
        """
        mappings = self.build_weight_mappings(
            len(self.language_model.layers), self.config.tie_word_embeddings
        )
        checkpoint = SafetensorsCheckpoint(
            resolve_checkpoint_dir(checkpoint_path, cache_dir), cache_dir
        )
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device, strict=False
        ).state_dict
        missing = set(mappings) - set(rank_sharded)
        if missing:
            raise KeyError(
                f"The checkpoint has no tensors for {sorted(missing)[:4]}. Use a "
                "Granite Speech checkpoint."
            )
        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.config.torch_dtype:
                rank_sharded[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
