# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Nemotron-Parse composed model (BF16).

Top-level ``NemotronParseForConditionalGeneration``: RADIO image encoder with
the Nemotron-Parse neck (``radio_encoder.py``) and an MBart decoder.

The HF checkpoint is an encoder-decoder model. vLLM Neuron serves it as a
decoder with an image prefix. The prompt starts with ``N = 3201`` placeholder
tokens, one for each encoder output row. The text prompt follows.

KV-cache layout (one paged cache for each decoder layer, ``layers.{i}.self_attn``):

- Rows with a position below ``N`` hold the cross-attention K/V. Prefill
  computes them from the encoder rows and writes them with the self K/V.
- Rows with a position of ``N`` or more hold the self-attention K/V.

Self-attention reads the rows in ``[N, pos]``. Cross-attention reads the rows in
``[0, N)``. The decoder has no position embedding (NoPE), so the absolute
position of a text token has no numerical effect.

The decoder also computes its layers on the placeholder rows during prefill.
No text row reads these results, so the cost is compute only.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Nemotron-Parse specific.

PARALLELISM SHARDING:
  TP:  Decoder heads (16 / TP) and the MLP intermediate dimension are sharded.
       Each rank has one KV head for each Q head (MHA).
       The lm_head is sharded on the vocabulary.
  No SP: the prefill sequence is replicated on each rank. The 3201 image rows
       make the prompt long, but the decoder width is 1024, so the activations
       are small.
"""

from __future__ import annotations

import logging
import time as _time

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import ActFnType, NormType
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    build_per_head_block_table,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import NemotronParseConfig, NemotronParseDecoderConfig
from .radio_encoder import NemotronParseRadioEncoder
from .weight_loaders import fused_head_shard_loader

logger = logging.getLogger(__name__)

# HF checkpoint prefixes.
HF_DECODER_PREFIX = "decoder"
HF_LM_HEAD_KEY = "lm_head.weight"

# Decoder checkpoint keys that the model does not load, with the reason.
# - embed_positions: the HF decoder forward does not read this table (NoPE).
DECODER_SKIPPED_KEYS = ("decoder.embed_positions.weight",)


def _layer_name(layer_idx: int) -> str:
    return f"layers.{layer_idx}.self_attn"


def _is_prefill(attn_metadata) -> bool:
    meta = attn_metadata[_layer_name(0)]
    return meta["max_query_len"] > meta["decode_token_threshold"]


def _layer_norm_fp32(norm: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """Apply ``norm`` in fp32 and round the result one time to the norm dtype."""
    out = nn.functional.layer_norm(
        x.float(),
        norm.normalized_shape,
        norm.weight.float(),
        norm.bias.float(),
        norm.eps,
    )
    return out.to(norm.weight.dtype)


# =============================================================================
# Decoder
# =============================================================================


class NemotronParseAttention(nn.Module):
    """MBart attention (self or cross) with a fused LayerNorm and QKV projection.

    >>> PARALLELISM: TP head sharding. Each rank has nh / TP Q heads and the same
    number of KV heads. The output projection is row-parallel with an all-reduce. <<<

    <-- MODEL-SPECIFIC:
    - Separate q/k/v/out projections with bias. The loader fuses q/k/v.
    - Pre-LN (``*_layer_norm`` is a LayerNorm with bias).
    - No RoPE, no QK norm.
    - Cross-attention: Q comes from the decoder rows. K/V come from the encoder
      rows. Both attention kinds of one layer share the KV cache of the layer.
    """

    def __init__(
        self, config: NemotronParseDecoderConfig, layer_idx: int, is_cross: bool
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_cross = is_cross
        self.dtype = config.torch_dtype
        self.hidden_size = config.d_model
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.num_heads = config.decoder_attention_heads

        # >>> PARALLELISM: TP group and head sharding <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"The decoder head count ({self.num_heads}) is not a multiple of "
                f"the TP size ({self.world_size}). Use a TP size that divides "
                "the head count."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size
        self.num_kv_heads_per_rank = self.num_heads_per_rank
        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.q_size

        # Fused [Q | K | V] for this rank, stored as [in, out].
        self.qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * self.q_size, dtype=self.dtype)
        )
        self.qkv_bias = nn.Parameter(torch.empty(3 * self.q_size, dtype=self.dtype))
        self.o_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )
        self.o_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=self.dtype))
        self.layer_norm = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=self.dtype
        )

        set_weight_loader(
            self.qkv_weight, fused_head_shard_loader(self.q_size, is_weight=True)
        )
        set_weight_loader(
            self.qkv_bias, fused_head_shard_loader(self.q_size, is_weight=False)
        )
        set_weight_loader(
            self.o_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.q_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

        # The KV cache of the layer. bind_kv_cache sets it.
        self.k_cache = None
        self.v_cache = None

    # ── Shared helpers ────────────────────────────────────────────────────

    def _heads(self, t: torch.Tensor) -> torch.Tensor:
        """[T, nh * hd] -> [nh, T, hd]."""
        tokens = t.shape[0]
        return t.view(tokens, self.num_heads_per_rank, self.head_dim).transpose(0, 1)

    def _out_proj(self, attn_output: torch.Tensor) -> torch.Tensor:
        """[nh, hd, T] -> [T, H] fp32. Then all-reduce and add the out bias."""
        output = NF.o_proj(attn_output.unsqueeze(0), self.o_weight, None).squeeze(0)
        return self._reduce_add_bias(output)

    def _reduce_add_bias(self, output: torch.Tensor) -> torch.Tensor:
        """Sum the TP partials and add the out bias in fp32. Give fp32.

        A bf16 sum rounds at each reduction step, and the error increases with
        the TP size. The decoder layer keeps the residual stream in fp32.
        """
        output = output.float()
        # >>> PARALLELISM: row-parallel output, all-reduce across TP <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.o_bias.float()

    def project_cross_kv(
        self, encoder_rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Give the cross-attention K/V ``[nh, S_enc, hd]`` of the encoder rows."""
        if not self.is_cross:
            raise RuntimeError("project_cross_kv applies to cross-attention only.")
        kv = NF.qkv_proj(
            hidden=encoder_rows.to(self.dtype).unsqueeze(0),
            qkv_weights=self.qkv_weight[:, self.q_size :],
            norm_type=NormType.NO_NORM,
            bias=self.qkv_bias[self.q_size :].view(1, -1),
        ).squeeze(0)
        k, v = torch.tensor_split(kv, [self.kv_size], dim=-1)
        return self._heads(k), self._heads(v)

    # ── Prefill ───────────────────────────────────────────────────────────

    def forward_prefill_self(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata,
        num_image_tokens: int,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
    ) -> torch.Tensor:
        """Causal self-attention on the text rows. Write the KV cache of the layer.

        Args:
            hidden_states: ``[T, H]`` residual stream (not normalized).
            positions: ``[T]`` int32. The prefill starts at position 0.
            attn_metadata: The runner attention metadata.
            num_image_tokens: ``N``. The first text position.
            cross_k: ``[nh, S_enc, hd]`` cross-attention K, ``S_enc >= N``.
            cross_v: ``[nh, S_enc, hd]`` cross-attention V.

        Returns:
            ``[T, H]`` attention output.
        """
        tokens = hidden_states.shape[0]
        nh, n = self.num_heads_per_rank, num_image_tokens

        qkv = NF.qkv_proj(
            hidden=hidden_states.to(self.dtype).unsqueeze(0),
            qkv_weights=self.qkv_weight,
            norm_weights=self.layer_norm.weight.view(1, -1),
            eps=self.layer_norm.eps,
            norm_type=NormType.LAYER_NORM,
            bias=self.qkv_bias.view(1, -1),
            norm_b=self.layer_norm.bias.view(1, -1),
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, [self.q_size, 2 * self.q_size], dim=-1)
        q, k, v = self._heads(q), self._heads(k), self._heads(v)

        # Write the KV cache. Rows [0, N) get the cross K/V, and the other rows
        # get the self K/V. The prefill starts at position 0, so the row index
        # equals the position.
        meta = attn_metadata[_layer_name(self.layer_idx)]
        slot_mapping = meta["slot_mapping"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, meta["block_size"], self.k_cache.shape[0]
        )
        k_write = torch.cat([cross_k[:, :n], k[:, n:]], dim=1)
        v_write = torch.cat([cross_v[:, :n], v[:, n:]], dim=1)
        head_idx = torch.arange(
            nh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_idx = block_indices.repeat(nh)
        pos_idx = position_indices.repeat(nh)
        self.k_cache.index_put_(
            (block_idx, head_idx, pos_idx),
            k_write.reshape(-1, self.head_dim).to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (block_idx, head_idx, pos_idx),
            v_write.reshape(-1, self.head_dim).to(self.v_cache.dtype),
        )

        # <-- MODEL-SPECIFIC: a text row attends causally to the text rows only.
        # The placeholder rows give no input to the result.
        pos = positions.to(torch.int32).view(1, tokens, 1)
        bound_min = torch.where(pos >= n, n, 0).to(torch.int32).repeat(nh, 1, 1)
        bound_max = torch.full_like(bound_min, tokens)

        attn_output = NF.flash_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v,
            scale=self.scaling,
            causal_mask=True,
            tp_q=False,
            tp_out=True,
            bound_min=bound_min,
            bound_max=bound_max,
        )
        return self._out_proj(attn_output)

    def forward_prefill_cross(
        self,
        hidden_states: torch.Tensor,
        num_image_tokens: int,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-attention of each row to the ``N`` encoder rows."""
        tokens = hidden_states.shape[0]
        nh = self.num_heads_per_rank
        q = NF.qkv_proj(
            hidden=hidden_states.to(self.dtype).unsqueeze(0),
            qkv_weights=self.qkv_weight[:, : self.q_size],
            norm_weights=self.layer_norm.weight.view(1, -1),
            eps=self.layer_norm.eps,
            norm_type=NormType.LAYER_NORM,
            bias=self.qkv_bias[: self.q_size].view(1, -1),
            norm_b=self.layer_norm.bias.view(1, -1),
        ).squeeze(0)
        q = self._heads(q)

        # The encoder rows after N are cache-block padding. The bounds mask them.
        bound_min = torch.zeros(
            nh, tokens, 1, dtype=torch.int32, device=hidden_states.device
        )
        bound_max = torch.full_like(bound_min, num_image_tokens)
        attn_output = NF.flash_attention(
            q.transpose(1, 2),
            cross_k.transpose(1, 2),
            cross_v,
            scale=self.scaling,
            causal_mask=False,
            tp_q=False,
            tp_out=True,
            bound_min=bound_min,
            bound_max=bound_max,
        )
        return self._out_proj(attn_output)

    # ── Decode ────────────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata,
        num_image_tokens: int,
    ) -> torch.Tensor:
        """Fused decode attention (NKI megakernel) on the paged KV cache.

        Self-attention writes the new K/V into the cache and attends to the
        rows ``[N, pos]``. Cross-attention does not write the cache and attends
        to the rows ``[0, N)``.
        """
        meta = attn_metadata[_layer_name(self.layer_idx)]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        s_ctx = meta["max_blocks_per_seq"] * block_size

        batch = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        s_decode = tokens // batch
        if tokens != batch * s_decode or s_decode != 1:
            raise ValueError(
                f"The decode token count ({tokens}) is not one token for each "
                f"sequence ({batch}). Disable speculative decoding for this model."
            )
        nh = self.num_heads_per_rank

        # LayerNorm in torch. The decode kernel fuses RMSNorm only. Compute it
        # in fp32 and round one time, as the fused prefill QKV kernel does.
        x = _layer_norm_fp32(self.layer_norm, hidden_states).view(batch, 1, hidden)
        nkvh = self.num_kv_heads_per_rank

        # A decode row of a request has a position above N. A padding row of
        # the decode batch has a position below N, and it gets bounds that
        # keep its attention finite: it attends to its own token only. A NaN in
        # a padding row can reach the other rows through the sampler.
        is_request = positions.view(1, batch) >= num_image_tokens
        image_rows = torch.where(is_request, float(num_image_tokens), 0.0).to(
            torch.float32
        )
        if self.is_cross:
            # <-- MODEL-SPECIFIC: for a request row, the prior slots below N are
            # valid and the active token is masked. ``local_filled_slots`` sets
            # the prior bound, and ``dcp_active_mask`` gates the active token
            # (0 for a request row, 1 for a padding row).
            attention_mask = NF.gen_attention_decode_mask(
                pos_ids=image_rows,
                bs=batch,
                q_head=nh,
                s_active=1,
                s_prior=s_ctx,
                block_len=block_size,
                local_filled_slots=image_rows,
                dcp_active_mask=(~is_request).to(torch.float32).view(batch),
                kv_heads=nkvh,
            )
        else:
            # Causal self-attention on the rows [N, pos] of a request row: N is
            # the window start.
            attention_mask = NF.gen_attention_decode_mask(
                pos_ids=positions.view(1, batch).to(torch.float32),
                bs=batch,
                q_head=nh,
                s_active=1,
                s_prior=s_ctx,
                start_pos=image_rows,
                block_len=block_size,
                kv_heads=nkvh,
            )

        # Per-head 3D block table with the 4D cache, as the decode kernel reads it.
        active_blocks_table = build_per_head_block_table(block_table, nkvh).to(
            torch.int32
        )

        common = dict(
            X=x,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_weight,
            bias_qkv=self.qkv_bias.view(1, -1),
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=None,
            sin=None,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            W_out=self.o_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )
        # The kernel also computes K/V for the active token. Cross-attention
        # masks it and does not write it.
        output, k_new, v_new = NF.attention_decode(update_cache=False, **common)
        if not self.is_cross:
            # Write the new K/V with a torch scatter, as the prefill does, and
            # not in the kernel. The cross-attention kernel reads the same cache
            # in this graph.
            # K/V: [d_head, B * kv_heads, 1] or [d_head, B, kv_heads, 1].
            scatter_new_kv(
                self.k_cache,
                self.v_cache,
                k_new.reshape(self.head_dim, batch, nkvh, s_decode),
                v_new.reshape(batch, nkvh, s_decode, self.head_dim),
                slot_mapping,
                block_size,
                nkvh,
                self.head_dim,
            )

        return self._reduce_add_bias(output.reshape(tokens, hidden))


class NemotronParseMLP(nn.Module):
    """MBart MLP: LayerNorm -> fc1 -> exact GELU -> fc2.

    >>> PARALLELISM: column-parallel fc1, row-parallel fc2, all-reduce. <<<
    """

    def __init__(self, config: NemotronParseDecoderConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.decoder_ffn_dim % self.world_size != 0:
            raise ValueError(
                f"The decoder MLP size ({config.decoder_ffn_dim}) is not a "
                f"multiple of the TP size ({self.world_size})."
            )
        hidden = config.d_model
        inter = config.decoder_ffn_dim // self.world_size
        dtype = config.torch_dtype
        self.final_layer_norm = nn.LayerNorm(
            hidden, eps=config.layer_norm_eps, dtype=dtype
        )
        self.fc1_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dtype))
        self.fc1_bias = nn.Parameter(torch.empty(inter, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(inter, hidden, dtype=dtype))
        self.fc2_bias = nn.Parameter(torch.empty(hidden, dtype=dtype))

        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=inter,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0, shard_size=inter, num_shards=self.world_size
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=inter,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Give the fp32 MLP output. ``hidden_states`` is the fp32 residual."""
        x = _layer_norm_fp32(self.final_layer_norm, hidden_states)
        # <-- MODEL-SPECIFIC: non-gated MLP with bias and exact GELU. The gate
        # weight argument is not used when skip_gate is True.
        # Also give the fc1 bias as the gate bias. The nkilib decode kernel
        # reads the dtype of the gate bias to allocate the up bias tile, and a
        # gate bias of None fails at trace time. When skip_gate is True, the
        # kernel and the torch fallback do not add the gate bias.
        fc1_bias = self.fc1_bias.view(1, -1)
        output = NF.mlp(
            x,
            self.fc1_weight,
            self.fc1_weight,
            self.fc2_weight,
            skip_gate=True,
            act_fn=ActFnType.GELU,
            gate_b=fc1_bias,
            up_b=fc1_bias,
            norm_type=NormType.NO_NORM,
            column_tiling=False,
        )
        # Sum the TP partials and add the bias in fp32, as the attention does.
        output = output.float()
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.fc2_bias.float()


class NemotronParseDecoderLayer(nn.Module):
    """MBart pre-LN decoder layer: self-attention, cross-attention, MLP."""

    def __init__(self, config: NemotronParseDecoderConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = NemotronParseAttention(config, layer_idx, is_cross=False)
        self.encoder_attn = NemotronParseAttention(config, layer_idx, is_cross=True)
        self.mlp = NemotronParseMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata,
        num_image_tokens: int,
        is_prefill: bool,
        encoder_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Keep the residual stream in fp32 and give an fp32 result. HF rounds
        # after each of the 3 residual adds in bf16. These roundings and the TP
        # partial sums made the bf16 decode error larger than the HF bf16 error.
        # The decoder model rounds the stream one time, after the last layer.
        hidden_states = hidden_states.float()
        if is_prefill:
            cross_k, cross_v = self.encoder_attn.project_cross_kv(encoder_rows)
            hidden_states = hidden_states + self.self_attn.forward_prefill_self(
                hidden_states,
                positions,
                attn_metadata,
                num_image_tokens,
                cross_k,
                cross_v,
            )
            hidden_states = hidden_states + self.encoder_attn.forward_prefill_cross(
                hidden_states, num_image_tokens, cross_k, cross_v
            )
        else:
            hidden_states = hidden_states + self.self_attn.forward_decode(
                hidden_states, positions, attn_metadata, num_image_tokens
            )
            hidden_states = hidden_states + self.encoder_attn.forward_decode(
                hidden_states, positions, attn_metadata, num_image_tokens
            )
        return hidden_states + self.mlp(hidden_states)


class NemotronParseDecoderModel(nn.Module):
    """MBart decoder backbone (NoPE, scaled embedding, embedding LayerNorm)."""

    def __init__(self, config: NemotronParseDecoderConfig, num_image_tokens: int):
        super().__init__()
        self.config = config
        self.num_image_tokens = num_image_tokens
        self.embed_scale = config.embed_scale

        # >>> PARALLELISM: TP group and vocab-sharded embedding <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.d_model,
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

        eps = config.layer_norm_eps
        dtype = config.torch_dtype
        self.layernorm_embedding = nn.LayerNorm(config.d_model, eps=eps, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                NemotronParseDecoderLayer(config, layer_idx)
                for layer_idx in range(config.decoder_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(config.d_model, eps=eps, dtype=dtype)

    def _encoder_rows(
        self,
        hidden_states: torch.Tensor,
        encoder_embedding_buffer: torch.Tensor | None,
        encoder_slot_mapping: torch.Tensor | None,
    ) -> torch.Tensor:
        """Give the encoder rows ``[S_enc, H]`` for the cross K/V.

        The merge writes the encoder rows into the placeholder positions of a
        zero tensor. ``S_enc`` is the encoder cache block size, so the
        cross-attention key length is fixed. The rows after ``N`` are zeros or
        padding. The cross-attention bounds mask them.
        """
        num_rows = (
            encoder_embedding_buffer.shape[1]
            if encoder_embedding_buffer is not None
            else self.num_image_tokens
        )
        if hidden_states.shape[0] < num_rows:
            raise ValueError(
                f"The prefill length ({hidden_states.shape[0]}) is smaller than the "
                f"encoder block ({num_rows}). Each prompt starts with "
                f"{self.num_image_tokens} image placeholders. Set the prefill "
                f"bucket and --max-model-len to a minimum of {num_rows}."
            )
        if encoder_embedding_buffer is None or encoder_slot_mapping is None:
            return hidden_states.new_zeros(num_rows, hidden_states.shape[-1])
        # No SP, so each rank holds the full sequence: the merge rank is 0.
        merged, _ = NF.merge_multimodal_embeddings(
            torch.zeros_like(hidden_states),
            encoder_embedding_buffer,
            encoder_slot_mapping,
            rank=0,
        )
        return merged[:num_rows]

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata)

        hidden_states = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        encoder_rows = None
        if is_prefill:
            encoder_rows = self._encoder_rows(
                hidden_states, encoder_embedding_buffer, encoder_slot_mapping
            )

        # <-- MODEL-SPECIFIC: MBart scaled embedding, then the embedding LayerNorm.
        hidden_states = self.layernorm_embedding(hidden_states * self.embed_scale)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions,
                attn_metadata,
                self.num_image_tokens,
                is_prefill,
                encoder_rows=encoder_rows,
            )
        # The layers give an fp32 residual stream. Round it one time here.
        return _layer_norm_fp32(self.layer_norm, hidden_states)


# =============================================================================
# Composed model
# =============================================================================


class NemotronParseForConditionalGeneration(nn.Module):
    """Composed Nemotron-Parse model: RADIO encoder, neck, and MBart decoder.

    The model gives the encoder warmup hooks of the runner (``get_encoder`` and
    ``build_encoder_synthetic_inputs``) and ``embed_multimodal``, which writes
    the encoder rows of each image into the on-device encoder cache.
    """

    def __init__(self, config: NemotronParseConfig):
        super().__init__()
        self.config = config
        self.decoder_config = config.decoder_config
        dc = config.decoder_config

        # The runner looks up the image encoder as ``visual``.
        self.visual = NemotronParseRadioEncoder(config.encoder_config)
        self.language_model = NemotronParseDecoderModel(dc, config.num_image_tokens)

        # >>> PARALLELISM: TP group (lm_head and logits gather) <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = dc.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        if dc.vocab_size % self.world_size != 0:
            raise ValueError(
                f"The vocabulary size ({dc.vocab_size}) is not a multiple of the "
                f"TP size ({self.world_size}). Use a TP size that divides it."
            )
        # >>> PARALLELISM: vocab-dim sharded lm_head (column parallel) <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            dc.d_model,
            dc.vocab_size,
            bias=False,
            dtype=dc.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        transposed = self.lm_head.weight_layout == "in_out"
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=1 if transposed else 0,
                shard_size=dc.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=transposed,
                pad_dim=0 if transposed else 1,
                padded_size=dc.d_model,
                unpadded_size=dc.d_model,
            ),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )
        else:
            self.sampler = None

    # ------------------------------------------------------------------
    # Compiler arguments (per-graph neuronx-cc policy)
    # ------------------------------------------------------------------

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc arguments.

        The decode graph and the encoder graph compile at ``-O3``. Prefill
        keeps the base level. An explicit ``--optimization-level`` from the
        caller wins, so the runner does not call this policy.

        Example:
            >>> model.compiler_args_for("decode", None, ["-O1"])  # doctest: +SKIP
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
    ) -> "NemotronParseForConditionalGeneration":
        """Build the composed model from the HF config and the NeuronConfigs."""
        config = NemotronParseConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ------------------------------------------------------------------
    # Encoder warmup
    # ------------------------------------------------------------------

    def get_encoder(self) -> nn.Module | None:
        """Give the image encoder that warmup compiles and calls."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Give shape-only inputs for the encoder forward.

        The encoder takes one image of the fixed processor size, so each bucket
        gives the same shape. The runner adds ``encoder_cache_buffer``. The
        inputs match the ``embed_multimodal`` call, so the traced graph has the
        cache write.
        """
        ec = self.config.encoder_config
        return {
            "pixel_values": torch.zeros(
                1,
                3,
                ec.image_height,
                ec.image_width,
                dtype=ec.torch_dtype,
                device=device,
            ),
            "write_block_ids": torch.zeros(1, dtype=torch.int64, device=device),
        }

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
        """Run one prefill step or one decode step and give logits or tokens."""
        if inputs_embeds is not None:
            raise NotImplementedError(
                "Nemotron-Parse does not support prompt embeddings. Send token "
                "prompts with an image."
            )
        positions = positions.to(torch.int32)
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

        gathered_logits = None
        if self._gather_logits and self.on_device_sampling_config is not None:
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
            attn = layer.self_attn
            layers.append(
                LayerSpec(
                    name=_layer_name(i),
                    num_kv_heads=attn.num_kv_heads_per_rank,
                    head_size=attn.head_dim,
                    dtype=attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.language_model.layers):
            name = _layer_name(i)
            if name not in kv_caches:
                raise KeyError(
                    f"The KV cache for layer {name} is not initialized. "
                    "Call bind_kv_cache() before the first forward pass."
                )
            k_cache, v_cache = kv_caches[name][0], kv_caches[name][1]
            # The self-attention and the cross-attention of a layer share one
            # cache. See the module docstring for the row layout.
            for attn in (layer.self_attn, layer.encoder_attn):
                attn.k_cache = k_cache
                attn.v_cache = v_cache

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_decoder_weight_mappings(
        cls, num_layers: int
    ) -> dict[str, str | list[str]]:
        """Map each decoder parameter name to its checkpoint key or keys."""
        p = HF_DECODER_PREFIX
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{p}.embed_tokens.weight",
            "language_model.layernorm_embedding.weight": f"{p}.layernorm_embedding.weight",
            "language_model.layernorm_embedding.bias": f"{p}.layernorm_embedding.bias",
            "language_model.layer_norm.weight": f"{p}.layer_norm.weight",
            "language_model.layer_norm.bias": f"{p}.layer_norm.bias",
            "lm_head.weight": HF_LM_HEAD_KEY,
        }
        for i in range(num_layers):
            ours, hf = f"language_model.layers.{i}", f"{p}.layers.{i}"
            for our_attn, hf_attn in (
                ("self_attn", "self_attn"),
                ("encoder_attn", "encoder_attn"),
            ):
                mappings[f"{ours}.{our_attn}.qkv_weight"] = [
                    f"{hf}.{hf_attn}.{n}_proj.weight" for n in ("q", "k", "v")
                ]
                mappings[f"{ours}.{our_attn}.qkv_bias"] = [
                    f"{hf}.{hf_attn}.{n}_proj.bias" for n in ("q", "k", "v")
                ]
                mappings[f"{ours}.{our_attn}.o_weight"] = (
                    f"{hf}.{hf_attn}.out_proj.weight"
                )
                mappings[f"{ours}.{our_attn}.o_bias"] = f"{hf}.{hf_attn}.out_proj.bias"
                mappings[f"{ours}.{our_attn}.layer_norm.weight"] = (
                    f"{hf}.{hf_attn}_layer_norm.weight"
                )
                mappings[f"{ours}.{our_attn}.layer_norm.bias"] = (
                    f"{hf}.{hf_attn}_layer_norm.bias"
                )
            mappings[f"{ours}.mlp.final_layer_norm.weight"] = (
                f"{hf}.final_layer_norm.weight"
            )
            mappings[f"{ours}.mlp.final_layer_norm.bias"] = (
                f"{hf}.final_layer_norm.bias"
            )
            mappings[f"{ours}.mlp.fc1_weight"] = f"{hf}.fc1.weight"
            mappings[f"{ours}.mlp.fc1_bias"] = f"{hf}.fc1.bias"
            mappings[f"{ours}.mlp.fc2_weight"] = f"{hf}.fc2.weight"
            mappings[f"{ours}.mlp.fc2_bias"] = f"{hf}.fc2.bias"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the decoder weights, then the encoder weights.

        The checkpoint is FP32. The loader casts each tensor to BF16. The
        encoder uses its own TP group. It loads on ``device``, so the runner
        does not copy CPU views of transposed weights to the device.
        """
        dtype = self.decoder_config.torch_dtype
        mappings = self.build_decoder_weight_mappings(len(self.language_model.layers))
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        # strict=False: the encoder parameters have no mapping here. The encoder
        # loader below loads them with a strict check.
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        ).state_dict
        missing = [name for name in mappings if name not in rank_sharded]
        if missing:
            raise RuntimeError(
                f"The checkpoint has no tensor for {len(missing)} decoder "
                f"parameters, for example {missing[:3]}. Use the original "
                "Nemotron-Parse checkpoint."
            )
        for name, tensor in rank_sharded.items():
            if tensor.dtype != dtype:
                rank_sharded[name] = tensor.to(dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

        cpu_mode = torch.device(device).type == "cpu"
        self.visual.load_weights(checkpoint_path, device=device, cpu_mode=cpu_mode)
        self._check_loaded_parameters(torch.device(device))

    def _check_loaded_parameters(self, device: torch.device) -> None:
        """Make sure that each parameter has a value on ``device`` after the load.

        A parameter that stays on the meta device, or on a different device
        type, has no correct value in the compiled graph. Find it here, at
        load time, and not as NaN logits at the first forward.
        """
        wrong = [
            f"{name} ({p.device})"
            for name, p in self.named_parameters()
            if p.is_meta or p.device.type != device.type
        ]
        if wrong:
            raise RuntimeError(
                f"{len(wrong)} parameters are not on the {device.type} device after "
                f"the weight load, for example {wrong[:3]}. Add a checkpoint mapping "
                "for each parameter."
            )

    # ------------------------------------------------------------------
    # Image path
    # ------------------------------------------------------------------

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor] | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode each image and write its rows into the on-device encoder cache.

        Args:
            pixel_values: ``[num_images, 3, H, W]`` normalized pixels, or a list
                of ``[3, H, W]`` tensors.
            encoder_cache: EncoderCacheBlocks (buffer, allocate).
            mm_hashes: One identifier for each image, in image order.
        """
        if pixel_values is None:
            raise ValueError(
                "embed_multimodal got no pixel_values. Send one image with each "
                "Nemotron-Parse prompt."
            )
        images = (
            list(pixel_values)
            if isinstance(pixel_values, list)
            else list(
                pixel_values.unbind(0) if pixel_values.dim() == 4 else [pixel_values]
            )
        )
        if mm_hashes is None or len(mm_hashes) != len(images):
            raise ValueError(
                f"embed_multimodal needs one mm_hash for each image. It got "
                f"{0 if mm_hashes is None else len(mm_hashes)} hashes for "
                f"{len(images)} images."
            )
        ec = self.config.encoder_config
        num_rows = ec.num_output_tokens
        device = next(self.visual.parameters()).device
        t_start = _time.perf_counter()
        for image, mm_hash in zip(images, mm_hashes):
            if image.dim() == 3:
                image = image.unsqueeze(0)
            # Cast on the host first. Then copy to the device. The processor gives
            # fp32 pixels on the host, and a Neuron host-to-device copy cannot
            # change the dtype.
            image = image.to(dtype=ec.torch_dtype).to(device)
            block_ids = encoder_cache.allocate(mm_hash, [num_rows])
            write_block_ids = torch.tensor(block_ids, dtype=torch.int64)
            with self._scoped_compiler_args("encoder"):
                self.visual(
                    pixel_values=image,
                    encoder_cache_buffer=encoder_cache.buffer,
                    write_block_ids=write_block_ids.to(device),
                )
        logger.debug(
            "[embed_multimodal] %d images: %.1fms",
            len(images),
            (_time.perf_counter() - t_start) * 1000,
        )
