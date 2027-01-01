# SPDX-License-Identifier: Apache-2.0
"""IndicCanary composed model (BF16): FastConformer encoder and Transformer decoder.

The HF checkpoint is an encoder-decoder (Canary-style) ASR model. vLLM Neuron
serves it as a decoder with an audio prefix, the pattern of the Nemotron-Parse
contrib model proposed in vllm-project/vllm-neuron#246 (the decoder attention is
adapted from its ``src/model.py``). The prompt starts with ``N``
placeholders, one for each valid encoder row of the clip. The task prompt
follows.

``N`` changes with the clip length (about 12.5 rows per second). The graph
learns ``N`` of each request from the M-RoPE position channel of the V2 model
runner: ``get_mrope_input_positions`` gives the table ``t[a, p] = p - N`` and
the decode delta ``-N``, so in the graph

* ``text_pos = rotary_position_ids[0]`` is the decoder text position (0 for the
  first prompt token), which indexes the learned position table, and
* ``N = positions - text_pos`` for each token.

A padding token has position 0 and rotary position 0, so it gets ``N = 0``.

KV-cache layout (one paged cache for each decoder layer, ``layers.{i}.self_attn``):

- Rows with a position below ``N`` hold the cross-attention K/V. Prefill
  computes them from the encoder rows and writes them with the self K/V.
- Rows with a position of ``N`` or more hold the self-attention K/V.

Self-attention reads the rows in ``[N, pos]``. Cross-attention reads the rows in
``[0, N)``.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    IndicCanary specific.
"""

from __future__ import annotations

import logging
import time as _time

import torch
import torch.nn.functional as F
from nkilib.core.utils.common_types import ActFnType, NormType
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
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

from .config import IndicCanaryConfig, IndicCanaryDecoderConfig
from .encoder import (
    ROWS_PER_BLOCK,
    SUBSAMPLING_FACTOR,
    IndicCanaryAudioEncoder,
    encoder_rows_for_mel_len,
)
from .weight_loaders import fused_head_shard_loader

logger = logging.getLogger(__name__)

HF_DECODER_PREFIX = "model.decoder"
# The output layer runs in fp32: the final LayerNorm output stays fp32 and lm_head
# (bf16 weights cast to fp32) runs in fp32, so the logits are not rounded to bf16
# (quantum 0.0625-0.125 at |logit| 8-32) before the argmax. Near-tied tokens then
# follow the fp32 reference.
# Encoder graphs: -O1 with the transformer model type. Measured on one LNC2 core: the
# 4-block bucket runs in 13.3 ms against 48.6 ms with the runner's base arguments
# (modular flow, nested dynamic loops) at -O3, with the same encoder accuracy.
ENCODER_COMPILER_ARGS = ("--auto-cast=none", "-O1", "--model-type", "transformer")


def _layer_name(layer_idx: int) -> str:
    return f"layers.{layer_idx}.self_attn"


def _is_prefill(attn_metadata) -> bool:
    meta = attn_metadata[_layer_name(0)]
    return meta["max_query_len"] > meta["decode_token_threshold"]


def _layer_norm_fp32(norm: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """Apply ``norm`` in fp32 and round the result one time to the norm dtype."""
    out = F.layer_norm(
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


class IndicCanaryAttention(nn.Module):
    """NeMo MultiHeadAttention (self or cross) with a fused LayerNorm and QKV.

    >>> PARALLELISM: TP head sharding (nh / TP heads, MHA). Row-parallel
    output projection with an fp32 all-reduce. <<<

    <-- MODEL-SPECIFIC: HF divides q and k by d_k**0.25 each after the bias.
    The product equals one 1/sqrt(d_k) scale, so the kernels use that scale.
    Pre-LN with ``layer_norm_1`` (self) or ``layer_norm_2`` (cross). No RoPE.
    """

    def __init__(
        self, config: IndicCanaryDecoderConfig, layer_idx: int, is_cross: bool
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
                f"the TP size ({self.world_size})."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size
        self.num_kv_heads_per_rank = self.num_heads_per_rank
        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.q_size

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
        self.k_cache = None
        self.v_cache = None

    def _heads(self, t: torch.Tensor) -> torch.Tensor:
        """[T, nh * hd] -> [nh, T, hd]."""
        return t.view(t.shape[0], self.num_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

    def _out_proj(self, attn_output: torch.Tensor) -> torch.Tensor:
        """[nh, hd, T] -> [T, H] fp32. Then all-reduce and add the out bias."""
        output = NF.o_proj(attn_output.unsqueeze(0), self.o_weight, None).squeeze(0)
        return self._reduce_add_bias(output)

    def _reduce_add_bias(self, output: torch.Tensor) -> torch.Tensor:
        output = output.float()
        # >>> PARALLELISM: row-parallel output, all-reduce across TP <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.o_bias.float()

    def project_cross_kv(
        self, encoder_rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Give the cross-attention K/V ``[nh, S_enc, hd]`` of the encoder rows."""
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
        num_audio_rows: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
    ) -> torch.Tensor:
        """Causal self-attention on the text rows. Write the KV cache of the layer.

        Args:
            hidden_states: ``[T, H]`` residual stream (not normalized).
            positions: ``[T]`` int32. The prefill starts at position 0.
            attn_metadata: The runner attention metadata.
            num_audio_rows: ``[1]`` int32 ``N`` of the prefill request.
            cross_k: ``[nh, S_enc, hd]`` cross K. ``S_enc >= N``, ``T >= S_enc``.
            cross_v: ``[nh, S_enc, hd]`` cross V.
        """
        tokens = hidden_states.shape[0]
        nh = self.num_heads_per_rank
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

        # <-- MODEL-SPECIFIC: N is a tensor, so the row split is a select.
        # Rows [0, N) get the cross K/V, the other rows get the self K/V.
        pad = tokens - cross_k.shape[1]
        row = torch.arange(tokens, device=hidden_states.device, dtype=torch.int32)
        is_audio_row = (row < num_audio_rows).view(1, tokens, 1)
        k_write = torch.where(is_audio_row, F.pad(cross_k, (0, 0, 0, pad)), k)
        v_write = torch.where(is_audio_row, F.pad(cross_v, (0, 0, 0, pad)), v)

        meta = attn_metadata[_layer_name(self.layer_idx)]
        slot_mapping = meta["slot_mapping"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, meta["block_size"], self.k_cache.shape[0]
        )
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

        # A text row attends causally to the text rows only.
        pos = positions.to(torch.int32).view(1, tokens, 1)
        n = num_audio_rows.view(1, 1, 1)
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
        num_audio_rows: torch.Tensor,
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
        # The encoder rows at or after N are padding. The bounds mask them.
        bound_min = torch.zeros(
            nh, tokens, 1, dtype=torch.int32, device=hidden_states.device
        )
        bound_max = (bound_min + num_audio_rows.view(1, 1, 1)).to(torch.int32)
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
        num_audio_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Fused decode attention on the paged KV cache.

        Args:
            num_audio_rows: ``[B]`` ``N`` of each decode row (0 for a padding row).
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
        nkvh = self.num_kv_heads_per_rank
        x = _layer_norm_fp32(self.layer_norm, hidden_states).view(batch, 1, hidden)

        # <-- MODEL-SPECIFIC: a request row has a position above N > 0. A padding
        # row has position 0 and N = 0; it attends to its own token only.
        is_request = positions.view(1, batch) > 0
        audio_rows = torch.where(
            is_request, num_audio_rows.view(1, batch).to(torch.float32), 0.0
        ).to(torch.float32)
        if self.is_cross:
            attention_mask = NF.gen_attention_decode_mask(
                pos_ids=audio_rows,
                bs=batch,
                q_head=nh,
                s_active=1,
                s_prior=s_ctx,
                block_len=block_size,
                local_filled_slots=audio_rows,
                dcp_active_mask=(~is_request).to(torch.float32).view(batch),
                kv_heads=nkvh,
            )
        else:
            attention_mask = NF.gen_attention_decode_mask(
                pos_ids=positions.view(1, batch).to(torch.float32),
                bs=batch,
                q_head=nh,
                s_active=1,
                s_prior=s_ctx,
                start_pos=audio_rows,
                block_len=block_size,
                kv_heads=nkvh,
            )
        active_blocks_table = build_per_head_block_table(block_table, nkvh).to(
            torch.int32
        )
        output, k_new, v_new = NF.attention_decode(
            update_cache=False,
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
        if not self.is_cross:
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


class IndicCanaryMLP(nn.Module):
    """LayerNorm -> dense_in -> ReLU -> dense_out.

    >>> PARALLELISM: column-parallel dense_in, row-parallel dense_out. <<<
    """

    def __init__(self, config: IndicCanaryDecoderConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.decoder_ffn_dim % self.world_size != 0:
            raise ValueError(
                f"The decoder MLP size ({config.decoder_ffn_dim}) is not a multiple "
                f"of the TP size ({self.world_size})."
            )
        hidden = config.d_model
        inter = config.decoder_ffn_dim // self.world_size
        dtype = config.torch_dtype
        self.layer_norm = nn.LayerNorm(hidden, eps=config.layer_norm_eps, dtype=dtype)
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
        x = _layer_norm_fp32(self.layer_norm, hidden_states)
        # The fc1 bias is also the gate bias: the decode kernel reads its dtype.
        # With skip_gate the kernel does not add it.
        fc1_bias = self.fc1_bias.view(1, -1)
        output = NF.mlp(
            x,
            self.fc1_weight,
            self.fc1_weight,
            self.fc2_weight,
            skip_gate=True,
            act_fn=ActFnType.ReLU,
            gate_b=fc1_bias,
            up_b=fc1_bias,
            norm_type=NormType.NO_NORM,
            column_tiling=False,
        )
        output = output.float()
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.fc2_bias.float()


class IndicCanaryDecoderLayer(nn.Module):
    """Pre-LN decoder layer: self-attention, cross-attention, MLP (fp32 residual)."""

    def __init__(self, config: IndicCanaryDecoderConfig, layer_idx: int):
        super().__init__()
        self.self_attn = IndicCanaryAttention(config, layer_idx, is_cross=False)
        self.encoder_attn = IndicCanaryAttention(config, layer_idx, is_cross=True)
        self.mlp = IndicCanaryMLP(config)

    def forward(
        self,
        hidden_states,
        positions,
        attn_metadata,
        num_audio_rows,
        is_prefill,
        encoder_rows=None,
    ):
        hidden_states = hidden_states.float()
        if is_prefill:
            cross_k, cross_v = self.encoder_attn.project_cross_kv(encoder_rows)
            hidden_states = hidden_states + self.self_attn.forward_prefill_self(
                hidden_states,
                positions,
                attn_metadata,
                num_audio_rows,
                cross_k,
                cross_v,
            )
            hidden_states = hidden_states + self.encoder_attn.forward_prefill_cross(
                hidden_states, num_audio_rows, cross_k, cross_v
            )
        else:
            hidden_states = hidden_states + self.self_attn.forward_decode(
                hidden_states, positions, attn_metadata, num_audio_rows
            )
            hidden_states = hidden_states + self.encoder_attn.forward_decode(
                hidden_states, positions, attn_metadata, num_audio_rows
            )
        return hidden_states + self.mlp(hidden_states)


class IndicCanaryDecoderModel(nn.Module):
    """Token embedding + learned position table + LayerNorm, layers, final LayerNorm."""

    def __init__(self, config: IndicCanaryDecoderConfig, max_encoder_rows: int):
        super().__init__()
        self.config = config
        self.max_encoder_rows = max_encoder_rows
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        dtype = config.torch_dtype
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.d_model,
            dtype=dtype,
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
        # <-- MODEL-SPECIFIC: learned table, already divided by sqrt(d_model).
        self.pos_enc = nn.Parameter(
            torch.empty(config.max_target_positions, config.d_model, dtype=dtype)
        )
        self.embed_norm = nn.LayerNorm(
            config.d_model, eps=config.layer_norm_eps, dtype=dtype
        )
        self.layers = nn.ModuleList(
            IndicCanaryDecoderLayer(config, i) for i in range(config.decoder_layers)
        )
        self.final_norm = nn.LayerNorm(
            config.d_model, eps=config.layer_norm_eps, dtype=dtype
        )

    def _encoder_rows(
        self, hidden_states, encoder_embedding_buffer, encoder_slot_mapping
    ):
        """Give the encoder rows ``[S_enc, H]`` (``S_enc = max_encoder_rows``)."""
        num_rows = self.max_encoder_rows
        if hidden_states.shape[0] < num_rows:
            raise ValueError(
                f"The prefill length ({hidden_states.shape[0]}) is smaller than "
                f"max_encoder_rows ({num_rows}). Use a prefill bucket of at least "
                f"{num_rows} tokens."
            )
        if encoder_embedding_buffer is None or encoder_slot_mapping is None:
            return hidden_states.new_zeros(num_rows, hidden_states.shape[-1])
        merged, _ = NF.merge_multimodal_embeddings(
            torch.zeros_like(hidden_states),
            encoder_embedding_buffer,
            encoder_slot_mapping,
            rank=0,
        )
        return merged[:num_rows]

    def forward(
        self,
        input_ids,
        positions,
        text_positions,
        attn_metadata,
        rank=None,
        encoder_embedding_buffer=None,
        encoder_slot_mapping=None,
    ):
        is_prefill = _is_prefill(attn_metadata)
        # <-- MODEL-SPECIFIC: N of each token, from the M-RoPE side channel.
        audio_rows = (positions - text_positions).to(torch.int32)
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        encoder_rows = None
        if is_prefill:
            encoder_rows = self._encoder_rows(
                hidden_states, encoder_embedding_buffer, encoder_slot_mapping
            )
            # One prefill request: its first token is at position 0.
            num_audio_rows = audio_rows[0:1]
        else:
            num_audio_rows = audio_rows
        pos_idx = text_positions.clamp(0, self.config.max_target_positions - 1).to(
            torch.long
        )
        hidden_states = hidden_states + torch.index_select(self.pos_enc, 0, pos_idx)
        hidden_states = _layer_norm_fp32(self.embed_norm, hidden_states)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions,
                attn_metadata,
                num_audio_rows,
                is_prefill,
                encoder_rows=encoder_rows,
            )
        return F.layer_norm(
            hidden_states.float(),
            self.final_norm.normalized_shape,
            self.final_norm.weight.float(),
            self.final_norm.bias.float(),
            self.final_norm.eps,
        )


# =============================================================================
# Composed model
# =============================================================================


class IndicCanaryForConditionalGeneration(nn.Module):
    """Composed IndicCanary model: ``audio_tower`` encoder and the decoder.

    The model gives the encoder warmup hooks (``get_encoder``,
    ``build_encoder_synthetic_inputs``), ``embed_multimodal``, which writes the
    encoder rows of each clip into the on-device encoder cache, and
    ``get_mrope_input_positions`` (the per-request ``N`` side channel).
    """

    def __init__(self, config: IndicCanaryConfig):
        super().__init__()
        self.config = config
        self.decoder_config = dc = config.decoder_config
        # The runner compiles the encoder that it finds as ``audio_tower``.
        self.audio_tower = IndicCanaryAudioEncoder(config)
        self._logged_compiler_args: set[str] = set()
        self.language_model = IndicCanaryDecoderModel(dc, config.max_encoder_rows)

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
                f"The vocabulary size ({dc.vocab_size}) is not a multiple of the TP "
                f"size ({self.world_size})."
            )
        # >>> PARALLELISM: vocab-dim sharded lm_head (column parallel) <<<
        # <-- MODEL-SPECIFIC: tied to the token embedding, with its own bias.
        self.lm_head = neuron_nn.ColumnParallelLinear(
            dc.d_model,
            dc.vocab_size,
            bias=True,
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
        set_weight_loader(
            self.lm_head.bias,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=dc.vocab_size // self.world_size,
                num_shards=self.world_size,
            ),
        )
        self.sampler = (
            Sampler(
                self.on_device_sampling_config, process_group=self.tp_group.device_group
            )
            if self.on_device_sampling_config is not None
            else None
        )

    # ------------------------------------------------------------------
    # Compiler arguments
    # ------------------------------------------------------------------

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Decode graphs at ``-O3``; encoder graphs with ``ENCODER_COMPILER_ARGS``;
        prefill keeps the base level.

        The V2 runner applies this per graph when no optimization level is set
        explicitly ("per-graph compiler-args policy=on"). The encoder scope
        logs the arguments it gets.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type == "encoder":
            return list(ENCODER_COMPILER_ARGS)
        if graph_type == "decode":
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        if graph_type not in self._logged_compiler_args:
            self._logged_compiler_args.add(graph_type)
            logger.info(
                "[indic_transcribe compiler] %s graph args: %s",
                graph_type,
                "runner default (no _neuron_base_compiler_args)"
                if args is None
                else args,
            )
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
    ) -> IndicCanaryForConditionalGeneration:
        config = IndicCanaryConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ------------------------------------------------------------------
    # M-RoPE side channel
    # ------------------------------------------------------------------

    def get_mrope_input_positions(self, input_tokens, mm_features):
        """Give the ``[3, L]`` table ``p - N`` and the decode delta ``-N``."""
        num_rows = 0
        for feature in mm_features or []:
            if feature.mm_position.offset != 0:
                raise ValueError(
                    "The audio placeholders must start the prompt (offset 0), got "
                    f"offset {feature.mm_position.offset}."
                )
            num_rows += feature.mm_position.length
        length = len(input_tokens)
        text = torch.arange(length, dtype=torch.int64) - num_rows
        logger.debug(
            "[indic_transcribe mrope] prompt_len=%d N=%d text_pos=[%d..%d] delta=%d",
            length,
            num_rows,
            int(text[0]),
            int(text[-1]),
            -num_rows,
        )
        return text.unsqueeze(0).expand(3, length).clone(), -num_rows

    # ------------------------------------------------------------------
    # Encoder warmup
    # ------------------------------------------------------------------

    def get_encoder(self) -> nn.Module | None:
        return self.audio_tower

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Shape-only inputs of one bucket.

        ``bucket`` counts encoder-cache blocks of 32 rows: an encoder without
        ``vision_config`` counts its buckets in blocks, and the platform turns
        ``encoder_graph_shapes`` ``[[32, nb], ...]`` into the buckets ``nb``.
        """
        num_blocks = bucket
        t_mel = num_blocks * ROWS_PER_BLOCK * SUBSAMPLING_FACTOR
        n_mels = self.config.encoder_config.num_mel_bins
        return {
            "input_features": torch.zeros(
                1, n_mels, t_mel, dtype=torch.float32, device=device
            ),
            "feature_lens": torch.full((1,), t_mel, dtype=torch.int32, device=device),
            "write_block_ids": torch.zeros(
                num_blocks, dtype=torch.int64, device=device
            ),
        }

    def _bucket_blocks(self, mel_len: int) -> int:
        ec = self.config.encoder_config.neuron_config
        if ec.encoder_graph_shapes is not None:
            sizes = sorted(nb for _, nb in ec.encoder_graph_shapes)
        else:
            sizes = sorted(ec.num_encoder_input_buckets or [])
        for nb in sizes:
            if nb * ROWS_PER_BLOCK * SUBSAMPLING_FACTOR >= mel_len:
                return nb
        raise ValueError(
            f"A clip of {mel_len} mel frames does not fit the largest encoder "
            f"bucket ({sizes[-1]} blocks). Add a larger encoder_graph_shapes entry."
        )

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
        rotary_position_ids: torch.Tensor | None = None,
        **kwargs,
    ):
        if inputs_embeds is not None:
            raise NotImplementedError("IndicCanary does not support prompt embeddings.")
        positions = positions.to(torch.int32)
        if rotary_position_ids is not None:
            text_positions = rotary_position_ids[0, : positions.shape[0]].to(
                torch.int32
            )
        else:
            text_positions = positions
        hidden_states = self.language_model(
            input_ids,
            positions,
            text_positions,
            attn_metadata=attn_metadata,
            rank=rank,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        # fp32 output layer (in_out layout: the weight is [d_model, vocab / tp]).
        logits = (
            torch.matmul(hidden_states_for_logits, self.lm_head.weight.float())
            + self.lm_head.bias.float()
        )
        if not self.on_device_sampling_config:
            logits = self.tp_group.all_gather(logits, dim=1)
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
                raise KeyError(f"The KV cache for layer {name} is not initialized.")
            k_cache, v_cache = kv_caches[name][0], kv_caches[name][1]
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
        p = HF_DECODER_PREFIX
        tok = f"{p}.embedding.token_embedding.weight"
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": tok,
            "language_model.pos_enc": f"{p}.embedding.position_embedding.pos_enc",
            "language_model.embed_norm.weight": f"{p}.embedding.layer_norm.weight",
            "language_model.embed_norm.bias": f"{p}.embedding.layer_norm.bias",
            "language_model.final_norm.weight": f"{p}.final_layer_norm.weight",
            "language_model.final_norm.bias": f"{p}.final_layer_norm.bias",
            # <-- MODEL-SPECIFIC: lm_head.weight is tied to the token embedding.
            "lm_head.weight": tok,
            "lm_head.bias": "lm_head.bias",
        }
        for i in range(num_layers):
            ours, hf = f"language_model.layers.{i}", f"{p}.layers.{i}"
            for our_attn, hf_attn, ln in (
                ("self_attn", "first_sub_layer", "layer_norm_1"),
                ("encoder_attn", "second_sub_layer", "layer_norm_2"),
            ):
                mappings[f"{ours}.{our_attn}.qkv_weight"] = [
                    f"{hf}.{hf_attn}.{n}_net.weight" for n in ("query", "key", "value")
                ]
                mappings[f"{ours}.{our_attn}.qkv_bias"] = [
                    f"{hf}.{hf_attn}.{n}_net.bias" for n in ("query", "key", "value")
                ]
                mappings[f"{ours}.{our_attn}.o_weight"] = (
                    f"{hf}.{hf_attn}.out_projection.weight"
                )
                mappings[f"{ours}.{our_attn}.o_bias"] = (
                    f"{hf}.{hf_attn}.out_projection.bias"
                )
                mappings[f"{ours}.{our_attn}.layer_norm.weight"] = f"{hf}.{ln}.weight"
                mappings[f"{ours}.{our_attn}.layer_norm.bias"] = f"{hf}.{ln}.bias"
            mappings[f"{ours}.mlp.layer_norm.weight"] = f"{hf}.layer_norm_3.weight"
            mappings[f"{ours}.mlp.layer_norm.bias"] = f"{hf}.layer_norm_3.bias"
            mappings[f"{ours}.mlp.fc1_weight"] = f"{hf}.third_sub_layer.dense_in.weight"
            mappings[f"{ours}.mlp.fc1_bias"] = f"{hf}.third_sub_layer.dense_in.bias"
            mappings[f"{ours}.mlp.fc2_weight"] = (
                f"{hf}.third_sub_layer.dense_out.weight"
            )
            mappings[f"{ours}.mlp.fc2_bias"] = f"{hf}.third_sub_layer.dense_out.bias"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the decoder weights (FP32 checkpoint, cast to BF16), then the encoder."""
        dtype = self.decoder_config.torch_dtype
        mappings = self.build_decoder_weight_mappings(len(self.language_model.layers))
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device, strict=False
        ).state_dict
        missing = [name for name in mappings if name not in rank_sharded]
        if missing:
            raise RuntimeError(
                f"The checkpoint has no tensor for {len(missing)} decoder "
                f"parameters, for example {missing[:3]}."
            )
        for name, tensor in rank_sharded.items():
            if tensor.dtype != dtype:
                rank_sharded[name] = tensor.to(dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
        self.audio_tower.load_weights(checkpoint_path, torch.device(device))
        wrong = [
            f"{name} ({p.device})"
            for name, p in self.named_parameters()
            if p.is_meta or p.device.type != torch.device(device).type
        ]
        if wrong:
            raise RuntimeError(
                f"{len(wrong)} parameters are not on the {torch.device(device).type} "
                f"device after the weight load, for example {wrong[:3]}."
            )

    # ------------------------------------------------------------------
    # Audio path
    # ------------------------------------------------------------------

    def embed_multimodal(
        self,
        input_features=None,
        feature_lens=None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode each clip and write its rows into the on-device encoder cache.

        Args:
            input_features: ``[n, 128, T]`` fp32 mel, or a list of ``[128, T_i]``.
            feature_lens: ``[n]`` valid mel frames of each clip.
            encoder_cache: EncoderCacheBlocks (buffer, allocate).
            mm_hashes: One identifier for each clip.
        """
        if input_features is None or feature_lens is None:
            raise ValueError("embed_multimodal got no input_features / feature_lens.")
        if isinstance(input_features, torch.Tensor):
            clips = (
                list(input_features.unbind(0))
                if input_features.dim() == 3
                else [input_features]
            )
        else:
            clips = [c[0] if c.dim() == 3 else c for c in input_features]
        if isinstance(feature_lens, (list, tuple)):
            lens = [int(torch.as_tensor(v).reshape(-1)[0]) for v in feature_lens]
        else:
            lens = [int(v) for v in feature_lens.reshape(-1).tolist()]
        if mm_hashes is None or len(mm_hashes) != len(clips):
            raise ValueError(
                f"embed_multimodal needs one mm_hash for each clip; got "
                f"{0 if mm_hashes is None else len(mm_hashes)} for {len(clips)}."
            )
        device = next(self.audio_tower.parameters()).device
        t_start = _time.perf_counter()
        for mel, mel_len, mm_hash in zip(clips, lens, mm_hashes):
            num_rows = encoder_rows_for_mel_len(mel_len)
            nb = self._bucket_blocks(mel_len)
            t_mel = nb * ROWS_PER_BLOCK * SUBSAMPLING_FACTOR
            padded = torch.zeros(1, mel.shape[0], t_mel, dtype=torch.float32)
            padded[0, :, :mel_len] = mel[:, :mel_len].float()
            # Hold only the blocks that the N rows fill (ceil(N / 32)). The other
            # blocks of the bucket write to the scratch block, which never holds
            # an item, so a clip never keeps empty blocks.
            num_used = -(-num_rows // ROWS_PER_BLOCK)
            tokens_per_block = [
                min(ROWS_PER_BLOCK, num_rows - i * ROWS_PER_BLOCK)
                for i in range(num_used)
            ]
            block_ids = encoder_cache.allocate(mm_hash, tokens_per_block)
            write_ids = list(block_ids) + [encoder_cache.scratch_block_id] * (
                nb - num_used
            )
            logger.debug(
                "[indic_transcribe encoder] mm_hash=%s mel_len=%d N=%d bucket_blocks=%d "
                "t_mel=%d blocks=%s tokens_per_block=%s",
                mm_hash[:12],
                mel_len,
                num_rows,
                nb,
                t_mel,
                list(block_ids),
                tokens_per_block,
            )
            with self._scoped_compiler_args("encoder"):
                self.audio_tower(
                    input_features=padded.to(device),
                    feature_lens=torch.tensor([mel_len], dtype=torch.int32).to(device),
                    write_block_ids=torch.tensor(write_ids, dtype=torch.int64).to(
                        device
                    ),
                    encoder_cache_buffer=encoder_cache.buffer,
                )
        logger.debug(
            "[embed_multimodal] %d clips: %.1fms",
            len(clips),
            (_time.perf_counter() - t_start) * 1000,
        )
