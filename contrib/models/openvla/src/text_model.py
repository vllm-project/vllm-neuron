# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
OpenVLA Llama-2 language model (BF16)
=====================================

The language model of OpenVLA is Llama-2-7B: 32 layers, 32 query heads and 32
KV heads of width 128, a SiLU-gated MLP, RMSNorm, the default RoPE, no biases
and an untied LM head. This module is adapted from the BF16 path of the
plugin's Llama model (``vllm_neuron/model/llama3/model.py`` in vLLM Neuron
0.32.0.1.3.0), with the classes renamed. The kernel calls of the prefill and
decode paths are the same.

Changes from the Llama model:

- Default RoPE only. The Llama 3.1 "llama3" frequency scaling is removed.
- BF16 weights and a BF16 KV cache only. The quantized attention and MLP
  variants, the FP8 KV cache scales and the packed FP8 K layout are removed;
  ``factory.py`` rejects those settings.
- Plain TP with sequence parallelism (SP) for prefill. Decode context
  parallelism (DCP), attention / MLP / embedding data parallelism, LoRA,
  segmented prefill and the Eagle3 hidden-state taps are removed;
  ``factory.py`` rejects the settings that would need them.
- The prefill KV write maps pad slots (-1) to the null block through
  ``paged_slot_indices``.
- The backbone merges the image embeddings of the on-device encoder cache
  into the token embeddings at prefill (``merge_multimodal_embeddings``).

At more than one KV head per rank (TP 16 gives each rank 2 query heads and 2
KV heads), ``NF.attention_decode`` converts the shared block table and the
write slots to the per-head mapping of the decode kernel.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Model-specific code.
"""

from __future__ import annotations

import torch
from nkilib.core.utils.common_types import NormType
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_attention_tp_group,
    get_neuron_embedding_tp_group,
    get_neuron_mlp_tp_group,
)
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    with_rank_override,
)

from .config import OpenVLATextConfig

# Reserved top-level attn_metadata key: forward_decode caches the
# layer-invariant decode mask here on layer 0 and reuses it, so the graph holds
# one mask kernel. Every layer has the same mask geometry (full attention).
_DECODE_MASK_CACHE_KEY = "_cached_decode_mask"


def is_prefill_step(attn_metadata: dict) -> bool:
    """Return True for a prefill step, False for a decode step."""
    first = attn_metadata["layers.0.self_attn"]
    return first["max_query_len"] > first["decode_token_threshold"]


# =============================================================================
# Section 1: RMS Normalization
# =============================================================================


class OpenVLATextRMSNorm(nn.Module):
    """RMS normalization. <-- MODEL-SPECIFIC: Llama RMSNorm, no padding."""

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


# =============================================================================
# Section 2: Rotary Position Embedding (default RoPE)
# =============================================================================


class OpenVLATextRotaryEmbedding(nn.Module):
    """Rotary position embedding. <-- MODEL-SPECIFIC: default RoPE, theta 10000."""

    def __init__(self, config: OpenVLATextConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the cos and sin embeddings, both ``[T, head_dim]``."""
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# =============================================================================


class OpenVLATextAttention(nn.Module):
    """Multi-head attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across the TP ranks. KV heads are replicated when
      the TP degree is larger than the KV head count.
    - Prefill: all-gather the SP input, QKV projection with fused RoPE, KV
      cache write, flash attention, O projection, reduce-scatter.
    - Decode: the fused decode megakernel, then an all-reduce.
    """

    def __init__(self, config: OpenVLATextConfig, layer_idx: int):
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
        self.rank = self.tp_group.rank_in_group
        # The decode all-reduce group. At an attention DP degree of 1 it spans
        # the TP ranks, as in the Llama model.
        self.attn_tp_group = get_neuron_attention_tp_group()

        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"{self.num_attention_heads} attention heads do not divide by the "
                f"TP degree {self.world_size}. Use a TP degree that divides them."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size

        # >>> PARALLELISM: KV heads per rank (replicated when TP > KV heads) <<<
        if self.world_size >= self.num_key_value_heads:
            if self.world_size % self.num_key_value_heads != 0:
                raise ValueError(
                    f"The TP degree {self.world_size} is not a multiple of the "
                    f"{self.num_key_value_heads} KV heads."
                )
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            if self.num_key_value_heads % self.world_size != 0:
                raise ValueError(
                    f"{self.num_key_value_heads} KV heads do not divide by the TP "
                    f"degree {self.world_size}."
                )
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
            self.num_kv_replicas = 1
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV and O weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]
        self.o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        # KV caches, bound by bind_kv_cache().
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        """>>> PARALLELISM: TP sharding of the Q, K, V and O weights. <<<

        <-- MODEL-SPECIFIC: Llama stores separate Q, K and V weights, no bias.
        """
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
            self.o_proj_weight,
            with_rank_override(
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=self.o_proj_in_features,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                ),
                rank=self.rank,
            ),
        )

    # ── Forward dispatch ─────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict | None = None,
    ) -> torch.Tensor:
        """Run the prefill or the decode path, as the metadata says."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: SP gather (tp_group): S/TP -> S <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # ── Prefill path ─────────────────────────────────────────────────────

    def _write_paged_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write K and V ``[Nkv, T, Dh]`` to the paged cache at ``slot_mapping``.

        A pad slot (-1) and an out-of-range slot go to the null block.
        """
        blk_idx, pos_idx = paged_slot_indices(
            slot_mapping, block_size, self.v_cache.shape[0]
        )
        num_slots = slot_mapping.shape[0]
        nkh = self.num_key_value_heads_per_rank

        k_f = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_f = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        h_idx = torch.arange(nkh, dtype=torch.long, device=k.device).repeat_interleave(
            num_slots
        )
        index = (blk_idx.repeat(nkh), h_idx, pos_idx.repeat(nkh))
        self.v_cache.index_put_(index, v_f)
        self.k_cache.index_put_(index, k_f)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict | None = None,
    ) -> torch.Tensor:
        """Prefill: attention over the tokens of this step.

        Pipeline:
        1. QKV projection with fused RoPE  >>> PARALLELISM: TP-sharded heads <<<
        2. KV cache write                  >>> PARALLELISM: per-rank cache <<<
        3. Flash attention                 <-- MODEL-SPECIFIC: causal, no sinks
        4. O projection                    >>> PARALLELISM: reduce-scatter <<<

        A prompt prefills in one step: ``factory.py`` requires that one step
        holds ``max_model_len`` tokens and turns segmented prefill and prefix
        caching away, so the attention needs no cached context.
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        layer_name = f"layers.{self.layer_idx}.self_attn"
        if attn_metadata[layer_name].get("kv_segment_size"):
            raise NotImplementedError(
                "OpenVLA on Neuron does not support segmented prefill. Remove "
                "kv_segment_size_buckets from the neuron_config, and set "
                "--max-num-batched-tokens to --max-model-len."
            )
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]

        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]

        # ── Step 1: QKV projection with fused RoPE ───────────────────────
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

        # ── Step 2: KV cache write ───────────────────────────────────────
        self._write_paged_kv_cache(k, v, slot_mapping, block_size)

        # ── Step 3: flash attention ──────────────────────────────────────
        k = k.repeat_interleave(self.num_key_value_groups, dim=0)
        v = v.repeat_interleave(self.num_key_value_groups, dim=0)
        attn_output = NF.flash_attention(
            q.transpose(1, 2),  # [Nh, Dh, T]
            k.transpose(1, 2),  # [Nh, Dh, T]
            v,  # [Nh, T, Dh]
            scale=self.scaling,
            tp_q=False,
            tp_out=True,
            allow_vector_exp=False,
        )  # [Nh, Dh, T]

        # ── Step 4: O projection ─────────────────────────────────────────
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)  # [T, H]

        # >>> PARALLELISM: reduce-scatter back to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    # ── Decode path ──────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Decode: the fused megakernel for one token of each sequence.

        >>> PARALLELISM: the megakernel uses the TP-sharded weights; the
        O-projection partials are summed with an all-reduce. <<<
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        X = hidden_states.view(B, S_decode, hidden)

        # RoPE in the megakernel format: [T, Hd] -> [Hd/2, B, S]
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

        # <-- MODEL-SPECIFIC: causal mask, no sliding window. The mask is the
        # same for every layer, so layer 0 builds it and the others reuse it.
        attention_mask = attn_metadata.get(_DECODE_MASK_CACHE_KEY)
        if attention_mask is None:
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
            attn_metadata[_DECODE_MASK_CACHE_KEY] = attention_mask

        # The kernel writes K and V in place (update_cache=True). At more than
        # one KV head per rank it converts the shared block table and the
        # write slots to its per-head mapping.
        output = NF.attention_decode(
            X=X,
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
            fp8_packed=False,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: sum the O-projection partials <<<
        output = self.attn_tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 4: MLP
# =============================================================================


class OpenVLATextMLP(nn.Module):
    """SwiGLU MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - gate_proj, up_proj: hidden -> intermediate / TP on each rank
    - down_proj: intermediate / TP -> hidden on each rank
    - Prefill: all-gather the SP input, compute, reduce-scatter
    - Decode: compute, all-reduce

    <-- MODEL-SPECIFIC: silu(gate) * up, no bias.
    """

    def __init__(self, config: OpenVLATextConfig):
        super().__init__()
        # At an MLP DP degree of 1 this group spans the TP ranks, as in the
        # Llama model.
        self.mlp_tp_group = get_neuron_mlp_tp_group()
        self.mlp_tp_size = self.mlp_tp_group.world_size
        self.mlp_tp_rank = self.mlp_tp_group.rank_in_group
        if config.intermediate_size % self.mlp_tp_size != 0:
            raise ValueError(
                f"The MLP width {config.intermediate_size} does not divide by the "
                f"TP degree {self.mlp_tp_size}."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.mlp_tp_size

        shape_in = (config.hidden_size, self.intermediate_size_per_rank)
        self.gate_proj_weight = nn.Parameter(
            torch.empty(*shape_in, dtype=config.torch_dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(*shape_in, dtype=config.torch_dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        gate_up_loader = with_rank_override(
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.mlp_tp_size,
                is_storage_transposed=True,
            ),
            rank=self.mlp_tp_rank,
        )
        down_loader = with_rank_override(
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.mlp_tp_size,
                is_storage_transposed=True,
            ),
            rank=self.mlp_tp_rank,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # >>> PARALLELISM: all-gather the SP input for the full sequence <<<
        if is_prefill and self.mlp_tp_size > 1:
            hidden_states = self.mlp_tp_group.all_gather(hidden_states, dim=0)

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            norm_type=NormType.NO_NORM,
        )

        # >>> PARALLELISM: combine the TP shards <<<
        if is_prefill:
            if self.mlp_tp_size > 1:
                output = self.mlp_tp_group.reduce_scatter(output, dim=0)
        else:
            output = self.mlp_tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 5: Decoder Layer
# =============================================================================


class OpenVLATextDecoderLayer(nn.Module):
    """One decoder layer: RMSNorm -> attention -> residual -> RMSNorm -> MLP -> residual.

    >>> PARALLELISM: the prefill input arrives in the SP layout (T / TP tokens
    on each rank); the residual adds work on that layout. <<<
    """

    def __init__(self, config: OpenVLATextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = OpenVLATextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = OpenVLATextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = OpenVLATextAttention(config, layer_idx=layer_idx)
        self.mlp = OpenVLATextMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict | None = None,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        is_prefill = (
            attn_metadata[layer_name]["max_query_len"]
            > attn_metadata[layer_name]["decode_token_threshold"]
        )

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
        hidden_states = self.mlp(hidden_states, is_prefill=is_prefill)
        return residual + hidden_states


# =============================================================================
# Section 6: Backbone with the image-embedding merge
# =============================================================================


class OpenVLATextModel(nn.Module):
    """The Llama-2 backbone. It merges the image embeddings at prefill.

    >>> PARALLELISM: SP <<<
    During prefill each rank embeds and processes T / TP tokens, and the final
    hidden states are all-gathered. Decode runs every token on every rank.
    """

    def __init__(self, config: OpenVLATextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: vocab-sharded embedding <<<
        emb_tp_group = get_neuron_embedding_tp_group()
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=emb_tp_group.device_group,
        )
        set_weight_loader(
            self.embed_tokens.weight,
            with_rank_override(
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=self.embed_tokens.vocab_size_per_rank,
                    num_shards=self.embed_tokens.tp_size,
                    is_storage_transposed=False,
                ),
                rank=emb_tp_group.rank_in_group,
            ),
        )

        self.layers = nn.ModuleList(
            [
                OpenVLATextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = OpenVLATextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = OpenVLATextRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the backbone and return the final hidden states.

        Args:
            input_ids: ``[T]`` token ids.
            positions: ``[T]`` positions.
            attn_metadata: The per-layer attention metadata.
            rank: The TP rank tensor. The runner gives it, so the vocab-shard
                offsets stay runtime values and every rank shares one graph.
            encoder_embedding_buffer: The on-device encoder cache
                ``[num_blocks, block_size, hidden]``. Prefill only.
            encoder_slot_mapping: ``[T]`` int32 flat cache row of each
                position, or a value at or above ``num_blocks * block_size``
                for a text position. Prefill only.

        Returns:
            ``[T, hidden]``. At prefill, all-gathered over the SP ranks.
        """
        is_prefill = is_prefill_step(attn_metadata)

        # >>> PARALLELISM: VocabDimShardedEmbedding scatters the SP shard <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # <-- MODEL-SPECIFIC: the image embeddings replace the image tokens.
        # The merge reads only the positions of this SP rank.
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
