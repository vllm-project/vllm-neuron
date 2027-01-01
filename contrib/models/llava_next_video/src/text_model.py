# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Llama text decoder of LLaVA-NeXT-Video (BF16, TP with SP in prefill).

Adapted from ``vllm_neuron/model/llama3/model.py`` of vLLM Neuron 0.32.0.1.3.0:
the RMSNorm, the RoPE, the attention, the MLP, the decoder layer and the
backbone. The differences:

- The RoPE implements the ``linear`` type (position interpolation) besides the
  default type. The 7B checkpoint uses linear scaling with factor 2.5.
- Only the BF16 TP path is kept. The quantized classes, LoRA, attention DP,
  MLP DP, embedding DP, DCP, the FP8 KV cache and segmented prefill are not
  in this file. The factory rejects the configs that would need them.
- The prefill KV cache write maps the slots through ``paged_slot_indices``, so
  a padding slot (-1) writes to the null block.
- The backbone merges the video embeddings from the on-device encoder cache
  into the prompt embeddings (``merge_multimodal_embeddings``).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Specific to the LLaVA-NeXT-Video text decoder.
"""

from __future__ import annotations

import torch
from torch import nn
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
)

from .config import LlavaNextVideoTextConfig

# Reserved top-level attn_metadata key: layer 0 caches the layer-invariant decode
# mask here and the other layers reuse it, so the graph holds one mask kernel.
_DECODE_MASK_CACHE_KEY = "_cached_decode_mask"


def is_prefill_step(attn_metadata, layer_name: str = "layers.0.self_attn") -> bool:
    """Return True when the step is a prefill (more tokens than a decode step)."""
    meta = attn_metadata[layer_name]
    return meta["max_query_len"] > meta["decode_token_threshold"]


# =============================================================================
# Section 1: RMS normalization
# =============================================================================


class LlavaNextVideoRMSNorm(nn.Module):
    """Llama RMSNorm, computed in FP32 and cast back to the input dtype."""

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
# Section 2: Rotary position embedding
# =============================================================================


class LlavaNextVideoRotaryEmbedding(nn.Module):
    """Llama RoPE (rotate-half layout) with the default or the linear scaling.

    <-- MODEL-SPECIFIC: linear scaling divides each inverse frequency by
    ``factor``. That is the same as a division of the positions by ``factor``,
    which is what the HF ``linear`` RoPE does.
    """

    def __init__(self, config: LlavaNextVideoTextConfig):
        super().__init__()
        self.rope_theta = config.rope_parameters["rope_theta"]
        self.head_dim = config.head_dim
        rope_type = config.rope_parameters.get("rope_type", "default")
        if rope_type == "linear":
            self.scaling_factor = float(config.rope_parameters["factor"])
        elif rope_type in (None, "default"):
            self.scaling_factor = 1.0
        else:
            raise NotImplementedError(
                f"rope_type {rope_type!r} is not supported. Use 'default' or 'linear'."
            )

    def compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        """Return the ``[head_dim / 2]`` inverse frequencies, with the scaling."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        return inv_freq / self.scaling_factor

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``cos`` and ``sin``, both ``[T, head_dim]``."""
        inv_freq = self.compute_inv_freq(device)  # [Hd/2]
        freqs = (inv_freq[:, None].float() @ position_ids[None, :].float()).transpose(
            0, 1
        )  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# =============================================================================


class LlavaNextVideoTextAttention(nn.Module):
    """Llama multi-head attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across the TP ranks. KV heads are replicated
      when the TP degree is larger than the KV head count.
    - Prefill: all-gather from SP -> QKV (fused RoPE) -> KV cache write ->
      flash attention -> O projection -> reduce-scatter back to SP.
    - Decode: the fused decode kernel (QKV, RoPE, attention, cache write and O
      projection), then an all-reduce of the O-projection partial sums.
    """

    def __init__(self, config: LlavaNextVideoTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group and head sharding <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"{self.num_attention_heads} attention heads do not divide by the "
                f"TP degree {self.world_size}."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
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

        # The KV caches are bound by bind_kv_cache() of the top-level model.
        self.k_cache = None
        self.v_cache = None

        # <-- MODEL-SPECIFIC: separate Q, K, V checkpoint weights, no bias.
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
        """Run the prefill or the decode path of this step."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        if not is_prefill_step(attn_metadata, layer_name):
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: SP gather (S / TP -> S) before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    # ── Prefill ─────────────────────────────────────────────────────────

    def write_paged_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write the K/V of this step to the paged cache at ``slot_mapping``.

        ``k`` and ``v`` are ``[nkh, T, Dh]``. ``paged_slot_indices`` sends a
        padding slot (-1) and any slot past the cache to the null block, so
        that the write never reaches the KV of a live sequence.
        """
        num_blocks = self.k_cache.shape[0]
        blk_idx, pos_idx = paged_slot_indices(slot_mapping, block_size, num_blocks)
        num_slots = slot_mapping.shape[0]
        nkh = self.num_key_value_heads_per_rank

        k_f = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_f = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        h_idx = torch.arange(nkh, dtype=torch.long, device=k.device).repeat_interleave(
            num_slots
        )
        index = (blk_idx.repeat(nkh), h_idx, pos_idx.repeat(nkh))
        self.k_cache.index_put_(index, k_f)
        self.v_cache.index_put_(index, v_f)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Prefill: full causal attention over the tokens of this step.

        The factory rejects a chunked prefill, so the step holds the whole
        prompt and attends to no cached context.
        """
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]

        # Step 1: QKV projection with the RoPE fused into the kernel.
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

        # Step 2: KV cache write (per-rank cache, TP-sharded KV heads).
        self.write_paged_kv_cache(k, v, slot_mapping, block_size)

        # Step 3: causal flash attention.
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

        # Step 4: O projection.
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)  # [T, H]

        # >>> PARALLELISM: reduce-scatter back to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    # ── Decode ──────────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Decode: the fused decode kernel, which also writes the new K/V.

        The kernel takes vLLM's shared ``[B, num_blocks]`` block table and the
        shared write slots. With more than one KV head on a rank it builds the
        per-head table and slots itself (``attention_decode``).
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode
        S_ctx = meta["max_blocks_per_seq"] * block_size

        X = hidden_states.to(self.dtype).view(B, S_decode, hidden)

        # RoPE in the kernel layout: [T, Hd] -> [Hd / 2, B, S].
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)
        sin_kernel = (
            sin[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)

        # The causal decode mask is the same for every layer: build it once.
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

        # >>> PARALLELISM: fused decode kernel with TP-sharded weights <<<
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
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: sum the O-projection partials across TP <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 4: MLP
# =============================================================================


class LlavaNextVideoTextMLP(nn.Module):
    """SwiGLU MLP with the intermediate dimension sharded across TP.

    >>> PARALLELISM: prefill all-gathers from SP and reduce-scatters back;
    decode all-reduces the down-projection partial sums. <<<
    """

    def __init__(self, config: LlavaNextVideoTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The text intermediate size {config.intermediate_size} does not "
                f"divide by the TP degree {self.world_size}."
            )
        isr = config.intermediate_size // self.world_size
        self.intermediate_size_per_rank = isr
        dtype = config.torch_dtype
        self.gate_proj_weight = nn.Parameter(
            torch.empty(config.hidden_size, isr, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(config.hidden_size, isr, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(isr, config.hidden_size, dtype=dtype)
        )
        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=isr,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=isr,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        # NF.mlp defaults to the SiLU-gated (SwiGLU) MLP.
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


# =============================================================================
# Section 5: Decoder layer
# =============================================================================


class LlavaNextVideoDecoderLayer(nn.Module):
    """Pre-norm Llama layer: RMSNorm -> attention -> add -> RMSNorm -> MLP -> add."""

    def __init__(self, config: LlavaNextVideoTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = LlavaNextVideoRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = LlavaNextVideoRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = LlavaNextVideoTextAttention(config, layer_idx=layer_idx)
        self.mlp = LlavaNextVideoTextMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_prefill = is_prefill_step(
            attn_metadata, f"layers.{self.layer_idx}.self_attn"
        )
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states),
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(
            self.post_attention_layernorm(hidden_states), is_prefill=is_prefill
        )
        return residual + hidden_states


# =============================================================================
# Section 6: Backbone
# =============================================================================


class LlavaNextVideoTextModel(nn.Module):
    """Llama backbone that merges the video embeddings in prefill.

    >>> PARALLELISM: SP <<<
    In prefill, the vocab-sharded embedding gives each rank ``T / TP`` tokens.
    The merge writes the cached video embeddings into the rows of this rank,
    and the final norm output is all-gathered back to ``T`` tokens.
    """

    def __init__(self, config: LlavaNextVideoTextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: vocab-sharded embedding <<<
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
                LlavaNextVideoDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = LlavaNextVideoRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = LlavaNextVideoRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = is_prefill_step(attn_metadata)

        # >>> PARALLELISM: the embedding scatters the tokens for SP in prefill <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # <-- MODEL-SPECIFIC: write the cached video embeddings into the rows of
        # the video tokens. A text position reads no cache row.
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

        # >>> PARALLELISM: SP all-gather back to the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states
