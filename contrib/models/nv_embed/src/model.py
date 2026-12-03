# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
NV-Embed FP16 Implementation
============================

Implementation of NV-Embed-v2 for the Neuron backend: a bidirectional Mistral
backbone (32 layers, 32 Q / 8 KV heads, head_dim 128), a latent attention head,
mean pooling and L2 normalization.

Data flow:

    tokens -> bidirectional Mistral (32 layers) -> final RMSNorm -> [T, 4096]
           -> latent cross attention (8 heads, head dimension 4096) + residual
           -> GEGLU feed forward + residual -> [T, 4096]
           -> vLLM MEAN pooler + L2 normalize (DispatchPooler)

Differences from a causal Mistral:
  - The backbone attention is bidirectional. Each token of a prompt attends to
    every real token of the same prompt. The HF code ignores ``sliding_window``,
    and so does this model.
  - The latent head is token-wise. Its keys and values come from 512 learned
    latents only, so the head never mixes tokens. The weight load folds
    ``latents``, ``norm_context`` and ``to_kv`` into constant key and value
    tensors.

Latent head sharding: each of the 8 heads has a head dimension of 4096. TP
shards every head along the head dimension, so one rank holds ``4096 / TP``
columns of each head. The rank computes partial scores. An all-reduce sums
them before the softmax.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code that other models can reuse.
  # <-- MODEL-SPECIFIC: ...    NV-Embed-specific code.

PARALLELISM SHARDING:
  TP-only: backbone heads and MLP intermediate sharded, SP in the prefill
  backbone, latent head dimension sharded.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import ActFnType, NormType
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import NVEmbedConfig
from .latent_attention import latent_attn_scores, latent_attn_softmax_pv


def _head_rows(
    weight, rank: int, num_heads: int, head_dim: int, shard: int, offset: int = 0
):
    """Return the rows of every head that belong to ``rank``, in head order.

    ``weight`` is a checkpoint slice of shape ``[offset + num_heads * head_dim, in]``.
    The result has shape ``[num_heads * shard, in]``.
    """
    rows = []
    for head in range(num_heads):
        start = offset + head * head_dim + rank * shard
        rows.append(weight[start : start + shard, :])
    return torch.cat(rows, dim=0)


def _head_cols(weight, rank: int, num_heads: int, head_dim: int, shard: int):
    """Return the columns of every head that belong to ``rank``, in head order."""
    cols = []
    for head in range(num_heads):
        start = head * head_dim + rank * shard
        cols.append(weight[:, start : start + shard])
    return torch.cat(cols, dim=1)


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: Mistral RMSNorm. The layer norms fuse into the QKV and MLP
#     kernels. Only the final norm uses this module.
# =============================================================================


class NVEmbedRMSNorm(nn.Module):
    """RMS normalization in float32."""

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


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: standard RoPE (rotate_half), rope_theta 10000.
# =============================================================================


class NVEmbedRotaryEmbedding(nn.Module):
    """Standard RoPE for the Mistral backbone."""

    def __init__(self, config: NVEmbedConfig):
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


# =============================================================================
# Section 3: Bidirectional attention
# Mixed: PARALLELISM (TP head sharding) +
#        MODEL-SPECIFIC (GQA, no bias, input RMSNorm fused into QKV, no causal mask)
# =============================================================================


class NVEmbedAttention(nn.Module):
    """Bidirectional multi-head attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across TP ranks. KV heads are replicated when
      the TP degree is larger than the KV head count.
    - The caller gives the full token set and does the collective on the
      partial output (reduce-scatter in prefill, all-reduce in decode).

    <-- MODEL-SPECIFIC:
    - The input RMSNorm is fused into the QKV kernel.
    - The attention is bidirectional inside one prompt. ``bound_min`` and
      ``bound_max`` give the KV range of each query.
    """

    def __init__(self, config: NVEmbedConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        self.rms_norm_eps = config.rms_norm_eps

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding <<<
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
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        # The runner binds the KV caches. The model writes them, but it never
        # reads them back, because each prompt runs in one prefill.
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

    def _write_kv_cache(
        self, k: torch.Tensor, v: torch.Tensor, attn_metadata: dict
    ) -> None:
        """Write the new K and V of shape ``[Nkv, T, Dh]`` into the paged cache.

        Padding slots (-1) go to the null block through ``paged_slot_indices``.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = self.num_key_value_heads_per_rank
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=k.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (block_indices.repeat(nkh), head_indices, position_indices.repeat(nkh))
        self.k_cache.index_put_(
            index, k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            index, v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_norm_weight: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Return the partial output projection of shape ``[T, H]`` for this rank.

        ``hidden_states`` is the full token set before the input RMSNorm.
        ``bound_min`` and ``bound_max`` have shape ``[1, T, 1]`` (int32).
        """
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]
        hidden_3d = hidden_states.unsqueeze(0)
        norm_weights = input_norm_weight.view(1, -1)

        # Step 1: fused input RMSNorm + QKV projection + RoPE
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_3d,
            qkv_weights=self.qkv_proj_weight,
            norm_weights=norm_weights,
            d_head=self.head_dim,
            eps=self.rms_norm_eps,
            norm_type=NormType.RMS_NORM,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim)
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)

        # Step 2: KV cache write (kept for the runner cache contract)
        self._write_kv_cache(k, v, attn_metadata)

        # Step 3: bidirectional attention inside the prompt
        k = k.repeat_interleave(self.num_key_value_groups, dim=0)
        v = v.repeat_interleave(self.num_key_value_groups, dim=0).contiguous()
        num_q = self.num_attention_heads_per_rank
        attn_output = NF.flash_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v,
            scale=self.scaling,
            causal_mask=False,
            tp_q=False,
            tp_out=True,
            bound_min=bound_min.expand(num_q, tokens, 1).contiguous(),
            bound_max=bound_max.expand(num_q, tokens, 1).contiguous(),
        )  # [Nq, Dh, T]

        # Step 4: output projection (partial sum on this rank)
        attn_output = attn_output.unsqueeze(0)  # [1, Nq, Dh, T]
        return NF.o_proj(attn_output, self.o_proj_weight, None).squeeze(0)


# =============================================================================
# Section 4: Dense MLP
# Mixed: PARALLELISM (TP intermediate sharding) +
#        MODEL-SPECIFIC (SiLU gate/up/down, no bias, RMSNorm fused into the kernel)
# =============================================================================


class NVEmbedMLP(nn.Module):
    """Dense SiLU MLP with TP intermediate sharding and a fused RMSNorm."""

    def __init__(self, config: NVEmbedConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rms_norm_eps = config.rms_norm_eps
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        dtype = config.torch_dtype
        hidden = config.hidden_size
        inter = self.intermediate_size_per_rank

        self.gate_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, hidden, dtype=dtype))

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=inter,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=inter,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self, hidden_states: torch.Tensor, norm_weight: torch.Tensor
    ) -> torch.Tensor:
        """Return the partial MLP output of shape ``[T, H]`` for this rank."""
        return NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            eps=self.rms_norm_eps,
            ln_w=norm_weight.view(1, -1),
            norm_type=NormType.RMS_NORM,
        )


# =============================================================================
# Section 5: Decoder Layer
# >>> PARALLELISM: SP in prefill (all-gather before, reduce-scatter after) <<<
# =============================================================================


class NVEmbedDecoderLayer(nn.Module):
    """One bidirectional Mistral layer: RMSNorm -> attention -> RMSNorm -> MLP."""

    def __init__(self, config: NVEmbedConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        # The kernels apply these norms. The modules hold the weights only.
        self.input_layernorm = NVEmbedRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = NVEmbedRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = NVEmbedAttention(config, layer_idx=layer_idx)
        self.mlp = NVEmbedMLP(config)

    def _gather(self, x: torch.Tensor, sp: bool) -> torch.Tensor:
        if sp and self.world_size > 1:
            return self.tp_group.all_gather(x, dim=0)
        return x

    def _reduce(self, x: torch.Tensor, sp: bool) -> torch.Tensor:
        if self.world_size == 1:
            return x
        if sp:
            return self.tp_group.reduce_scatter(x, dim=0)
        return self.tp_group.all_reduce(x)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
        attn_metadata: dict,
        sp: bool,
    ) -> torch.Tensor:
        """Run one layer. ``hidden_states`` is a token shard when ``sp`` is True."""
        attn_out = self.self_attn(
            self._gather(hidden_states, sp),
            self.input_layernorm.weight,
            position_embeddings,
            bound_min,
            bound_max,
            attn_metadata,
        )
        hidden_states = hidden_states + self._reduce(attn_out, sp)

        mlp_out = self.mlp(
            self._gather(hidden_states, sp), self.post_attention_layernorm.weight
        )
        return hidden_states + self._reduce(mlp_out, sp)


# =============================================================================
# Section 6: Backbone
# >>> PARALLELISM: SP during prefill — embed -> shard -> layers -> all-gather <<<
# =============================================================================


def is_prefill_step(attn_metadata: dict) -> bool:
    """Return True when the runner classifies the step as a prefill.

    Example:
        >>> meta = {"layers.0.self_attn": {"max_query_len": 1024,
        ...                                "decode_token_threshold": 1}}
        >>> is_prefill_step(meta)
        True
    """
    first = attn_metadata["layers.0.self_attn"]
    return first["max_query_len"] > first["decode_token_threshold"]


class NVEmbedBackbone(nn.Module):
    """Bidirectional Mistral backbone. It returns the full ``[T, H]`` after the final norm."""

    def __init__(self, config: NVEmbedConfig):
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
        self.layers = nn.ModuleList(
            [NVEmbedDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = NVEmbedRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = NVEmbedRotaryEmbedding(config)

    @staticmethod
    def attention_bounds(
        positions: torch.Tensor, is_prefill: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the KV range ``[bound_min, bound_max)`` of each query token.

        A prefill holds one prompt (the scheduler runs one prefill per step).
        Every token attends to the real tokens ``[0, n_real)``. The runner pads
        with the last real position, so ``n_real = max(positions) + 1``. A
        decode-classified step holds 1-token inputs only, so each token attends
        to itself.

        Returns two int32 tensors of shape ``[1, T, 1]``.
        """
        tokens = positions.shape[0]
        if is_prefill:
            n_real = (positions.max() + 1).to(torch.int32)
            bound_min = torch.zeros(
                (1, tokens, 1), dtype=torch.int32, device=positions.device
            )
            bound_max = n_real.view(1, 1, 1).expand(1, tokens, 1)
        else:
            idx = torch.arange(tokens, dtype=torch.int32, device=positions.device)
            bound_min = idx.view(1, tokens, 1)
            bound_max = (idx + 1).view(1, tokens, 1)
        return bound_min, bound_max

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = is_prefill_step(attn_metadata)
        # Prefill always uses SP. A decode-classified step keeps the full token set.
        sp = is_prefill and self.world_size > 1

        hidden_states = self.embed_tokens(input_ids, scatter_tokens=sp, rank=rank)

        # merge_prompt_embeds has no shape check: an unsharded operand would broadcast.
        if sp and inputs_embeds is not None and is_token_ids is not None:
            inputs_embeds = shard_select(inputs_embeds, 0, self.tp_group)
            is_token_ids = shard_select(is_token_ids, 0, self.tp_group)
        hidden_states = NF.merge_prompt_embeds(
            hidden_states, inputs_embeds, is_token_ids
        )

        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        bound_min, bound_max = self.attention_bounds(positions, is_prefill)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                position_embeddings,
                bound_min,
                bound_max,
                attn_metadata,
                sp,
            )

        hidden_states = self.norm(hidden_states)
        if sp:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 7: Latent attention head
# >>> PARALLELISM: TP shards the head dimension of the 8 cross heads <<<
# <-- MODEL-SPECIFIC: PreNorm cross attention over 512 latents + GEGLU FF
# =============================================================================


class NVEmbedLatentHead(nn.Module):
    """Latent cross attention and GEGLU feed forward, both with a residual.

    Per rank (TP=8): ``d_r = 512`` columns of each of the 8 heads, and
    ``2048`` columns of the 16384-wide GEGLU intermediate.

    The keys and values depend on the latents and the weights only. The weight
    load computes them once in float32:
    ``k = LN_ctx(latents) @ W_k^T`` and ``v = LN_ctx(latents) @ W_v^T``.
    """

    def __init__(self, config: NVEmbedConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        dtype = config.torch_dtype
        self.dtype = dtype

        self.dim = config.latent_dim
        self.num_heads = config.num_cross_heads
        self.head_dim = config.cross_dim_head
        self.num_latents = config.num_latents
        self.eps = config.layer_norm_eps
        self.scale = config.cross_dim_head**-0.5
        self.head_shard = self.head_dim // self.world_size
        self.inner_dim = self.num_heads * self.head_dim
        self.ff_inner = config.latent_dim * config.ff_mult
        self.ff_shard = self.ff_inner // self.world_size
        # o_proj needs a virtual head dimension of at most 128.
        self.o_proj_head_dim = min(128, self.head_shard)

        local_inner = self.num_heads * self.head_shard
        self.to_q_weight = nn.Parameter(torch.empty(self.dim, local_inner, dtype=dtype))
        self.norm_weight = nn.Parameter(torch.empty(self.dim, dtype=dtype))
        self.norm_bias = nn.Parameter(torch.empty(self.dim, dtype=dtype))
        self.latent_k_t = nn.Parameter(
            torch.empty(self.num_heads, self.head_shard, self.num_latents, dtype=dtype)
        )
        self.latent_v = nn.Parameter(
            torch.empty(self.num_heads, self.num_latents, self.head_shard, dtype=dtype)
        )
        self.to_out_weight = nn.Parameter(
            torch.empty(local_inner, self.dim, dtype=dtype)
        )

        self.ff_norm_weight = nn.Parameter(torch.empty(self.dim, dtype=dtype))
        self.ff_norm_bias = nn.Parameter(torch.empty(self.dim, dtype=dtype))
        self.ff_gate_weight = nn.Parameter(
            torch.empty(self.dim, self.ff_shard, dtype=dtype)
        )
        self.ff_up_weight = nn.Parameter(
            torch.empty(self.dim, self.ff_shard, dtype=dtype)
        )
        self.ff_gate_bias = nn.Parameter(torch.empty(1, self.ff_shard, dtype=dtype))
        self.ff_up_bias = nn.Parameter(torch.empty(1, self.ff_shard, dtype=dtype))
        self.ff_down_weight = nn.Parameter(
            torch.empty(self.ff_shard, self.dim, dtype=dtype)
        )
        self.ff_down_bias = nn.Parameter(torch.empty(self.dim, dtype=dtype))

        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        """>>> PARALLELISM: head-dimension sharding of the latent head weights. <<<"""
        nh, dh, dr = self.num_heads, self.head_dim, self.head_shard
        inner, fr = self.inner_dim, self.ff_shard

        # to_q: [inner, dim] -> rows of this rank for every head -> [dim, nh * dr]
        set_weight_loader(
            self.to_q_weight,
            SafetensorsWeightLoader(
                transform=lambda s, r: _head_rows(s[0], r, nh, dh, dr).T
            ),
        )
        # to_out: [dim, inner] -> columns of this rank -> [nh * dr, dim]
        set_weight_loader(
            self.to_out_weight,
            SafetensorsWeightLoader(
                transform=lambda s, r: _head_cols(s[0], r, nh, dh, dr).T
            ),
        )

        def fold_kv(slices, rank: int, value: bool) -> torch.Tensor:
            # slices: latents [S, dim], norm_context weight, bias, to_kv [2 * inner, dim]
            latents = slices[0][:].float()
            ctx = F.layer_norm(
                latents,
                (latents.shape[-1],),
                slices[1][:].float(),
                slices[2][:].float(),
                self.eps,
            )
            offset = inner if value else 0
            w = _head_rows(slices[3], rank, nh, dh, dr, offset=offset).float()
            kv = (ctx @ w.T).view(ctx.shape[0], nh, dr)  # [S, nh, dr]
            if value:
                return kv.permute(1, 0, 2)  # [nh, S, dr]
            return kv.permute(1, 2, 0)  # [nh, dr, S]

        set_weight_loader(
            self.latent_k_t,
            SafetensorsWeightLoader(transform=lambda s, r: fold_kv(s, r, False)),
        )
        set_weight_loader(
            self.latent_v,
            SafetensorsWeightLoader(transform=lambda s, r: fold_kv(s, r, True)),
        )

        # GEGLU: net.0 output = [x (first half) | gates (second half)].
        # out = x * gelu(gates), so gate = second half and up = first half.
        ff = self.ff_inner
        set_weight_loader(
            self.ff_up_weight,
            SafetensorsWeightLoader(
                transform=lambda s, r: s[0][r * fr : (r + 1) * fr, :].T
            ),
        )
        set_weight_loader(
            self.ff_gate_weight,
            SafetensorsWeightLoader(
                transform=lambda s, r: s[0][ff + r * fr : ff + (r + 1) * fr, :].T
            ),
        )
        set_weight_loader(
            self.ff_up_bias,
            SafetensorsWeightLoader(
                transform=lambda s, r: s[0][r * fr : (r + 1) * fr].view(1, -1)
            ),
        )
        set_weight_loader(
            self.ff_gate_bias,
            SafetensorsWeightLoader(
                transform=lambda s, r: s[0][ff + r * fr : ff + (r + 1) * fr].view(1, -1)
            ),
        )
        set_weight_loader(
            self.ff_down_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=fr,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return x
        return self.tp_group.all_reduce(x)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the latent head to the full ``[T, dim]`` token set."""
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]

        # Step 1: fused LayerNorm + to_q
        q = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.to_q_weight,
            norm_weights=self.norm_weight.view(1, -1),
            norm_b=self.norm_bias.view(1, -1),
            eps=self.eps,
            norm_type=NormType.LAYER_NORM,
        ).squeeze(0)
        q = q.view(tokens, self.num_heads, self.head_shard).transpose(
            0, 1
        )  # [N, T, dr]

        # Step 2: partial scores, then the sum over the head-dimension shards
        scores = latent_attn_scores(q, self.latent_k_t)  # [N, T, S] float32
        scores = self._all_reduce(scores)

        # Step 3: softmax over the latents, then PV for the local slice of v
        out = latent_attn_softmax_pv(scores, self.latent_v, self.scale)  # [N, T, dr]

        # Step 4: to_out. Row h * dr + j of to_out_weight matches column j of head h.
        dv = self.o_proj_head_dim
        out = (
            out.view(self.num_heads, tokens, self.head_shard // dv, dv)
            .permute(0, 2, 3, 1)
            .reshape(1, self.num_heads * self.head_shard // dv, dv, tokens)
        )
        attn = NF.o_proj(out, self.to_out_weight, None).squeeze(0)
        hidden_states = hidden_states + self._all_reduce(attn)

        # Step 5: fused LayerNorm + GEGLU feed forward
        ff = NF.mlp(
            hidden_states,
            self.ff_gate_weight,
            self.ff_up_weight,
            self.ff_down_weight,
            eps=self.eps,
            ln_w=self.ff_norm_weight.view(1, -1),
            act_fn=ActFnType.GELU,
            gate_b=self.ff_gate_bias,
            up_b=self.ff_up_bias,
            norm_b=self.ff_norm_bias.view(1, -1),
            norm_type=NormType.LAYER_NORM,
        )
        # The down bias is not sharded, so add it once after the all-reduce.
        ff = self._all_reduce(ff) + self.ff_down_bias
        return hidden_states + ff


def nv_embed_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
    """Return the map from each parameter name to its checkpoint key(s).

    The latent K/V parameters map to four keys, because the weight load folds
    the latents, ``norm_context`` and ``to_kv`` into one constant.
    """
    mappings: dict[str, str | list[str]] = {
        "embedding_model.embed_tokens.weight": "embedding_model.embed_tokens.weight",
        "embedding_model.norm.weight": "embedding_model.norm.weight",
    }
    for i in range(num_layers):
        p = f"embedding_model.layers.{i}"
        mappings[f"{p}.self_attn.qkv_proj_weight"] = [
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
        ]
        mappings[f"{p}.self_attn.o_proj_weight"] = f"{p}.self_attn.o_proj.weight"
        mappings[f"{p}.input_layernorm.weight"] = f"{p}.input_layernorm.weight"
        mappings[f"{p}.post_attention_layernorm.weight"] = (
            f"{p}.post_attention_layernorm.weight"
        )
        mappings[f"{p}.mlp.gate_proj_weight"] = f"{p}.mlp.gate_proj.weight"
        mappings[f"{p}.mlp.up_proj_weight"] = f"{p}.mlp.up_proj.weight"
        mappings[f"{p}.mlp.down_proj_weight"] = f"{p}.mlp.down_proj.weight"

    h = "latent_attention_model"
    b0 = f"{h}.cross_attend_blocks.0"
    b1 = f"{h}.cross_attend_blocks.1"
    kv_keys = [
        f"{h}.latents",
        f"{b0}.norm_context.weight",
        f"{b0}.norm_context.bias",
        f"{b0}.fn.to_kv.weight",
    ]
    mappings.update(
        {
            f"{h}.to_q_weight": f"{b0}.fn.to_q.weight",
            f"{h}.norm_weight": f"{b0}.norm.weight",
            f"{h}.norm_bias": f"{b0}.norm.bias",
            f"{h}.latent_k_t": list(kv_keys),
            f"{h}.latent_v": list(kv_keys),
            f"{h}.to_out_weight": f"{b0}.fn.to_out.weight",
            f"{h}.ff_norm_weight": f"{b1}.norm.weight",
            f"{h}.ff_norm_bias": f"{b1}.norm.bias",
            f"{h}.ff_gate_weight": f"{b1}.fn.net.0.weight",
            f"{h}.ff_up_weight": f"{b1}.fn.net.0.weight",
            f"{h}.ff_gate_bias": f"{b1}.fn.net.0.bias",
            f"{h}.ff_up_bias": f"{b1}.fn.net.0.bias",
            f"{h}.ff_down_weight": f"{b1}.fn.net.2.weight",
            f"{h}.ff_down_bias": f"{b1}.fn.net.2.bias",
        }
    )
    return mappings


# =============================================================================
# Section 8: Pooling model + weight loading
# =============================================================================


class NVEmbedForEmbedding(nn.Module):
    """NV-Embed-v2 for the pooling runner.

    ``forward`` returns the ``[T, H]`` output of the latent head. The runner
    ``_pool`` path applies the vLLM MEAN pooler and the L2 normalization. This
    matches the HF mean pooling over the attention mask, with no instruction.
    """

    is_pooling_model = True
    # The checkpoint's sentence-transformers pooling is the mean over the tokens.
    default_seq_pooling_type = "MEAN"
    # The backbone is bidirectional. vLLM then disables chunked prefill and
    # prefix caching, so each prompt runs in one prefill.
    attn_type = "encoder_only"

    def __init__(self, config: NVEmbedConfig):
        super().__init__()
        self.config = config
        self.embedding_model = NVEmbedBackbone(config)
        self.latent_attention_model = NVEmbedLatentHead(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        from vllm.config import get_current_vllm_config
        from vllm.model_executor.layers.pooler import DispatchPooler

        vllm_config = get_current_vllm_config()
        cache_dtype = getattr(vllm_config.cache_config, "cache_dtype", None)
        if (cache_dtype or "").startswith("fp8"):
            raise ValueError(
                f"kv_cache_dtype={cache_dtype!r} is not supported for NV-Embed. "
                "The model does not implement an FP8 KV cache. Use the default "
                "kv_cache_dtype (auto)."
            )
        # A process group without a model config (the component tests) calls
        # forward directly and does not use the pooler.
        self.pooler = None
        model_config = vllm_config.model_config
        if model_config is not None:
            pooler_config = model_config.pooler_config
            if pooler_config is None:
                raise ValueError(
                    "pooler_config is None. NV-Embed needs the pooling runner. "
                    "Launch with --runner pooling."
                )
            self.pooler = DispatchPooler.for_embedding(pooler_config)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Return the ``[T, H]`` latent head output before pooling."""
        hidden_states = self.embedding_model(
            input_ids,
            positions,
            attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )
        return self.latent_attention_model(hidden_states)

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> "NVEmbedForEmbedding":
        return cls(NVEmbedConfig.from_configs(hf_config, neuron_config))

    # ── KV Cache ──────────────────────────────────────────────────────────
    # The runner calls get_kv_spec and bind_kv_cache for every model. The
    # model writes the cache and never reads it.

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.embedding_model.layers):
            attn = layer.self_attn
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=attn.num_key_value_heads_per_rank,
                    head_size=attn.head_dim,
                    dtype=attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.embedding_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Bind a cache for every layer in get_kv_spec()."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight Loading ────────────────────────────────────────────────────

    def weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from each parameter name to its checkpoint key(s)."""
        return nv_embed_weight_mappings(len(self.embedding_model.layers))

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the backbone and the latent head from the HF checkpoint."""
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        load_result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.weight_mappings(), device
        )
        rank_sharded = load_result.state_dict
        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
