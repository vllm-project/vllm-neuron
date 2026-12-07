# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
LFM2 BF16 Implementation
========================

Native Neuron implementation of LFM2 (``Lfm2ForCausalLM``). The structure
follows the Qwen3 model of ``vllm_neuron/model/qwen3``.

Supported parallelism: TP, SP.
Reference model: LiquidAI/LFM2-1.2B (16 layers: 10 short-conv layers and 6
attention layers, 32Q/8KV GQA, head_dim 64, tied embeddings).

Key differences from Qwen3:
  - The layer stack is hybrid. A layer has a short-conv mixer or an attention
    mixer. ``config.layer_types`` selects the mixer.
  - The short-conv mixer is ``out_proj(C * conv(B * x))``, where ``B``, ``C``
    and ``x`` come from one ``in_proj``. The conv is depthwise and causal with
    kernel size ``conv_L_cache``.
  - The short-conv mixer keeps ``B * x`` for each token in a paged key-only
    cache (``LayerSpec(key_only=True)``), with the same block size as the
    attention KV cache. A prefill chunk or a decode step reads the ``K - 1``
    values before its first token from that cache.
  - Attention applies per-head ``q_layernorm`` / ``k_layernorm`` before RoPE,
    the same as Qwen3. The output projection is ``out_proj``.
  - The MLP is ``w2(silu(w1 x) * w3 x)``.
  - The final norm is ``embedding_norm``. The LM head shares the embedding weight.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code, shared with other models.
  # <-- MODEL-SPECIFIC: ...    LFM2-specific code.
"""

import logging

import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group
from transformers import PretrainedConfig

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import NormType
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

import vllm_neuron.nn as neuron_nn
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding

from .config import ATTENTION_LAYER, CONV_LAYER, Lfm2Config
from .short_conv import short_conv

logger = logging.getLogger(__name__)


def attention_layer_name(layer_idx: int) -> str:
    return f"layers.{layer_idx}.self_attn"


def conv_layer_name(layer_idx: int) -> str:
    return f"layers.{layer_idx}.conv"


def mixer_layer_name(config: Lfm2Config, layer_idx: int) -> str:
    if config.layer_types[layer_idx] == CONV_LAYER:
        return conv_layer_name(layer_idx)
    return attention_layer_name(layer_idx)


def _is_decode(attn_metadata: dict, layer_name: str) -> bool:
    meta = attn_metadata[layer_name]
    return meta["max_query_len"] <= meta["decode_token_threshold"]


def check_tp_size(config: Lfm2Config, world_size: int) -> None:
    """Stop with a clear error when the TP size does not shard the model evenly.

    The Q heads, the conv channels (``hidden_size``), the MLP width and the
    LM head rows split evenly over the ranks. The KV heads split evenly, or each
    KV head is replicated on a whole number of ranks.

    Raises:
        ValueError: The TP size does not divide one of these sizes.

    Example:
        >>> check_tp_size(Lfm2Config(), 8)
    """
    sizes = {
        "num_attention_heads": config.num_attention_heads,
        "hidden_size": config.hidden_size,
        "MLP intermediate size": config.mlp_intermediate_size,
        "vocab_size": config.vocab_size,
    }
    for name, size in sizes.items():
        if size % world_size != 0:
            raise ValueError(
                f"TP size {world_size} does not divide the LFM2 {name} ({size}). "
                f"Use a TP size that divides {size}."
            )
    kv_heads = config.num_key_value_heads
    if world_size >= kv_heads:
        if world_size % kv_heads != 0:
            raise ValueError(
                f"TP size {world_size} is not a multiple of the {kv_heads} KV "
                f"heads, so the KV heads cannot be replicated evenly."
            )
    elif kv_heads % world_size != 0:
        raise ValueError(
            f"TP size {world_size} does not divide the {kv_heads} KV heads."
        )


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: LFM2 uses standard RMSNorm (weight * normed, fp32 compute).
# =============================================================================


class Lfm2RMSNorm(nn.Module):
    """RMS Normalization — standard, no padding."""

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
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: standard RoPE (rotate_half), rope_theta = 1_000_000.
# =============================================================================


class Lfm2RotaryEmbedding(nn.Module):
    """Standard RoPE for LFM2."""

    def __init__(self, config: Lfm2Config):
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
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (GQA, QK-norm per head before RoPE, no bias)
# =============================================================================


class Lfm2Attention(nn.Module):
    """Multi-head attention with TP head sharding and per-head QK-norm.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather → QKV → norm → RoPE → attn → out_proj → reduce-scatter
    - Decode: fused megakernel → all-reduce

    <-- MODEL-SPECIFIC:
    - GQA: 32 Q heads / 8 KV heads, head_dim 64
    - Per-head q_layernorm / k_layernorm applied BEFORE RoPE
    - No attention bias, no sinks, no sliding window
    """

    def __init__(self, config: Lfm2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = attention_layer_name(layer_idx)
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

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = self.num_attention_heads * self.head_dim // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # <-- MODEL-SPECIFIC: Per-head QK-norm (on head_dim, not hidden_size)
        self.q_layernorm = Lfm2RMSNorm(self.head_dim, config.norm_eps, self.dtype)
        self.k_layernorm = Lfm2RMSNorm(self.head_dim, config.norm_eps, self.dtype)

        # KV caches bound externally. The BF16 path does not scale the cache.
        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of QKV and out_proj weights. <<<
        <-- MODEL-SPECIFIC: Separate Q, K, V (no bias). HF stores transposed.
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
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.num_attention_heads * self.head_dim // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # ── Forward dispatch ──────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict | None = None,
    ) -> torch.Tensor:
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<"""
        if _is_decode(attn_metadata, self.layer_name):
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # ── Prefill path ──────────────────────────────────────────────────────

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: Fused QKV projection + pre-RoPE QK-norm + RoPE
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
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_layernorm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_layernorm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_layernorm.weight.view(1, -1),
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Reshape to per-head layout: [T, Nh, Dh] → [Nh, T, Dh]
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
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        cached_seq_len = meta.get("cached_seq_len")
        kv_segment_size = meta.get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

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

        # Step 3: Attention — no sinks, no sliding window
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

        # Step 4: Output projection
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """>>> PARALLELISM: Fused megakernel with TP. <<<
        <-- MODEL-SPECIFIC: The QKV kernel applies the QK-norm and RoPE. The
        megakernel RMSNorm needs d_head 128, and LFM2 has d_head 64. Thus the
        megakernel gets the finished QKV and an identity W_qkv. The o_proj
        runs outside the megakernel (W_out=None).
        """
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens = hidden_states.shape[0]
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"Decode token count ({tokens}) is not a multiple of the batch size "
            f"({B}). Check the decode bucket configuration."
        )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank

        # Step 1: Fused QKV projection + pre-RoPE QK-norm + RoPE. This is the
        # same NKI kernel call as in prefill, on all B * S_decode tokens.
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0).to(self.dtype),
            sin_cache=sin.unsqueeze(0).to(self.dtype),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_layernorm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_layernorm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_layernorm.weight.view(1, -1),
        ).squeeze(0)
        qkv_size = qkv.shape[-1]
        X = qkv.view(B, S_decode, qkv_size)
        # An identity matmul in the megakernel keeps the QKV values exact.
        W_identity = torch.eye(qkv_size, dtype=self.dtype, device=qkv.device)

        # At nkh > 1 the decode kernel folds the KV heads into the batch. The
        # mask is built for the same geometry (kv_heads of the cache layout).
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

        if nkh > 1:
            # GQA with more than one KV head on a rank keeps the 4D cache and
            # passes vLLM's shared 2D block table. attention_decode builds the
            # per-head table of the kernel from it.
            active_blocks_table = block_table.to(torch.int32)
            k_cache, v_cache = self.k_cache, self.v_cache
        else:
            # nkh == 1: squeeze the head axis for the 3D cache + 2D table layout.
            active_blocks_table = block_table.to(torch.int32)
            k_cache = self.k_cache.squeeze(1)
            v_cache = self.v_cache.squeeze(1)

        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=qkv_size,
            rmsnorm_X_enabled=False,
            W_qkv=W_identity,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=None,
            sin=None,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=None,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        if nkh > 1:
            # K_new is [d_head, B, kv_heads, S] (or [d_head, B * kv_heads, S],
            # the same element order). One view gives the 4D layout of
            # scatter_new_kv.
            scatter_new_kv(
                self.k_cache,
                self.v_cache,
                K_new.reshape(self.head_dim, B, nkh, S_decode),
                V_new,
                slot_mapping,
                block_size,
                nkh,
                self.head_dim,
            )
        else:
            block_indices, position_indices = paged_slot_indices(
                slot_mapping, block_size, self.k_cache.shape[0]
            )
            k_new_flat = (
                K_new.permute(1, 2, 0)
                .reshape(B, nkh, S_decode, self.head_dim)
                .transpose(0, 1)
                .reshape(-1, self.head_dim)
            )
            v_new_flat = V_new.transpose(0, 1).reshape(-1, self.head_dim)
            head_indices = torch.zeros_like(block_indices)
            self.k_cache.index_put_(
                (block_indices, head_indices, position_indices),
                k_new_flat.to(self.k_cache.dtype),
            )
            self.v_cache.index_put_(
                (block_indices, head_indices, position_indices),
                v_new_flat.to(self.v_cache.dtype),
            )

        # Step 3: Output projection. The megakernel returns the attention
        # output as [B, q_heads, d_head, S_decode].
        attn_flat = output.permute(0, 3, 1, 2).reshape(
            B * S_decode, self.num_attention_heads_per_rank * self.head_dim
        )
        output = torch.matmul(attn_flat.to(self.dtype), self.o_proj_weight)

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: Short convolution
# Mixed: PARALLELISM (channel sharding, SP collectives) +
#        MODEL-SPECIFIC (gated depthwise causal conv, paged B*x state)
# =============================================================================


def _short_conv_in_proj_loader(
    hidden_size: int, shard_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Load the rank shard of ``in_proj`` as ``[H, 3 * shard_size]``.

    The checkpoint stores ``in_proj.weight`` as ``[3 * H, H]``. Its output rows
    are the B, C and x chunks, in that order. Each rank takes the same channel
    range from each chunk, so that B, C and x of a channel stay on one rank.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "in_proj loader takes one checkpoint tensor"
        start = (rank % num_shards) * shard_size
        parts = [
            slices[0][
                chunk * hidden_size + start : chunk * hidden_size + start + shard_size,
                :,
            ]
            for chunk in range(3)
        ]
        return torch.cat(parts, dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def _short_conv_weight_loader(
    shard_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Load the rank shard of the depthwise conv weight as ``[shard_size, K]``.

    The checkpoint stores ``conv.weight`` as ``[H, 1, K]``.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "conv weight loader takes one checkpoint tensor"
        start = (rank % num_shards) * shard_size
        shard = slices[0][start : start + shard_size, :, :]
        return shard.reshape(shard_size, -1).contiguous()

    return SafetensorsWeightLoader(transform=transform)


class Lfm2ShortConv(nn.Module):
    """Gated depthwise causal short convolution with a paged state cache.

    >>> PARALLELISM: TP <<<
    - in_proj: column parallel. Each rank holds the B, C and x rows of its
      channel range.
    - conv: each rank holds the taps of its channel range. The conv is
      depthwise, so it needs no collective.
    - out_proj: row parallel.
    - Prefill: all-gather → in_proj → conv → out_proj → reduce-scatter (SP)
    - Decode: in_proj → conv → out_proj → all-reduce

    <-- MODEL-SPECIFIC:
    - ``y = C * conv(B * x)``, no activation, no bias (conv_bias=False).
    - The state is ``B * x`` for each token. The layer keeps it in a paged
      key-only cache with the shape [num_blocks, 1, block_size, H / TP].
      A forward pass reads the K - 1 values before its first token from the
      cache and writes the values of its own tokens.
    """

    def __init__(self, config: Lfm2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = conv_layer_name(layer_idx)
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.kernel_size = config.conv_L_cache

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        self.channels_per_rank = self.hidden_size // self.world_size

        self.in_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * self.channels_per_rank, dtype=self.dtype)
        )
        self.conv_weight = nn.Parameter(
            torch.empty(self.channels_per_rank, self.kernel_size, dtype=self.dtype)
        )
        self.out_proj_weight = nn.Parameter(
            torch.empty(self.channels_per_rank, self.hidden_size, dtype=self.dtype)
        )

        # Paged B*x state cache, bound externally.
        self.state_cache = None

        set_weight_loader(
            self.in_proj_weight,
            _short_conv_in_proj_loader(
                self.hidden_size, self.channels_per_rank, self.world_size
            ),
        )
        set_weight_loader(
            self.conv_weight,
            _short_conv_weight_loader(self.channels_per_rank, self.world_size),
        )
        set_weight_loader(
            self.out_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.channels_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _read_prev_bx(
        self,
        first_positions: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        """Read the K - 1 cached B*x values before the first token of each row.

        Args:
            first_positions: [B] position of the first token of each row.
            block_table: [B, max_blocks] block table of the rows.
            block_size: Number of tokens in one cache block.

        Returns:
            [B, C / TP, K - 1] values, oldest first. A position before the start
            of the sequence gives zero.
        """
        halo = self.kernel_size - 1
        device = first_positions.device
        offsets = torch.arange(halo, 0, -1, dtype=torch.long, device=device)
        prev_pos = first_positions.to(torch.long)[:, None] - offsets[None, :]
        valid = prev_pos >= 0
        prev_pos = prev_pos.clamp(min=0)
        block_cols = (prev_pos // block_size).clamp(max=block_table.shape[1] - 1)
        blocks = torch.gather(block_table.to(torch.long), 1, block_cols)
        blocks = blocks.clamp(min=0, max=self.state_cache.shape[0] - 1)
        in_block = prev_pos % block_size
        prev = self.state_cache[blocks, torch.zeros_like(blocks), in_block]
        prev = torch.where(valid[..., None], prev, torch.zeros_like(prev))
        return prev.to(self.dtype).permute(0, 2, 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        is_decode = meta["max_query_len"] <= meta["decode_token_threshold"]

        # >>> PARALLELISM: All-gather from SP <<<
        if not is_decode and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]
        block_size = meta["block_size"]
        slot_mapping = meta["slot_mapping"]
        block_table = meta["block_table_tensor"]

        # The runner gives one sequence for a prefill and one row for each
        # sequence for a decode.
        if is_decode:
            batch = block_table.shape[0]
        else:
            batch = 1
            block_table = block_table[:1]
        seq = tokens // batch
        assert tokens == batch * seq, (
            f"Token count ({tokens}) is not a multiple of the batch size ({batch}). "
            "Check the bucket configuration."
        )

        channels = self.channels_per_rank
        # [T, 3C] → three [B, C, S] tensors (channel-major for the kernel).
        bcx = torch.matmul(hidden_states, self.in_proj_weight)
        bcx = bcx.view(batch, seq, 3, channels).permute(2, 0, 3, 1)
        b_gate, c_gate, x = bcx[0], bcx[1], bcx[2]

        first_positions = positions.view(batch, seq)[:, 0]
        prev_bx = self._read_prev_bx(first_positions, block_table, block_size)

        y, bx = short_conv(b_gate, c_gate, x, prev_bx, self.conv_weight)

        # Write B*x of each token to the state cache. An invalid slot goes to
        # the null block.
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.state_cache.shape[0]
        )
        bx_tokens = bx.permute(0, 2, 1).reshape(tokens, channels)
        self.state_cache.index_put_(
            (block_indices, torch.zeros_like(block_indices), position_indices),
            bx_tokens.to(self.state_cache.dtype),
        )

        y_tokens = y.permute(0, 2, 1).reshape(tokens, channels)
        output = torch.matmul(y_tokens.to(self.dtype), self.out_proj_weight)

        # >>> PARALLELISM: reduce-scatter (prefill, SP) or all-reduce (decode) <<<
        if self.world_size > 1:
            if is_decode:
                self.tp_group.all_reduce(output)
            else:
                output = self.tp_group.reduce_scatter(output, dim=0)

        return output.to(self.dtype).contiguous()


# =============================================================================
# Section 5: Dense MLP
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (w2(silu(w1 x) * w3 x), no bias)
# =============================================================================


class Lfm2MLP(nn.Module):
    """Dense SiLU-gated MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - w1 (gate), w3 (up): hidden → intermediate/TP per rank
    - w2 (down): intermediate/TP → hidden per rank
    - Prefill: all-gather → compute → reduce-scatter (SP)
    - Decode: compute → all-reduce
    - The nkilib MLP kernel computes the shard, the same as in Llama3.
    """

    def __init__(self, config: Lfm2Config):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.dtype = config.torch_dtype

        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = (
            config.mlp_intermediate_size // self.world_size
        )

        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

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
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<"""
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # The nkilib MLP kernel computes w2(silu(w1 x) * w3 x) for the shard.
        # The kernel gives a bf16 output, so the TP collective sums bf16
        # partial sums, the same as in Llama3.
        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            norm_type=NormType.NO_NORM,
        )

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        return output.to(self.dtype)


# =============================================================================
# Section 6: Decoder Layer
# <-- MODEL-SPECIFIC: pre-norm; the mixer is attention or short conv.
# =============================================================================


class Lfm2DecoderLayer(nn.Module):
    """One LFM2 layer.

    Architecture: h += mixer(operator_norm(h)); h += feed_forward(ffn_norm(h))
    """

    def __init__(self, config: Lfm2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.is_attention_layer = self.layer_type == ATTENTION_LAYER
        self.operator_norm = Lfm2RMSNorm(
            config.hidden_size, config.norm_eps, config.torch_dtype
        )
        self.ffn_norm = Lfm2RMSNorm(
            config.hidden_size, config.norm_eps, config.torch_dtype
        )
        if self.is_attention_layer:
            self.self_attn = Lfm2Attention(config, layer_idx=layer_idx)
        else:
            self.conv = Lfm2ShortConv(config, layer_idx=layer_idx)
        self.feed_forward = Lfm2MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.operator_norm(hidden_states)
        if self.is_attention_layer:
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )
        else:
            hidden_states = self.conv(
                hidden_states=hidden_states,
                positions=positions,
                attn_metadata=attn_metadata,
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        hidden_states = self.feed_forward(hidden_states, is_prefill=is_prefill)
        return residual + hidden_states


# =============================================================================
# Section 7: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (layer stack, norm)
# =============================================================================


class Lfm2Model(nn.Module):
    """LFM2 hybrid backbone.

    >>> PARALLELISM: SP during prefill — embed → chunk → layers → all-gather. <<<
    """

    def __init__(self, config: Lfm2Config):
        super().__init__()
        self.config = config
        self.first_layer_name = mixer_layer_name(config, 0)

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

        self.layers = nn.ModuleList(
            [
                Lfm2DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # <-- MODEL-SPECIFIC: the final RMSNorm is named embedding_norm.
        self.embedding_norm = Lfm2RMSNorm(
            config.hidden_size, config.norm_eps, config.torch_dtype
        )
        self.rotary_emb = Lfm2RotaryEmbedding(config)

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

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = not _is_decode(attn_metadata, self.first_layer_name)

        # >>> PARALLELISM: VocabDimShardedEmbedding reduce-scatters for SP <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # merge_prompt_embeds has no shape check: an unsharded operand would broadcast.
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

        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
                is_prefill=is_prefill,
            )

        hidden_states = self.embedding_norm(hidden_states)

        # >>> PARALLELISM: SP — all-gather to the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 8: LM Head + Weight Loading
# Mixed: PARALLELISM (column-parallel LM head) + MODEL-SPECIFIC (weight mappings)
# =============================================================================


@async_speculative_decoding
class Lfm2ForCausalLM(nn.Module):
    """LFM2 model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: Tied embeddings (the LM head loads model.embed_tokens.weight).
    """

    def __init__(self, config: Lfm2Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_size(config, self.world_size)

        self.model = Lfm2Model(config)

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        debug_logits_enabled = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Column-parallel LM head <<<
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

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,  # @async_speculative_decoding injects async-spec args
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        positions = positions.to(torch.int32)

        first_layer_meta = attn_metadata[self.model.first_layer_name]
        max_query_len = first_layer_meta["max_query_len"]
        is_prefill = max_query_len > first_layer_meta["decode_token_threshold"]

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) is not valid for sequence parallelism. "
                f"Use a length that is larger than {self.world_size} and divides "
                f"by {self.world_size}."
            )

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )

        # A one-token decode step has one hidden row for each sampled row. Skip
        # the gather in that case.
        if (
            not is_prefill
            and max_query_len == 1
            and spec_decode_metadata is None
            and hidden_states.shape[0] == sampling_positions.shape[0]
        ):
            hidden_states_for_logits = hidden_states
        else:
            hidden_states_for_logits = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )

        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Lfm2Config.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

    def get_kv_spec(self) -> KVSpec:
        """Declare one cache for each layer.

        An attention layer declares a K/V cache. A conv layer declares a
        key-only cache that holds B*x for each token, with one head of width
        H / TP. All caches use one block table.
        """
        layers = []
        for i, layer in enumerate(self.model.layers):
            if layer.is_attention_layer:
                layers.append(
                    LayerSpec(
                        name=attention_layer_name(i),
                        num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                        head_size=layer.self_attn.head_dim,
                        dtype=layer.self_attn.dtype,
                    )
                )
            else:
                layers.append(
                    LayerSpec(
                        name=conv_layer_name(i),
                        num_kv_heads=1,
                        head_size=layer.conv.channels_per_rank,
                        dtype=layer.conv.dtype,
                        key_only=True,
                    )
                )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.model.layers):
            layer_name = mixer_layer_name(self.config, i)
            if layer_name not in kv_caches:
                raise KeyError(
                    f"KV cache for layer {layer_name} is not initialized. Check "
                    "that get_kv_spec declares this layer."
                )
            caches = kv_caches[layer_name]
            for cache in caches:
                if cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    raise ValueError(
                        f"KV cache dtype {cache.dtype} is not supported for LFM2. "
                        "Use --kv-cache-dtype auto."
                    )
            if layer.is_attention_layer:
                layer.self_attn.k_cache = caches[0]
                layer.self_attn.v_cache = caches[1]
            else:
                layer.conv.state_cache = caches[0]

    # ── Weight Loading ────────────────────────────────────────────────────

    def get_weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from model parameter name to checkpoint key."""
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            "model.embedding_norm.weight": "model.embedding_norm.weight",
            # <-- MODEL-SPECIFIC: Tied embeddings
            "lm_head.weight": (
                "model.embed_tokens.weight"
                if self.config.tie_word_embeddings
                else "lm_head.weight"
            ),
        }
        for layer_id, layer in enumerate(self.model.layers):
            prefix = f"model.layers.{layer_id}"
            mappings[f"{prefix}.operator_norm.weight"] = (
                f"{prefix}.operator_norm.weight"
            )
            mappings[f"{prefix}.ffn_norm.weight"] = f"{prefix}.ffn_norm.weight"
            if layer.is_attention_layer:
                attn = f"{prefix}.self_attn"
                mappings[f"{attn}.qkv_proj_weight"] = [
                    f"{attn}.q_proj.weight",
                    f"{attn}.k_proj.weight",
                    f"{attn}.v_proj.weight",
                ]
                mappings[f"{attn}.o_proj_weight"] = f"{attn}.out_proj.weight"
                mappings[f"{attn}.q_layernorm.weight"] = f"{attn}.q_layernorm.weight"
                mappings[f"{attn}.k_layernorm.weight"] = f"{attn}.k_layernorm.weight"
            else:
                conv = f"{prefix}.conv"
                mappings[f"{conv}.in_proj_weight"] = f"{conv}.in_proj.weight"
                mappings[f"{conv}.conv_weight"] = f"{conv}.conv.weight"
                mappings[f"{conv}.out_proj_weight"] = f"{conv}.out_proj.weight"
            ff = f"{prefix}.feed_forward"
            mappings[f"{ff}.gate_proj_weight"] = f"{ff}.w1.weight"
            mappings[f"{ff}.up_proj_weight"] = f"{ff}.w3.weight"
            mappings[f"{ff}.down_proj_weight"] = f"{ff}.w2.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from the LFM2 HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding. <<<
        """
        mappings = self.get_weight_mappings()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        missing = sorted(set(mappings) - set(rank_sharded))
        if missing:
            raise RuntimeError(
                f"The checkpoint load did not give {len(missing)} parameters, for "
                f"example {missing[:4]}. Check the checkpoint keys."
            )
        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Lightweight weight loading used during CPU compile.

        LFM2 BF16 has no compile-time constant that comes from the checkpoint.
        Full weights are not necessary for tracing.
        """
        return None
