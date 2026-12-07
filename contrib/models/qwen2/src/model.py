# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qwen2 BF16 Implementation
=========================

Annotated implementation of Qwen2 for the Neuron backend. Adapted from the
BF16 Qwen3 model in ``vllm_neuron/model/qwen3/model.py``. Dense, GQA, QKV bias,
SiLU, standard RoPE.

Supported parallelism: TP, SP.
Reference model: Qwen/Qwen2-7B-Instruct (28 Q heads / 4 KV heads, head_dim=128).

Key differences from Qwen3:
  - Q, K and V projections have a bias. The fused QKV kernels add the bias.
  - No per-head QK-norm.
  - Single-step prefill applies the softmax scale to the FP32 attention scores
    (``src/attention.py``), as the HF model does.
  - The MLP splits the per-rank intermediate dimension into chunks. Each chunk
    fits the PSUM bank limit of the prefill (CTE) MLP kernel. See
    ``mlp_chunk_sizes``.
  - The KV cache is BF16 only (the factory refuses an FP8 KV cache).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Qwen2-specific.
"""

import logging
import math

import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group
from transformers import PretrainedConfig

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .attention import causal_flash_attention
from .config import Qwen2Config

logger = logging.getLogger(__name__)

# The prefill (CTE) MLP kernel tiles the intermediate dimension in 512-wide
# tiles, and it has 8 PSUM banks. One NF.mlp call can thus take a maximum
# intermediate size of 4096. The kernel's I-sharding over the cores of an LNC 2
# NeuronCore does not apply, because it needs hidden_size >= 7168.
MLP_MAX_CHUNK_SIZE = 4096
MLP_CHUNK_ALIGN = 128


def mlp_chunk_sizes(intermediate_size_per_rank: int) -> list[int]:
    """Return the intermediate chunk sizes for one rank.

    Use the minimum number of chunks that keep each chunk at or below
    ``MLP_MAX_CHUNK_SIZE``. Give each chunk a multiple of ``MLP_CHUNK_ALIGN``,
    and keep the chunk sizes as equal as possible.

    Example (Qwen2-7B): 4736 (TP 4) gives [2432, 2304], and 9472 (TP 2) gives
    [3200, 3200, 3072].
    """
    if intermediate_size_per_rank % MLP_CHUNK_ALIGN != 0:
        raise ValueError(
            f"Intermediate size per rank ({intermediate_size_per_rank}) is not a "
            f"multiple of {MLP_CHUNK_ALIGN}. Use a tensor-parallel degree that "
            f"gives an aligned intermediate shard."
        )
    num_chunks = math.ceil(intermediate_size_per_rank / MLP_MAX_CHUNK_SIZE)
    units = intermediate_size_per_rank // MLP_CHUNK_ALIGN
    base, extra = divmod(units, num_chunks)
    return [
        (base + (1 if i < extra else 0)) * MLP_CHUNK_ALIGN for i in range(num_chunks)
    ]


def check_head_sharding(num_heads: int, num_kv_heads: int, tp_size: int) -> None:
    """Refuse a tensor-parallel size that does not split the heads evenly.

    Each rank holds ``num_heads / tp_size`` Q heads. When ``tp_size`` is at
    least ``num_kv_heads``, each KV head is replicated on
    ``tp_size / num_kv_heads`` ranks. Otherwise each rank holds
    ``num_kv_heads / tp_size`` KV heads.

    Example (Qwen2-7B, 28 Q heads and 4 KV heads): TP 1, 2 and 4 pass.
    """
    if num_heads % tp_size != 0:
        raise ValueError(
            f"num_attention_heads ({num_heads}) is not a multiple of the "
            f"tensor-parallel size ({tp_size})."
        )
    if tp_size >= num_kv_heads:
        if tp_size % num_kv_heads != 0:
            raise ValueError(
                f"The tensor-parallel size ({tp_size}) is not a multiple of "
                f"num_key_value_heads ({num_kv_heads})."
            )
    elif num_kv_heads % tp_size != 0:
        raise ValueError(
            f"num_key_value_heads ({num_kv_heads}) is not a multiple of the "
            f"tensor-parallel size ({tp_size})."
        )


def fused_qkv_bias_loader(
    q_size: int,
    kv_size: int,
    num_shards: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Return a loader that fuses the Q, K and V biases of one rank.

    The loader uses the same rank-to-head assignment as
    ``fused_qkv_weight_loader``: Q uses the rank, and K and V use
    ``rank // num_kv_replicas``. The result has the shape
    ``[q_size + 2 * kv_size]``.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 3, "fused_qkv_bias_loader expects [Q, K, V] slices"
        local_rank = rank % num_shards
        q_rank = local_rank
        kv_rank = local_rank // num_kv_replicas
        parts = []
        for slice_obj, size, shard_rank in zip(
            slices, [q_size, kv_size, kv_size], [q_rank, kv_rank, kv_rank]
        ):
            start = shard_rank * size
            parts.append(slice_obj[start : start + size])
        return torch.cat(parts, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def mlp_chunk_loader(
    shard_dim: int,
    rank_shard_size: int,
    chunk_offset: int,
    chunk_size: int,
    num_shards: int,
) -> SafetensorsWeightLoader:
    """Return a loader for one intermediate chunk of a transposed MLP weight.

    The checkpoint stores each MLP weight transposed relative to the
    parameter. ``shard_dim`` is the intermediate dimension in the parameter
    layout. The loader selects the rank shard, then the chunk in that shard.
    """
    storage_dim = 1 - shard_dim

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "mlp_chunk_loader expects one slice"
        slice_obj = slices[0]
        start = (rank % num_shards) * rank_shard_size + chunk_offset
        index = [slice(None), slice(None)]
        index[storage_dim] = slice(start, start + chunk_size)
        return slice_obj[tuple(index)].T

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: Qwen2 uses standard RMSNorm.
# =============================================================================


class Qwen2RMSNorm(nn.Module):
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
# <-- MODEL-SPECIFIC: Standard RoPE (rotate_half), rope_theta = 1_000_000.
# =============================================================================


class Qwen2RotaryEmbedding(nn.Module):
    """Standard RoPE for Qwen2 (no rope_scaling)."""

    def __init__(self, config: Qwen2Config):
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
#        MODEL-SPECIFIC (GQA, QKV bias, no QK-norm, no sinks)
# =============================================================================


class Qwen2Attention(nn.Module):
    """Multi-head attention with TP head sharding and a QKV bias.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather → QKV(+bias) → RoPE → attn → O proj → reduce-scatter
    - Decode: fused megakernel (QKV bias through bias_qkv)

    <-- MODEL-SPECIFIC:
    - GQA: 28 Q heads / 4 KV heads (7B)
    - Q, K and V bias. No O-proj bias.
    - No QK-norm, no sinks, no sliding window
    """

    def __init__(self, config: Qwen2Config, layer_idx: int):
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

        # >>> PARALLELISM: Head sharding <<<
        check_head_sharding(
            self.num_attention_heads, self.num_key_value_heads, self.world_size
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

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = self.num_attention_heads * self.head_dim // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: Fused Q/K/V bias
        self.qkv_proj_bias = nn.Parameter(torch.zeros(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # KV caches bound externally (BF16)
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of QKV, QKV bias and O-proj weights. <<<"""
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
                shard_size=self.num_attention_heads * self.head_dim // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # ── Forward dispatch ──────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<"""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        else:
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
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # Step 1: Fused QKV projection + bias + RoPE
        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)  # [1, T, Dh]
        sin_cache = sin.unsqueeze(0)  # [1, T, Dh]

        # <-- MODEL-SPECIFIC: The kernel adds the bias before RoPE, as HF does.
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias.unsqueeze(0),
            d_head=self.head_dim,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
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
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        # A padding slot (-1) goes to the null block, not to a live block.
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
        # With segmented prefill, the step attends to the earlier steps of its
        # prompt through the paged cache. Without it, the whole prompt is in
        # this step (the factory refuses a chunked prefill without segments).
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

            q_flash = q.transpose(1, 2)
            k_flash = k.transpose(1, 2)
            v_flash = v

            # <-- MODEL-SPECIFIC: the kernel scales the FP32 scores, so Q is
            # not rounded to BF16 again after the scaling (src/attention.py).
            attn_output = causal_flash_attention(
                q_flash,
                k_flash,
                v_flash,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )

        # Step 4: Output projection (no bias)
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """>>> PARALLELISM: Fused megakernel with TP. <<<
        <-- MODEL-SPECIFIC: QKV bias through bias_qkv. No QK-norm, no sinks.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({B}); got S_decode={S_decode}"
        )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank

        X = hidden_states.view(B, S_decode, hidden)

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

        # Positions are necessary to make the causal attention mask. The mask
        # has the folded GQA layout of the decode kernel for the KV heads of
        # the cache.
        assert positions is not None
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

        common_kwargs = dict(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            # Keep the input RMSNorm outside the megakernel, as Qwen3 BF16 does.
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            # <-- MODEL-SPECIFIC: Q/K/V bias, added before RoPE.
            bias_qkv=self.qkv_proj_bias.unsqueeze(0),
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            # vLLM's shared 2D block table. At nkh > 1, NF.attention_decode
            # builds the per-head table of the kernel from it.
            active_blocks_table=block_table.to(torch.int32),
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        if nkh > 1:
            # GQA with nkh > 1 (TP 2 or TP 1 on the 4-KV-head 7B model) keeps
            # the 4D cache. The kernel returns the new K/V, and scatter_new_kv
            # writes them into the paged cache after the kernel has read it.
            output, K_new, V_new = NF.attention_decode(
                K_cache=self.k_cache,
                V_cache=self.v_cache,
                **common_kwargs,
            )
            # The torch fallback gives K_new as [d_head, B * nkh, S]. The
            # kernel gives [d_head, B, nkh, S]. scatter_new_kv needs 4D.
            if K_new.dim() == 3:
                K_new = K_new.reshape(self.head_dim, B, nkh, S_decode)
            scatter_new_kv(
                self.k_cache,
                self.v_cache,
                K_new,
                V_new,
                slot_mapping,
                block_size,
                nkh,
                self.head_dim,
            )
        else:
            # nkh == 1 (TP 4): squeeze the head axis for the kernel's 3D
            # [num_blocks, block_len, d_head] cache and 2D [B, num_blocks] table.
            k_cache = (
                self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            )
            v_cache = (
                self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            )
            output, K_new, V_new = NF.attention_decode(
                K_cache=k_cache,
                V_cache=v_cache,
                **common_kwargs,
            )
            # Write the new K/V after the kernel. A padding slot (-1) goes to
            # the null block.
            block_indices, position_indices = paged_slot_indices(
                slot_mapping, block_size, self.k_cache.shape[0]
            )
            num_tokens = slot_mapping.shape[0]
            k_new_flat = (
                K_new.permute(1, 2, 0)
                .reshape(B, nkh, S_decode, self.head_dim)
                .transpose(0, 1)
                .reshape(-1, self.head_dim)
            )
            v_new_flat = V_new.transpose(0, 1).reshape(-1, self.head_dim)
            head_indices_for_put = torch.arange(
                nkh, dtype=torch.long, device=hidden_states.device
            ).repeat_interleave(num_tokens)
            self.k_cache.index_put_(
                (
                    block_indices.repeat(nkh),
                    head_indices_for_put,
                    position_indices.repeat(nkh),
                ),
                k_new_flat.to(self.k_cache.dtype),
            )
            self.v_cache.index_put_(
                (
                    block_indices.repeat(nkh),
                    head_indices_for_put,
                    position_indices.repeat(nkh),
                ),
                v_new_flat.to(self.v_cache.dtype),
            )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: Dense MLP
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (SiLU gate/up/down, no bias, intermediate chunks)
# =============================================================================


class Qwen2MLP(nn.Module):
    """Dense MLP with TP intermediate sharding and intermediate chunks.

    >>> PARALLELISM: TP <<<
    - gate_proj, up_proj: hidden → intermediate/TP per rank
    - down_proj: intermediate/TP → hidden per rank
    - Prefill: all-gather → compute → reduce-scatter (SP)
    - Decode: compute → all-reduce

    <-- MODEL-SPECIFIC: SiLU activation, no bias. The per-rank intermediate
    dimension (4736 at TP 4, 9472 at TP 2) is larger than the 4096 limit of the
    prefill MLP kernel. The layer keeps one parameter set for each chunk and
    calls NF.mlp once for each chunk. SiLU acts on each intermediate column
    independently, so the sum of the chunk outputs is equal to the full MLP.
    The sum uses fp32, and the down projection of each chunk is a partial sum,
    as the TP reduction is.
    """

    def __init__(self, config: Qwen2Config):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not a "
                f"multiple of the tensor-parallel size ({self.world_size})."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        self.chunk_sizes = mlp_chunk_sizes(self.intermediate_size_per_rank)

        dtype = config.torch_dtype
        self.gate_proj_weights = nn.ParameterList(
            [
                nn.Parameter(torch.empty(config.hidden_size, size, dtype=dtype))
                for size in self.chunk_sizes
            ]
        )
        self.up_proj_weights = nn.ParameterList(
            [
                nn.Parameter(torch.empty(config.hidden_size, size, dtype=dtype))
                for size in self.chunk_sizes
            ]
        )
        self.down_proj_weights = nn.ParameterList(
            [
                nn.Parameter(torch.empty(size, config.hidden_size, dtype=dtype))
                for size in self.chunk_sizes
            ]
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding, then the chunk slice in the shard. <<<"""
        offset = 0
        for i, size in enumerate(self.chunk_sizes):
            gate_up_loader = mlp_chunk_loader(
                shard_dim=1,
                rank_shard_size=self.intermediate_size_per_rank,
                chunk_offset=offset,
                chunk_size=size,
                num_shards=self.world_size,
            )
            down_loader = mlp_chunk_loader(
                shard_dim=0,
                rank_shard_size=self.intermediate_size_per_rank,
                chunk_offset=offset,
                chunk_size=size,
                num_shards=self.world_size,
            )
            set_weight_loader(self.gate_proj_weights[i], gate_up_loader)
            set_weight_loader(self.up_proj_weights[i], gate_up_loader)
            set_weight_loader(self.down_proj_weights[i], down_loader)
            offset += size

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<"""
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: SiLU gated MLP, one NF.mlp call for each chunk
        output = None
        for gate_w, up_w, down_w in zip(
            self.gate_proj_weights, self.up_proj_weights, self.down_proj_weights
        ):
            partial = NF.mlp(hidden_states, gate_w, up_w, down_w).to(torch.float32)
            output = partial if output is None else output + partial
        output = output.to(hidden_states.dtype)

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: pre-norm, residual connections identical to Llama
# =============================================================================


class Qwen2DecoderLayer(nn.Module):
    """Single Qwen2 transformer decoder layer.

    Architecture: hidden → RMSNorm → Attention → residual → RMSNorm → MLP → residual
    """

    def __init__(self, config: Qwen2Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = Qwen2RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Qwen2RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Qwen2Attention(config, layer_idx=layer_idx)
        self.mlp = Qwen2MLP(config)
        self.layer_idx = layer_idx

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


# =============================================================================
# Section 6: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (layer stack, norm)
# =============================================================================


class Qwen2Model(nn.Module):
    """Qwen2 transformer backbone.

    >>> PARALLELISM: SP during prefill — embed → chunk → layers → all-gather. <<<
    """

    def __init__(self, config: Qwen2Config):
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

        # <-- MODEL-SPECIFIC: 28 decoder layers
        self.layers = nn.ModuleList(
            [
                Qwen2DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # <-- MODEL-SPECIFIC: Final RMSNorm
        self.norm = Qwen2RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Qwen2RotaryEmbedding(config)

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
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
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

        # >>> PARALLELISM: SP — all-gather to the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: LM Head + Weight Loading
# Mixed: PARALLELISM (column-parallel LM head) + MODEL-SPECIFIC (weight mappings)
# =============================================================================


class Qwen2ForCausalLM(nn.Module):
    """Qwen2 model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: No tied embeddings (tie_word_embeddings=False).
    """

    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.config = config
        self.model = Qwen2Model(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Each rank holds vocab_size / TP rows of the LM head. <<<
        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"The vocabulary size ({config.vocab_size}) is not a multiple of "
                f"the tensor-parallel size ({self.world_size}). Use a "
                f"tensor-parallel size that divides it."
            )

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
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) is not compatible with SP. Use a length "
                f"that is larger than world_size ({self.world_size}) and divisible by it."
            )

        hidden_states = self.model(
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

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        gathered_logits = None
        if self._gather_logits:
            if self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Qwen2Config.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            layers.append(
                LayerSpec(
                    name=layer_name,
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(f"KV cache for layer {layer_name} is not initialized.")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight Loading ────────────────────────────────────────────────────

    def weight_mappings(self) -> dict[str, str | list[str]]:
        """<-- MODEL-SPECIFIC: Qwen2 HF key → model parameter mappings."""
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            "lm_head.weight": "lm_head.weight",
            "model.norm.weight": "model.norm.weight",
        }

        for layer_id, layer in enumerate(self.model.layers):
            prefix = f"model.layers.{layer_id}"

            # Separate Q, K, V → fused QKV weight and fused QKV bias
            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"{prefix}.self_attn.qkv_proj_bias"] = [
                f"{prefix}.self_attn.q_proj.bias",
                f"{prefix}.self_attn.k_proj.bias",
                f"{prefix}.self_attn.v_proj.bias",
            ]
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )

            mappings[f"{prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )
            mappings[f"{prefix}.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )

            # Each MLP chunk reads its slice from the full checkpoint tensor.
            for i in range(len(layer.mlp.chunk_sizes)):
                mappings[f"{prefix}.mlp.gate_proj_weights.{i}"] = (
                    f"{prefix}.mlp.gate_proj.weight"
                )
                mappings[f"{prefix}.mlp.up_proj_weights.{i}"] = (
                    f"{prefix}.mlp.up_proj.weight"
                )
                mappings[f"{prefix}.mlp.down_proj_weights.{i}"] = (
                    f"{prefix}.mlp.down_proj.weight"
                )

        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from a Qwen2 HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding. <<<
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.weight_mappings(), device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
