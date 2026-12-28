# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Kolibri 1 Implementation
========================

Implementation of Kolibri 1 (``Kolibri1ForCausalLM``) for the native Neuron
backend.

Supported parallelism: TP with sequence parallelism in the prefill, and EP over
the TP ranks (``--enable-expert-parallel``). Data parallelism is not
supported.

Differences from Qwen3-MoE:
  - layer_types: sliding-window layers (window 513) use RoPE. Full-attention
    layers use no positional encoding (NoPE).
  - Sigmoid router. The top-k selection adds expert_bias to the logits. The
    weights are sigmoid(logits) without the bias and without a renormalization.
  - One shared SwiGLU expert in each layer. Its output adds to the routed output.
  - Sandwich norms: post_attn_norm after the attention, post_ffn_norm after the MoE.
  - Block FP8 checkpoint. The loader dequantizes the weights to BF16 one time.
  - Float32 router and float32 LM head.

The KV cache uses one full-attention group for all layers. The model applies the
sliding window itself, in the prefill kernel and in the decode mask.

The decode attention and the decode shared expert use plain torch with
float32 accumulation. The prefill uses the NKI kernels.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Kolibri 1 specific.
"""

import logging
import math

import nki.language as nl
import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    NormType,
)
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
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

from .config import Kolibri1Config
from .weight_loaders import block_fp8_dequant_loader

logger = logging.getLogger(__name__)


def _fp8_wrap(
    loader: SafetensorsWeightLoader | None, config: Kolibri1Config
) -> SafetensorsWeightLoader:
    """<-- MODEL-SPECIFIC: Dequantize block FP8 weights at load time.

    A BF16 checkpoint has no fp8_block_size. Then the function returns the
    inner loader without a change.
    """
    if config.fp8_block_size is None:
        return loader if loader is not None else SafetensorsWeightLoader()
    return block_fp8_dequant_loader(
        loader, block_size=config.fp8_block_size, dtype=config.torch_dtype
    )


def _fp8_keys(config: Kolibri1Config, *weight_keys: str) -> list[str]:
    """Return the checkpoint keys for the weights, with each scale key after its weight."""
    keys = []
    for key in weight_keys:
        keys.append(key)
        if config.fp8_block_size is not None:
            keys.append(f"{key}_scale_inv")
    return keys


def _is_decode(attn_metadata, layer_idx: int = 0) -> bool:
    meta = attn_metadata[f"layers.{layer_idx}.self_attn"]
    return meta["max_query_len"] <= meta["decode_token_threshold"]


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: Standard RMSNorm. Each layer has four hidden-size norms.
# =============================================================================


class Kolibri1RMSNorm(nn.Module):
    """RMS normalization without padding."""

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
# <-- MODEL-SPECIFIC: Standard NeoX RoPE on the full head dim, rope_theta=10000.
#     Only the sliding-window layers use it. The NoPE layers get an identity
#     rotation (cos=1, sin=0), so the fused kernels stay the same.
# =============================================================================


class Kolibri1RotaryEmbedding(nn.Module):
    """Standard RoPE (rotate_half) without scaling."""

    def __init__(self, config: Kolibri1Config):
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
        # Move each angle into [-pi, pi) before cos and sin. The angle of a
        # late position is large, and the device trig is accurate on a small
        # range.
        two_pi = 2.0 * math.pi
        freqs = freqs - two_pi * torch.floor(freqs / two_pi + 0.5)
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (GQA, QK-norm before RoPE, sliding window or NoPE)
# =============================================================================


class Kolibri1Attention(nn.Module):
    """Multi-head attention with TP head sharding and per-head QK-norm.

    >>> PARALLELISM: TP <<<
    - Q heads sharded across TP ranks. Each rank holds one KV head; the KV
      heads are replicated when the TP degree is larger than their count.
    - Prefill: all-gather → QKV → norm → RoPE → attn → O proj → reduce-scatter
    - Decode: torch attention in float32 → float32 all-reduce

    <-- MODEL-SPECIFIC:
    - GQA: 48 Q heads / 4 KV heads
    - Per-head QK-norm (head_dim RMSNorm) before RoPE
    - Sliding-window layers: window 513 with RoPE. Full layers: no RoPE.
    - No attention bias, no sinks
    """

    def __init__(self, config: Kolibri1Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        # <-- MODEL-SPECIFIC: Sliding window only on sliding-attention layers
        self.is_sliding = config.is_sliding(layer_idx)
        self.sliding_window = config.sliding_window if self.is_sliding else None

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding <<<
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) does not divide by "
                f"the TP size ({self.world_size}). Use a TP size that divides it."
            )
        if (
            self.world_size < self.num_key_value_heads
            or self.world_size % self.num_key_value_heads != 0
        ):
            raise ValueError(
                f"Kolibri 1 attention holds one KV head on each rank, so the TP size "
                f"must be a multiple of num_key_value_heads "
                f"({self.num_key_value_heads}), got {self.world_size}."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank = 1
        self.num_kv_replicas = self.world_size // self.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads_per_rank

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.head_dim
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
        self.q_norm = Kolibri1RMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        self.k_norm = Kolibri1RMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

        # KV caches bound externally. See bind_kv_cache.
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders(config)

    def _setup_weight_loaders(self, config: Kolibri1Config):
        """>>> PARALLELISM: TP sharding of QKV and O-proj weights. <<<
        <-- MODEL-SPECIFIC: Separate block FP8 Q, K, V. HF stores transposed.
        """
        set_weight_loader(
            self.qkv_proj_weight,
            _fp8_wrap(
                fused_qkv_weight_loader(
                    q_size=self.q_size,
                    kv_size=self.kv_size,
                    shard_dim=1,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                    num_kv_replicas=self.num_kv_replicas,
                ),
                config,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            _fp8_wrap(
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=self.num_attention_heads
                    * self.head_dim
                    // self.world_size,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                ),
                config,
            ),
        )

    # ── KV cache ──────────────────────────────────────────────────────────

    def bind_kv_cache(self, k_cache: torch.Tensor, v_cache: torch.Tensor) -> None:
        """Bind the K cache and the V cache of this layer.

        The forward reads and writes the two views that the runner gives. It
        does not make a new view of the runner's buffer.

        Args:
            k_cache: ``[num_blocks, 1, block_size, head_dim]``.
            v_cache: Same shape.

        Example::

            buffer = torch.zeros(2, 16, 1, 32, 128, dtype=torch.bfloat16)
            attn.bind_kv_cache(buffer[0], buffer[1])
        """
        self.k_cache = k_cache
        self.v_cache = v_cache

    def _write_kv_cache(
        self,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        block_indices: torch.Tensor,
        position_indices: torch.Tensor,
    ) -> None:
        """Write K rows and V rows (``[T, head_dim]``) of the one local KV head."""
        index = (block_indices, torch.zeros_like(block_indices), position_indices)
        self.k_cache.index_put_(index, k_flat)
        self.v_cache.index_put_(index, v_flat)

    def _new_kv(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Make the K rows and the V rows for the cache with torch.

        <-- MODEL-SPECIFIC: The function applies the QK-norm and the
        rotate-half RoPE in float32. The decode uses the same math for the new
        token, so all cache rows have one numeric convention.

        Args:
            hidden_states: ``[T, hidden_size]`` in the model dtype.
            position_embeddings: ``(cos, sin)``, each ``[T, head_dim]``. The
                NoPE layers give cos 1 and sin 0.

        Returns:
            ``(k, v)``, each ``[T, head_dim]`` in the cache dtype.
        """
        hd = self.head_dim
        kv = hidden_states @ self.qkv_proj_weight[:, self.q_size :]
        k, v = torch.tensor_split(kv, [self.kv_size], dim=-1)
        k = self.k_norm(k).to(torch.float32)

        cos, sin = position_embeddings
        cos = cos.to(torch.float32)
        sin = sin.to(torch.float32)
        half_d = hd // 2
        k_rot = torch.cat((-k[..., half_d:], k[..., :half_d]), dim=-1)
        k = k * cos + k_rot * sin
        return k.to(self.k_cache.dtype), v.to(self.k_cache.dtype)

    # ── Forward dispatch ──────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<"""
        if _is_decode(attn_metadata, self.layer_idx):
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    # ── Prefill path ──────────────────────────────────────────────────────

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

        # Step 1: Fused QKV projection + pre-RoPE QK-norm + RoPE (identity on
        # NoPE layers). The tables are float32. The kernel takes them in the
        # compute dtype.
        cos, sin = position_embeddings
        cos_cache = cos.to(self.dtype).unsqueeze(0)  # [1, T, Dh]
        sin_cache = sin.to(self.dtype).unsqueeze(0)  # [1, T, Dh]

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_norm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.view(1, -1),
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Reshape to the per-head layout: [T, Nh, Dh] → [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, 1, self.head_dim).transpose(0, 1)
        v = v.view(tokens, 1, self.head_dim).transpose(0, 1)

        # Step 2: Update the KV cache. The decode reads the cache with torch QK
        # math, so the cache K and V come from the same torch math, not from
        # the kernel output.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        k_new, v_new = self._new_kv(hidden_states, position_embeddings)
        self._write_kv_cache(k_new, v_new, block_indices, position_indices)

        # Step 3: Causal attention over the new tokens. A prompt prefills in
        # one step (no chunked prefill, no prefix cache), so no earlier KV
        # exists. <-- MODEL-SPECIFIC: window 513 on sliding layers.
        k = k.repeat_interleave(self.num_key_value_groups, dim=0)
        v = v.repeat_interleave(self.num_key_value_groups, dim=0)

        attn_output = NF.flash_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v,
            scale=self.scaling,
            sliding_window=self.sliding_window,
            tp_q=False,
            tp_out=True,
        )

        # Step 4: Output projection
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to the SP layout <<<
        # Add the TP partial sums in float32, as the decode does. A BF16
        # reduction adds a rounding error at each step of the sum.
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(
                attn_output.to(torch.float32), dim=0
            ).to(self.dtype)

        return attn_output.contiguous()

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """>>> PARALLELISM: Torch decode attention with TP. <<<

        The path computes the scores, the softmax, the value sum and the output
        projection in float32. The TP all-reduce is also in float32. The result
        thus has one BF16 rounding.

        The function makes the sliding-window mask or the causal mask from
        ``positions``.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B, num_blocks_per_seq = block_table.shape[0], block_table.shape[-1]
        tokens = hidden_states.shape[0]
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({B}); got S_decode={S_decode}"
        )
        S_ctx = num_blocks_per_seq * block_size
        nh, hd = self.num_attention_heads_per_rank, self.head_dim

        # Step 1: QKV projection, then the per-head QK-norm and RoPE in float32.
        hidden_states = hidden_states.to(self.dtype)
        qkv = hidden_states @ self.qkv_proj_weight
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = self.q_norm(q.view(tokens, nh, hd)).to(torch.float32)
        k = self.k_norm(k.view(tokens, 1, hd)).to(torch.float32)
        v = v.view(tokens, 1, hd)

        cos, sin = position_embeddings
        cos = cos.to(torch.float32).unsqueeze(1)
        sin = sin.to(torch.float32).unsqueeze(1)
        half_d = hd // 2

        def rotate_half(x):
            return torch.cat((-x[..., half_d:], x[..., :half_d]), dim=-1)

        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        k = k.to(self.k_cache.dtype)
        v = v.to(self.k_cache.dtype)

        # Step 2: Read the KV context of each sequence from the paged cache.
        # The table can hold -1 for an unused block. The mask removes these
        # positions, so read block 0 in their place. Each rank holds one KV
        # head, so a block is one row of a 2-D view of each cache. Read the
        # rows with an embedding lookup, a gather with a known device lowering.
        n_blk = self.k_cache.shape[0]
        table = torch.clamp(
            block_table.reshape(B * num_blocks_per_seq), min=0, max=n_blk - 1
        ).long()
        k_ctx = nn.functional.embedding(table, self.k_cache.reshape(n_blk, -1))
        v_ctx = nn.functional.embedding(table, self.v_cache.reshape(n_blk, -1))
        k_ctx = k_ctx.reshape(B, S_ctx, hd)
        v_ctx = v_ctx.reshape(B, S_ctx, hd)

        # Step 3: Put the new token at its position in the context. This does
        # not read the cache after the write below.
        pos = positions.to(torch.long).view(B, S_decode)
        kv_pos = torch.arange(S_ctx, device=hidden_states.device, dtype=torch.long)
        is_new = kv_pos.view(1, 1, S_ctx) == pos.unsqueeze(-1)  # [B, S, S_ctx]
        k_new = k.view(B, S_decode, hd)
        v_new = v.view(B, S_decode, hd)
        for s in range(S_decode):
            sel = is_new[:, s].unsqueeze(-1)
            k_ctx = torch.where(sel, k_new[:, s : s + 1], k_ctx)
            v_ctx = torch.where(sel, v_new[:, s : s + 1], v_ctx)

        # Step 4: Attention in float32. One KV head serves all Q heads of the
        # rank. <-- MODEL-SPECIFIC: window 513 on the sliding-window layers.
        valid = kv_pos.view(1, 1, S_ctx) <= pos.unsqueeze(-1)
        if self.sliding_window is not None:
            valid = valid & (
                kv_pos.view(1, 1, S_ctx) > pos.unsqueeze(-1) - self.sliding_window
            )
        q = q.view(B, S_decode, nh, hd).transpose(1, 2)  # [B, nh, S, hd]
        scores = (
            q @ k_ctx.to(torch.float32).unsqueeze(1).transpose(-1, -2)
        ) * self.scaling
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn = probs @ v_ctx.to(torch.float32).unsqueeze(1)  # [B, nh, S, hd]
        attn = attn.transpose(1, 2).reshape(tokens, nh * hd)
        output = attn @ self.o_proj_weight.to(torch.float32)

        # Step 5: Write the new K and V to the cache.
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, n_blk
        )
        self._write_kv_cache(
            k.view(tokens, hd), v.view(tokens, hd), block_indices, position_indices
        )

        # >>> PARALLELISM: TP all-reduce in float32 <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output.to(self.dtype)


# =============================================================================
# Section 4: Router
# <-- MODEL-SPECIFIC: Float32 sigmoid router. expert_bias changes only the
#     top-k selection. The weights are renormalized only when norm_topk_prob
#     is set (False for Kolibri 1).
# =============================================================================


class Kolibri1Router(nn.Module):
    """Sigmoid top-k router with a selection bias.

    >>> PARALLELISM: Replicated on all ranks. Not sharded by EP. <<<
    """

    def __init__(self, config: Kolibri1Config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_size, dtype=torch.float32)
        )
        self.expert_bias = nn.Parameter(
            torch.zeros(config.num_experts, dtype=torch.float32)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the dense affinities [T, E] in float32. Unselected experts are 0."""
        logits = hidden_states.to(torch.float32) @ self.weight.T
        topk_ids = torch.topk(logits + self.expert_bias, k=self.top_k, dim=-1)[1]
        topk_weights = torch.sigmoid(logits.gather(1, topk_ids))
        if self.norm_topk_prob:
            topk_weights = topk_weights / (
                topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            )
        return torch.zeros_like(logits).scatter(1, topk_ids, topk_weights)


# =============================================================================
# Section 5: Routed experts
# Mixed: PARALLELISM (EP partition over the TP ranks) +
#        MODEL-SPECIFIC (SwiGLU without bias or clamps)
# =============================================================================


class Kolibri1Experts(nn.Module):
    """Routed experts with linear EP placement.

    >>> PARALLELISM: EP <<<
    - With EP, the EP group is the TP group. EP rank k owns experts
      [k*L, (k+1)*L) with the full intermediate dim.
    - The prefill gathers the SP shards of all TP ranks, runs the local
      experts on all tokens and reduce-scatters the result in float32.
    - The decode input is replicated over TP. Each rank runs its local
      experts, and a float32 all-reduce adds the results.
    - Without EP, each rank holds all experts.

    <-- MODEL-SPECIFIC: SwiGLU experts, no bias, no clamps.
    """

    def __init__(self, config: Kolibri1Config):
        super().__init__()
        from vllm.config import get_current_vllm_config

        self.tp_group = get_tp_group()
        vllm_config = get_current_vllm_config()
        self.ep_enabled = vllm_config.parallel_config.enable_expert_parallel

        if self.ep_enabled:
            from vllm_neuron.parallel.neuron_parallel_state import (
                get_neuron_ep_degree,
                get_neuron_ep_rank,
                get_neuron_ep_tp_group,
            )

            self.ep_degree = get_neuron_ep_degree()
            self.ep_rank = get_neuron_ep_rank()
            self.ep_tp_group = get_neuron_ep_tp_group()
            # Each expert must live on exactly one rank of the TP group, or the
            # combine counts it more than one time.
            if (
                self.ep_degree != self.tp_group.world_size
                or self.ep_tp_group.world_size != 1
            ):
                raise ValueError(
                    f"Kolibri 1 expert parallelism needs the EP degree to equal the "
                    f"TP size ({self.tp_group.world_size}), got ep_degree="
                    f"{self.ep_degree} and ep_tp_size={self.ep_tp_group.world_size}. "
                    "Leave ep_degree unset in neuron_config."
                )
        else:
            self.ep_degree = 1
            self.ep_rank = 0
            self.ep_tp_group = self.tp_group

        self.total_num_experts = config.num_experts
        if self.total_num_experts % self.ep_degree != 0:
            raise ValueError(
                f"num_experts ({self.total_num_experts}) does not divide by the EP "
                f"degree ({self.ep_degree}). Use an EP degree that divides it."
            )
        self.num_local_experts = self.total_num_experts // self.ep_degree
        self.num_experts_per_token = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.block_size = 256

        # >>> PARALLELISM: Full intermediate dim for each local expert <<<
        # gate_up: [L, H, 2, I] (gate, then up). down: [L, I, H].
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.hidden_size,
                2,
                self.intermediate_size,
                dtype=config.torch_dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.intermediate_size,
                self.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        # Linear EP placement: rank k owns experts [k*L, (k+1)*L)
        self.local_expert_ids = list(
            range(
                self.ep_rank * self.num_local_experts,
                (self.ep_rank + 1) * self.num_local_experts,
            )
        )
        self._setup_weight_loaders(config)

    def _setup_weight_loaders(self, config: Kolibri1Config):
        """<-- MODEL-SPECIFIC: Stack the separate expert tensors of the checkpoint.

        The mapping lists only the local experts, so each rank reads only its
        own expert weights.
        """

        def gate_up_transform(slices, rank):
            # slices: [gate_0, up_0, gate_1, up_1, ...], each [I, H]
            return torch.stack(
                [
                    torch.stack([slices[i][:].T, slices[i + 1][:].T], dim=1)
                    for i in range(0, len(slices), 2)
                ],
                dim=0,
            )

        def down_transform(slices, rank):
            # slices: [down_0, down_1, ...], each [H, I]
            return torch.stack([s[:].T for s in slices], dim=0)

        set_weight_loader(
            self.gate_up_proj_weight,
            _fp8_wrap(SafetensorsWeightLoader(transform=gate_up_transform), config),
        )
        set_weight_loader(
            self.down_proj_weight,
            _fp8_wrap(SafetensorsWeightLoader(transform=down_transform), config),
        )

    def checkpoint_mappings(self, prefix: str, config: Kolibri1Config) -> dict:
        """Return the parameter-to-checkpoint key mapping for the local experts."""
        gate_up_keys = []
        down_keys = []
        for e in self.local_expert_ids:
            base = f"{prefix}.experts.{e}"
            gate_up_keys += _fp8_keys(
                config, f"{base}.gate_proj.weight", f"{base}.up_proj.weight"
            )
            down_keys += _fp8_keys(config, f"{base}.down_proj.weight")
        return {
            f"{prefix}.experts.gate_up_proj_weight": gate_up_keys,
            f"{prefix}.experts.down_proj_weight": down_keys,
        }

    def _local_affinities(self, expert_affinities: torch.Tensor) -> torch.Tensor:
        """>>> PARALLELISM: Map the global affinities to the local experts. <<<"""
        if self.ep_degree <= 1:
            return expert_affinities
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        # SPMD: the EP rank is a runtime tensor, so all ranks trace one graph.
        ep_rank = get_neuron_ep_group().rank_in_group_tensor.to(torch.int32)
        local_expert_indices = (
            torch.arange(
                self.num_local_experts,
                device=expert_affinities.device,
                dtype=torch.int32,
            )
            + ep_rank * self.num_local_experts
        )
        return NF.get_local_expert_affinities(expert_affinities, local_expert_indices)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        expert_affinities: torch.Tensor,
        positions: torch.Tensor | None,
    ) -> torch.Tensor:
        """Prefill: blockwise MoE with the CTE kernel.

        >>> PARALLELISM: SP input → TP all-gather → local experts → combine →
        SP output <<<
        """
        # True = real token. The prompt is padded at its end, so the real
        # tokens are the ones up to the largest position.
        padding_mask = None
        if positions is not None:
            last_real_idx = torch.argmax(positions)
            token_indices = torch.arange(positions.shape[0], device=positions.device)
            padding_mask = token_indices <= last_real_idx

        if self.tp_group.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        expert_affinities = self._local_affinities(expert_affinities)

        (
            expert_affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=self.num_local_experts,
            num_experts_per_token=self.num_experts_per_token,
            block_size=self.block_size,
            moe_group=self.ep_tp_group,
            tp_degree=1,
            padding_mask=padding_mask,
        )

        output = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=self.gate_up_proj_weight,
            down_proj_weight=self.down_proj_weight,
            # <-- MODEL-SPECIFIC: SwiGLU (silu(gate) * up), no bias, no clamps
            activation_function=ActFnType.SiLU,
            block_size=self.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        # >>> PARALLELISM: Combine and return to the SP layout <<<
        # Add the expert outputs of the ranks in float32, as the decode does.
        if self.tp_group.world_size > 1:
            if self.ep_degree > 1:
                output = self.tp_group.reduce_scatter(
                    output.to(torch.float32), dim=0
                ).to(output.dtype)
            else:
                # Each rank holds all experts, so each rank has the full result.
                output = shard_select(output, 0, self.tp_group)
        return output

    def forward_decode(
        self, hidden_states: torch.Tensor, expert_affinities: torch.Tensor
    ) -> torch.Tensor:
        """Decode: dense loop over the local experts.

        The decode batch is small, and each rank has few local experts. A dense
        loop computes each local expert for all tokens. Unselected tokens have
        an affinity of 0. The sum stays in float32 through the EP all-reduce,
        so the result has one BF16 rounding, at the end.
        """
        expert_affinities = self._local_affinities(expert_affinities)
        hidden_states = hidden_states.to(self.gate_up_proj_weight.dtype)

        output = torch.zeros(
            hidden_states.shape, dtype=torch.float32, device=hidden_states.device
        )
        inter = self.intermediate_size
        for e in range(self.num_local_experts):
            gate_up = hidden_states @ self.gate_up_proj_weight[e].reshape(
                self.hidden_size, 2 * inter
            )
            act = nn.functional.silu(gate_up[:, :inter]) * gate_up[:, inter:]
            expert_out = act @ self.down_proj_weight[e]
            output = output + expert_affinities[:, e : e + 1].to(
                torch.float32
            ) * expert_out.to(torch.float32)

        # >>> PARALLELISM: EP combine <<<
        if self.ep_degree > 1 and self.tp_group.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output.to(hidden_states.dtype)


# =============================================================================
# Section 6: Shared expert
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (SwiGLU, block FP8 checkpoint)
# =============================================================================


class Kolibri1SharedExpert(nn.Module):
    """Shared SwiGLU expert with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - Prefill: all-gather → compute → reduce-scatter (SP)
    - Decode: compute → all-reduce
    """

    def __init__(self, config: Kolibri1Config):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        intermediate = config.shared_expert_intermediate_size
        if intermediate % self.world_size != 0:
            raise ValueError(
                f"shared_expert_intermediate_size ({intermediate}) does not divide "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )
        self.intermediate_size_per_rank = intermediate // self.world_size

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

        gate_up_loader = _fp8_wrap(
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
            config,
        )
        down_loader = _fp8_wrap(
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
            config,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        if not is_prefill:
            return self.forward_decode(hidden_states)

        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        # Add the TP partial sums in float32, as the decode does.
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output.to(torch.float32), dim=0).to(
                output.dtype
            )
        return output

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Decode: plain torch SwiGLU, as the routed experts use in decode.

        All projections, the activation and the TP all-reduce are in float32,
        so the result has one BF16 rounding.
        """
        out_dtype = self.gate_proj_weight.dtype
        x = hidden_states.to(torch.float32)
        gate = x @ self.gate_proj_weight.to(torch.float32)
        up = x @ self.up_proj_weight.to(torch.float32)
        act = nn.functional.silu(gate) * up
        output = act @ self.down_proj_weight.to(torch.float32)
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output.to(out_dtype)


class Kolibri1SparseMoeBlock(nn.Module):
    """Router + routed experts + shared expert.

    <-- MODEL-SPECIFIC: output = routed(h) + shared(h).
    """

    def __init__(self, config: Kolibri1Config):
        super().__init__()
        self.dtype = config.torch_dtype
        self.gate = Kolibri1Router(config)
        self.experts = Kolibri1Experts(config)
        self.shared_experts = Kolibri1SharedExpert(config)

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, is_decode: bool
    ) -> torch.Tensor:
        # Route on the float32 input. The decoder layer gives the float32
        # output of the norm, so the router does not see its BF16 rounding.
        expert_affinities = self.gate(hidden_states)
        hidden_states = hidden_states.to(self.dtype)
        if is_decode:
            routed = self.experts.forward_decode(hidden_states, expert_affinities)
        else:
            routed = self.experts.forward_prefill(
                hidden_states, expert_affinities, positions
            )
        shared = self.shared_experts(hidden_states, is_prefill=not is_decode)
        return routed + shared


# =============================================================================
# Section 7: Decoder Layer
# <-- MODEL-SPECIFIC: Sandwich norms around attention and MoE.
# =============================================================================


class Kolibri1DecoderLayer(nn.Module):
    """Single Kolibri 1 decoder layer.

    x = x + post_attn_norm(attn(input_layernorm(x)))
    x = x + post_ffn_norm(moe(post_attention_layernorm(x)))
    """

    def __init__(self, config: Kolibri1Config, layer_idx: int):
        super().__init__()
        eps = config.rms_norm_eps
        dtype = config.torch_dtype
        self.input_layernorm = Kolibri1RMSNorm(config.hidden_size, eps, dtype)
        self.post_attn_norm = Kolibri1RMSNorm(config.hidden_size, eps, dtype)
        self.post_attention_layernorm = Kolibri1RMSNorm(config.hidden_size, eps, dtype)
        self.post_ffn_norm = Kolibri1RMSNorm(config.hidden_size, eps, dtype)
        self.self_attn = Kolibri1Attention(config, layer_idx=layer_idx)
        self.mlp = Kolibri1SparseMoeBlock(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = _is_decode(attn_metadata, self.layer_idx)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = self.post_attn_norm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        # Keep the norm output in float32 for the router. The MoE block casts it
        # to BF16 for the experts.
        hidden_states = self.post_attention_layernorm(hidden_states.to(torch.float32))
        hidden_states = self.mlp(hidden_states, positions, is_decode=is_decode)
        hidden_states = self.post_ffn_norm(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 8: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (layer stack, norm)
# =============================================================================


class Kolibri1Model(nn.Module):
    """Kolibri 1 transformer backbone.

    >>> PARALLELISM: SP during prefill — embed → scatter → layers → all-gather. <<<
    """

    def __init__(self, config: Kolibri1Config):
        super().__init__()
        self.config = config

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
                Kolibri1DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = Kolibri1RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Kolibri1RotaryEmbedding(config)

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
        is_prefill = not _is_decode(attn_metadata)

        # >>> PARALLELISM: scatter_tokens reduce-scatters into the SP layout <<<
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

        # <-- MODEL-SPECIFIC: RoPE for the sliding layers, identity rotation
        # for the NoPE layers. The tables stay in float32. The decode and the
        # cache K apply RoPE in float32.
        rope_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=torch.float32
        )
        nope_embeddings = (
            torch.ones_like(rope_embeddings[0]),
            torch.zeros_like(rope_embeddings[1]),
        )

        for idx, decoder_layer in enumerate(self.layers):
            sliding = self.config.is_sliding(idx)
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=rope_embeddings if sliding else nope_embeddings,
                attn_metadata=attn_metadata,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP — all-gather to the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 9: LM Head + Weight Loading
# Mixed: PARALLELISM (column-parallel LM head) + MODEL-SPECIFIC (weight mappings)
# =============================================================================


class Kolibri1ForCausalLM(nn.Module):
    """Kolibri 1 model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: Untied float32 LM head (head_dtype).
    """

    def __init__(self, config: Kolibri1Config):
        super().__init__()
        self.config = config
        self.model = Kolibri1Model(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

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

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) does not divide by the TP size "
                f"({self.world_size}). Use a TP size that divides it."
            )
        self.head_dtype = config.head_dtype
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=self.head_dtype,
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
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if spec_decode_metadata is not None:
            raise ValueError(
                "Kolibri 1 on Neuron does not support speculative decoding. "
                "Remove --speculative-config."
            )
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        is_prefill = not _is_decode(attn_metadata)

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) must be larger than the TP size "
                f"({self.world_size}) and divide by it for SP. Use a prefill "
                "bucket that is a multiple of the TP size."
            )

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )

        if (
            not is_prefill
            and max_query_len == 1
            and hidden_states.shape[0] == sampling_positions.shape[0]
        ):
            hidden_states_for_logits = hidden_states
        else:
            hidden_states_for_logits = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )

        logits = self.lm_head(hidden_states_for_logits.to(self.head_dtype))

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        gathered_logits = None
        if self._gather_logits:
            if self.world_size > 1:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Kolibri1Config.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

    def get_kv_spec(self):
        # All layers declare full attention, so all layers share one KV cache
        # group without block-table trimming. The sliding-window layers apply
        # the window in the attention mask.
        layers = []
        for i, layer in enumerate(self.model.layers):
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Allocate the KV cache before you bind it."
                )
            layer.self_attn.bind_kv_cache(
                kv_caches[layer_name][0], kv_caches[layer_name][1]
            )

    # ── Weight Loading ────────────────────────────────────────────────────

    def checkpoint_mappings(self) -> dict:
        """Return the mapping from parameter names to checkpoint keys.

        <-- MODEL-SPECIFIC: Kolibri 1 HF keys. Block FP8 weights list each
        weight key with its weight_scale_inv key.
        """
        config = self.config
        mappings = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            "lm_head.weight": "lm_head.weight",
            "model.norm.weight": "model.norm.weight",
        }
        for layer_id, layer in enumerate(self.model.layers):
            prefix = f"model.layers.{layer_id}"
            attn = f"{prefix}.self_attn"
            mappings[f"{attn}.qkv_proj_weight"] = _fp8_keys(
                config,
                f"{attn}.q_proj.weight",
                f"{attn}.k_proj.weight",
                f"{attn}.v_proj.weight",
            )
            mappings[f"{attn}.o_proj_weight"] = _fp8_keys(
                config, f"{attn}.o_proj.weight"
            )
            mappings[f"{attn}.q_norm.weight"] = f"{attn}.q_norm.weight"
            mappings[f"{attn}.k_norm.weight"] = f"{attn}.k_norm.weight"

            for norm in (
                "input_layernorm",
                "post_attn_norm",
                "post_attention_layernorm",
                "post_ffn_norm",
            ):
                mappings[f"{prefix}.{norm}.weight"] = f"{prefix}.{norm}.weight"

            mlp = f"{prefix}.mlp"
            mappings[f"{mlp}.gate.weight"] = f"{mlp}.gate.weight"
            mappings[f"{mlp}.gate.expert_bias"] = f"{prefix}.moe.router.expert_bias"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{mlp}.shared_experts.{proj}_weight"] = _fp8_keys(
                    config, f"{mlp}.shared_experts.{proj}.weight"
                )
            mappings.update(layer.mlp.experts.checkpoint_mappings(mlp, config))
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the weights of the Kolibri 1 HF checkpoint.

        >>> PARALLELISM: The weight loaders do the TP sharding; the mappings
        list only the local experts of this EP rank. <<<
        The loader casts each tensor to the dtype of its parameter (BF16, or
        float32 for the LM head and the router).
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        ).state_dict
        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Skip weight loading during CPU compile. No scale constants exist."""
        return None
