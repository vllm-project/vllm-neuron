# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GLM-4.5 MoE BF16 Implementation
===============================

Implementation of GLM-4.5 MoE (Glm4MoeForCausalLM) for the Neuron backend.
The layout of the module follows the plugin's Qwen3 model
(``vllm_neuron/model/qwen3/model.py``).

Reference model: zai-org/GLM-4.5-Air (46 layers, 96Q/8KV GQA, head_dim=128,
layer 0 dense, layers 1..45 MoE with 128 experts, top-8, 1 shared expert).

Supported parallelism: TP with SP prefill. The routed experts shard over the
TP group (expert parallelism inside the TP group). At TP=32 each rank holds
4 routed experts, 1/32 of the shared expert, 4 padded Q heads and 1 KV head.

Key differences from Qwen3:
  - QKV bias. No QK-norm.
  - Partial RoPE: only the first ``rotary_dim`` channels of each head rotate,
    with the HF ``rotate_half`` pairing inside that slice. The loader permutes
    the Q and K output channels inside each head, so that the standard
    full-head ``rotate_half`` gives the same result. The frequencies of
    the pass-through channels are 0 (cos=1, sin=0). Q and K use the same
    permutation, so the attention scores do not change. V and O-proj do not
    change.
  - Each rank holds one KV head and the Q heads of one KV group or of part of
    one group. The 12 Q heads of a KV group do not divide by every TP degree,
    so the loader pads each KV group to 16 Q heads. A pad head has zero Q
    weights, zero Q bias, and zero O-proj rows, so it adds exactly zero to the
    output.
  - Layer 0 is a dense MLP. The loader zero-pads its intermediate dim to a
    multiple of 128 per rank. silu(0) * 0 = 0, so the result does not change.
  - MoE router: sigmoid scores. The correction bias changes the expert
    selection only. The weights come from the scores without the bias, and
    are normalized. The router runs in FP32 in torch, because NF.router adds
    its bias to the logits, which also changes the weights.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code that other models can reuse.
  # <-- MODEL-SPECIFIC: ...    Code specific to GLM-4.5 MoE.
"""

import logging
import math

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed.parallel_state import get_tp_group
from transformers import PretrainedConfig

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

import vllm_neuron.nn as neuron_nn
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding

from .config import Glm4MoeConfig

logger = logging.getLogger(__name__)

# <-- MODEL-SPECIFIC: Each KV group is padded to this number of Q heads.
PADDED_Q_HEADS_PER_KV_GROUP = 16

# Finite sentinel values. BF16 and FP32 both hold these values without
# overflow to -inf.
# The router gives this score to an expert that a max pass removed. A real
# score (sigmoid plus the correction bias) is much larger.
ROUTER_REMOVED_SCORE = -1.0e9
# The smallest denominator for the normalization of the routing weights.
ROUTER_MIN_WEIGHT_SUM = 1.0e-20
# The attention gives this score to a masked key position.
ATTENTION_MASK_VALUE = -1.0e9


# =============================================================================
# Section 0: Layout helpers (pure torch, CPU-testable)
# =============================================================================


def rope_channel_permutation(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """Return the in-head channel permutation for partial RoPE.

    The result ``perm`` gives ``new[j] = orig[perm[j]]``. After the permutation,
    a full-head ``rotate_half`` pairs the same channels as the HF partial
    ``rotate_half`` on ``orig[:rotary_dim]``. The pass-through channels go to
    the positions that get a zero frequency from :func:`partial_rope_inv_freq`.

    Example::

        >>> rope_channel_permutation(8, 4).tolist()
        [0, 1, 4, 5, 2, 3, 6, 7]
    """
    half_d = head_dim // 2
    half_r = rotary_dim // 2
    n_pass = half_d - half_r
    first = list(range(0, half_r)) + list(range(rotary_dim, rotary_dim + n_pass))
    second = list(range(half_r, rotary_dim)) + list(
        range(rotary_dim + n_pass, head_dim)
    )
    # Use an explicit CPU device. The runner builds the model in a meta device
    # context, and the weight loaders apply this index to CPU checkpoint rows.
    # A meta index gives values that are not initialized.
    return torch.tensor(first + second, dtype=torch.long, device="cpu")


def partial_rope_inv_freq(
    head_dim: int, rotary_dim: int, rope_theta: float, device=None
) -> torch.Tensor:
    """Return ``head_dim // 2`` inverse frequencies for the permuted layout.

    The first ``rotary_dim // 2`` values are the HF values. The other values
    are 0, so these channels pass through (cos=1, sin=0).

    Example::

        >>> partial_rope_inv_freq(8, 4, 10000.0).tolist()
        [1.0, 0.009999999776482582, 0.0, 0.0]
    """
    half_d = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float, device=device)
            / rotary_dim
        )
    )
    pad = torch.zeros(half_d - inv_freq.shape[0], dtype=torch.float, device=device)
    return torch.cat([inv_freq, pad])


def padded_q_heads_for_rank(
    rank: int, world_size: int, num_q_heads: int, num_kv_heads: int
) -> tuple[list[int], int]:
    """Return the real Q head index for each local padded head, and the KV head.

    The value -1 marks a pad head. Padded head ``p`` belongs to KV group
    ``p // 16`` and slot ``p % 16``. Slots below ``num_q_heads // num_kv_heads``
    are real heads.

    Example::

        >>> padded_q_heads_for_rank(3, 32, 96, 8)
        ([-1, -1, -1, -1], 0)
        >>> padded_q_heads_for_rank(4, 32, 96, 8)
        ([12, 13, 14, 15], 1)
    """
    group = num_q_heads // num_kv_heads
    total = PADDED_Q_HEADS_PER_KV_GROUP * num_kv_heads
    per_rank = total // world_size
    heads = []
    for p in range(rank * per_rank, (rank + 1) * per_rank):
        kv, slot = divmod(p, PADDED_Q_HEADS_PER_KV_GROUP)
        heads.append(kv * group + slot if slot < group else -1)
    kv_head = (rank * per_rank) // PADDED_Q_HEADS_PER_KV_GROUP
    return heads, kv_head


def _head_rows(
    tensor_slice, heads: list[int], head_dim: int, perm: torch.Tensor | None
) -> torch.Tensor:
    """Gather per-head rows (dim 0) from a checkpoint slice. -1 gives zeros."""
    parts = []
    for h in heads:
        if h < 0:
            shape = list(tensor_slice.get_shape())
            shape[0] = head_dim
            dtype = tensor_slice[0:1].dtype
            parts.append(torch.zeros(shape, dtype=dtype))
            continue
        rows = tensor_slice[h * head_dim : (h + 1) * head_dim]
        if perm is not None:
            # A meta index cannot move to the device of the rows, so this
            # operation fails instead of reading memory that is not initialized.
            rows = rows[perm.to(rows.device)]
        parts.append(rows)
    return torch.cat(parts, dim=0)


def glm4_moe_route(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> torch.Tensor:
    """Return the dense [T, E] FP32 routing weights of the GLM-4.5 router.

    The correction bias changes the expert selection only. The weights come
    from the sigmoid scores without the bias. This function supports
    ``n_group == 1`` only.

    The selection uses ``top_k`` max passes with a dense mask. It has no
    top-k index, gather, scatter, or cumulative-sum operation, so the device
    graph stays dense. Each pass selects exactly one expert. On a tie, the
    pass selects the expert with the lowest index. All sentinel values are
    finite.

    Example::

        >>> torch.manual_seed(0)
        >>> w = glm4_moe_route(torch.randn(2, 8), torch.randn(4, 8),
        ...                    torch.zeros(4), 2, True, 1.0)
        >>> w.shape, bool(torch.allclose(w.sum(-1), torch.ones(2)))
        (torch.Size([2, 4]), True)
    """
    logits = F.linear(hidden_states.to(torch.float32), router_weight.float())
    scores = torch.sigmoid(logits)
    remaining = scores + correction_bias.float()
    num_experts = scores.shape[-1]
    # Use FP32 expert indices. FP32 holds each index exactly, and the max and
    # min passes then use one dtype only.
    expert_idx = torch.arange(num_experts, device=scores.device, dtype=torch.float32)
    expert_idx = expert_idx.view(1, num_experts)
    # Use finite sentinels. A cast of the FP32 minimum to BF16 gives -inf.
    removed = torch.full_like(remaining, ROUTER_REMOVED_SCORE)
    no_index = torch.full_like(remaining, float(num_experts))
    selected = torch.zeros_like(scores, dtype=torch.bool)
    for _ in range(top_k):
        best = remaining.amax(dim=-1, keepdim=True)
        # On a tie, keep the hit with the lowest expert index.
        first = torch.where(remaining >= best, expert_idx, no_index).amin(
            dim=-1, keepdim=True
        )
        hit = expert_idx == first
        selected = selected | hit
        remaining = torch.where(hit, removed, remaining)
    weights = torch.where(selected, scores, torch.zeros_like(scores))
    if norm_topk_prob:
        # The sigmoid score of a selected expert is more than 0. The clamp
        # prevents a division by zero if the score underflows.
        denom = weights.sum(dim=-1, keepdim=True).clamp(min=ROUTER_MIN_WEIGHT_SUM)
        weights = weights / denom
    return weights * routed_scaling_factor


def glm4_moe_paged_attention(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_ctx: torch.Tensor | None,
    v_ctx: torch.Tensor | None,
    prior_len: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Return the causal attention output for B sequences in FP32 torch.

    Each sequence has ``S`` active tokens and ``prior_len[b]`` prior tokens.
    The prior keys and values come from the gathered paged cache. The active
    keys and values come from the current step, and not from the cache.

    The function reads a cache position only when the position is lower than
    ``prior_len[b]``. It sets the other cache positions to zero with
    ``torch.where`` before the matmuls. Thus an unwritten slot, a null-block
    slot, or a NaN in the cache cannot change the output.

    Args:
        q: ``[B, Hq, S, D]`` queries after RoPE.
        k_new: ``[B, S, D]`` keys of the active tokens after RoPE.
        v_new: ``[B, S, D]`` values of the active tokens.
        k_ctx: ``[B, S_ctx, D]`` gathered cache keys, or None for no prior tokens.
        v_ctx: ``[B, S_ctx, D]`` gathered cache values, or None.
        prior_len: ``[B]`` integer count of prior tokens, or None.
        scale: Softmax scale.

    Returns:
        ``[B, Hq, S, D]`` FP32 attention output.

    Example::

        >>> torch.manual_seed(0)
        >>> q = torch.randn(1, 2, 3, 4)
        >>> k, v = torch.randn(1, 3, 4), torch.randn(1, 3, 4)
        >>> glm4_moe_paged_attention(q, k, v, None, None, None, 0.5).shape
        torch.Size([1, 2, 3, 4])
    """
    q = q.float()
    k_new = k_new.float()
    v_new = v_new.float()
    S = q.shape[2]
    # Use a finite mask value. A cast of the FP32 minimum to BF16 gives -inf,
    # and -inf can give NaN in the softmax.
    lowest = ATTENTION_MASK_VALUE

    # Active tokens: causal mask on the token index in the step.
    q_idx = torch.arange(S, device=q.device).unsqueeze(1)
    k_idx = torch.arange(S, device=q.device).unsqueeze(0)
    causal = (k_idx <= q_idx).view(1, 1, S, S)
    scores_new = torch.einsum("bhsd,btd->bhst", q, k_new) * scale
    scores_new = torch.where(causal, scores_new, torch.full_like(scores_new, lowest))

    if k_ctx is None:
        probs = torch.softmax(scores_new, dim=-1)
        return torch.einsum("bhst,btd->bhsd", probs, v_new)

    S_ctx = k_ctx.shape[1]
    ctx_pos = torch.arange(S_ctx, device=q.device).view(1, S_ctx)
    valid = ctx_pos < prior_len.reshape(-1, 1).to(ctx_pos.dtype)  # [B, S_ctx]
    valid_kv = valid.unsqueeze(-1)
    k_ctx = k_ctx.float()
    v_ctx = v_ctx.float()
    k_ctx = torch.where(valid_kv, k_ctx, torch.zeros_like(k_ctx))
    v_ctx = torch.where(valid_kv, v_ctx, torch.zeros_like(v_ctx))
    scores_ctx = torch.einsum("bhsd,bcd->bhsc", q, k_ctx) * scale
    scores_ctx = torch.where(
        valid.view(-1, 1, 1, S_ctx), scores_ctx, torch.full_like(scores_ctx, lowest)
    )

    probs = torch.softmax(torch.cat([scores_ctx, scores_new], dim=-1), dim=-1)
    probs_ctx, probs_new = torch.split(probs, [S_ctx, S], dim=-1)
    return torch.einsum("bhsc,bcd->bhsd", probs_ctx, v_ctx) + torch.einsum(
        "bhst,btd->bhsd", probs_new, v_new
    )


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply full-head ``rotate_half`` RoPE. ``cos`` and ``sin`` broadcast to ``x``."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def _tp_sum(tp_group, partial: torch.Tensor, scatter: bool) -> torch.Tensor:
    """Sum the ``[T, H]`` partials of all TP ranks in FP32.

    A BF16 collective rounds each partial sum. At TP N this adds up to N - 1
    roundings that the single-device reference does not have. Thus the
    collective uses FP32, and the result goes back to the input dtype.
    ``scatter`` selects the reduce-scatter (prefill). Otherwise the function
    uses the all-reduce (decode).
    """
    out_dtype = partial.dtype
    partial = partial.to(torch.float32)
    if scatter:
        partial = tp_group.reduce_scatter(partial, dim=0)
    else:
        # Use the return value. The upstream API is out-of-place, and the
        # Neuron communicator also returns the reduced tensor.
        partial = tp_group.all_reduce(partial)
    return partial.to(out_dtype)


# =============================================================================
# Section 1: RMS Normalization
# =============================================================================


class Glm4MoeRMSNorm(nn.Module):
    """RMS Normalization. HF order: weight * x.to(input_dtype)."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding (partial, permuted layout)
# =============================================================================


class Glm4MoeRotaryEmbedding(nn.Module):
    """Partial RoPE in the permuted channel layout. Returns full-head cos/sin."""

    def __init__(self, config: Glm4MoeConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = partial_rope_inv_freq(
            self.head_dim, self.rotary_dim, self.rope_theta, device=device
        )  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# =============================================================================


class Glm4MoeAttention(nn.Module):
    """GQA attention with QKV bias, padded Q heads, and partial RoPE.

    >>> PARALLELISM: TP <<<
    - Padded Q heads (16 per KV group) shard across TP ranks.
    - One KV head per rank. KV heads replicate when TP > num_kv_heads.
    - Prefill: all-gather, QKV, RoPE, attention, O-proj, reduce-scatter.
    - Decode: QKV, RoPE, attention, O-proj, all-reduce.
    - Both phases use torch operations. See :func:`glm4_moe_paged_attention`.
    """

    def __init__(self, config: Glm4MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # <-- MODEL-SPECIFIC: Pad Q heads to 16 per KV group.
        self.num_padded_heads = PADDED_Q_HEADS_PER_KV_GROUP * self.num_key_value_heads
        self.num_attention_heads_per_rank = self.num_padded_heads // self.world_size
        self.num_key_value_heads_per_rank = 1
        self.num_kv_replicas = self.world_size // self.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads_per_rank

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.head_dim
        qkv_size = q_size + 2 * kv_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.qkv_proj_bias = nn.Parameter(torch.zeros(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """<-- MODEL-SPECIFIC: Padded heads and the partial-RoPE permutation."""
        head_dim = self.head_dim
        num_q = self.num_attention_heads
        num_kv = self.num_key_value_heads
        world_size = self.world_size
        perm = rope_channel_permutation(head_dim, self.rotary_dim)

        def qkv_rows(slices, rank):
            q_s, k_s, v_s = slices
            heads, kv_head = padded_q_heads_for_rank(rank, world_size, num_q, num_kv)
            q = _head_rows(q_s, heads, head_dim, perm)
            k = _head_rows(k_s, [kv_head], head_dim, perm)
            v = _head_rows(v_s, [kv_head], head_dim, None)
            return torch.cat([q, k, v], dim=0)

        def qkv_weight(slices, rank):
            # HF stores [out, in]. The parameter is [in, out].
            return qkv_rows(slices, rank).T

        def o_proj_weight(slices, rank):
            heads, _ = padded_q_heads_for_rank(rank, world_size, num_q, num_kv)
            full = slices[0]
            hidden = full.get_shape()[0]
            parts = []
            for h in heads:
                if h < 0:
                    parts.append(torch.zeros(hidden, head_dim, dtype=full[0:1].dtype))
                else:
                    parts.append(full[:, h * head_dim : (h + 1) * head_dim])
            return torch.cat(parts, dim=1).T

        set_weight_loader(
            self.qkv_proj_weight, SafetensorsWeightLoader(transform=qkv_weight)
        )
        set_weight_loader(
            self.qkv_proj_bias, SafetensorsWeightLoader(transform=qkv_rows)
        )
        set_weight_loader(
            self.o_proj_weight, SafetensorsWeightLoader(transform=o_proj_weight)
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
        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # ── Prefill path ──────────────────────────────────────────────────────

    def _qkv_rope(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """<-- MODEL-SPECIFIC: QKV projection with bias, then the permuted RoPE.

        Returns ``q`` ``[T, Hq, D]``, ``k`` ``[T, D]`` and ``v`` ``[T, D]``.
        """
        tokens = hidden_states.shape[0]
        qkv = hidden_states @ self.qkv_proj_weight + self.qkv_proj_bias
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim)
        cos, sin = position_embeddings
        cos = cos.to(q.dtype)
        sin = sin.to(q.dtype)
        q = _apply_rope(q, cos.unsqueeze(1), sin.unsqueeze(1))
        k = _apply_rope(k, cos, sin)
        return q, k, v

    def _write_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write the ``[T, D]`` keys and values of the active tokens to the cache."""
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        if self.k_cache.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
            k = (k * self.k_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
            v = (v * self.v_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
        head_indices = torch.zeros(
            slot_mapping.shape[0], dtype=torch.long, device=k.device
        )
        self.k_cache.index_put_(
            (block_indices, head_indices, position_indices), k.to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            (block_indices, head_indices, position_indices), v.to(self.v_cache.dtype)
        )

    def _gather_kv(
        self, block_table: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather the ``[B, S_ctx, D]`` cache keys and values of each sequence."""
        bt = block_table.clamp_min(0).to(torch.long)  # [B, nb]
        B, nb = bt.shape
        k_ctx = self.k_cache[bt][:, :, 0]  # [B, nb, block_size, D]
        v_ctx = self.v_cache[bt][:, :, 0]
        k_ctx = k_ctx.reshape(B, -1, self.head_dim).float()
        v_ctx = v_ctx.reshape(B, -1, self.head_dim).float()
        if self.k_cache.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
            k_ctx = k_ctx / self.k_scale.float()
            v_ctx = v_ctx / self.v_scale.float()
        return k_ctx, v_ctx

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_table: torch.Tensor,
        prior_len: torch.Tensor | None,
        num_seqs: int,
    ) -> torch.Tensor:
        """Return the ``[T, Hq * D]`` attention output of the active tokens.

        ``T`` is ``num_seqs * S``. The tokens of one sequence are contiguous.
        """
        tokens = q.shape[0]
        S = tokens // num_seqs
        hq, d = self.num_attention_heads_per_rank, self.head_dim
        q_b = q.view(num_seqs, S, hq, d).transpose(1, 2)
        k_b = k.reshape(num_seqs, S, d)
        v_b = v.reshape(num_seqs, S, d)
        if prior_len is None:
            k_ctx = v_ctx = None
        else:
            k_ctx, v_ctx = self._gather_kv(block_table[:num_seqs])
        out = glm4_moe_paged_attention(
            q_b, k_b, v_b, k_ctx, v_ctx, prior_len, self.scaling
        )  # [B, Hq, S, D]
        return out.transpose(1, 2).reshape(tokens, hq * d).to(self.dtype)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """>>> PARALLELISM: TP attention on all tokens, reduce-scatter to SP. <<<

        The prefill path uses torch operations only. It reads only the prior
        positions from the cache. See :func:`glm4_moe_paged_attention`.
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]

        q, k, v = self._qkv_rope(hidden_states, position_embeddings)
        self._write_kv(k, v, meta["slot_mapping"], meta["block_size"])

        # One sequence in each prefill step. The segmented route of the runner
        # gives the count of prior tokens. Without it, no prior tokens exist.
        cached_seq_len = meta.get("cached_seq_len")
        prior_len = None
        if meta.get("kv_segment_size") and cached_seq_len is not None:
            prior_len = cached_seq_len.reshape(-1)[:1]
        attn_output = self._attend(
            q, k, v, meta["block_table_tensor"], prior_len, num_seqs=1
        )

        # Output projection (no bias)
        attn_output = attn_output @ self.o_proj_weight

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = _tp_sum(self.tp_group, attn_output, scatter=True)

        return attn_output.contiguous()

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """>>> PARALLELISM: TP attention, one KV head per rank, all-reduce. <<<

        This path uses torch operations, like the prefill path. It reads only
        the prior positions from the cache. The prior length of each sequence
        is the position of its first active token.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens = hidden_states.shape[0]
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"Decode token count ({tokens}) is not a multiple of the batch size "
            f"({B}). Use a decode bucket that is a multiple of the batch size."
        )
        assert positions is not None

        hidden_states = hidden_states.to(self.dtype)
        q, k, v = self._qkv_rope(hidden_states, position_embeddings)
        self._write_kv(k, v, meta["slot_mapping"], meta["block_size"])

        prior_len = positions.reshape(B, S_decode)[:, 0]
        attn_output = self._attend(q, k, v, block_table, prior_len, num_seqs=B)
        output = attn_output @ self.o_proj_weight

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            output = _tp_sum(self.tp_group, output, scatter=False)

        return output


# =============================================================================
# Section 4: Dense MLP (layer 0)
# =============================================================================


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _padded_intermediate_loader(
    intermediate_size: int, world_size: int, padded_per_rank: int, is_down: bool
) -> SafetensorsWeightLoader:
    """Shard the intermediate dim in contiguous chunks and zero-pad each chunk."""
    real_per_rank = math.ceil(intermediate_size / world_size)

    def transform(slices, rank):
        s = slices[0]
        start = min(rank * real_per_rank, intermediate_size)
        end = min(start + real_per_rank, intermediate_size)
        # HF gate/up: [I, H]. HF down: [H, I].
        part = s[:, start:end] if is_down else s[start:end, :]
        # Parameter layout: gate/up [H, I_pad], down [I_pad, H].
        part = part.T
        pad = padded_per_rank - (end - start)
        if pad > 0:
            if is_down:
                zeros = torch.zeros(pad, part.shape[1], dtype=part.dtype)
                part = torch.cat([part, zeros], dim=0)
            else:
                zeros = torch.zeros(part.shape[0], pad, dtype=part.dtype)
                part = torch.cat([part, zeros], dim=1)
        return part

    return SafetensorsWeightLoader(transform=transform)


class Glm4MoeMLP(nn.Module):
    """Dense SiLU MLP with TP intermediate sharding and zero padding."""

    def __init__(self, config: Glm4MoeConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.hidden_size = config.hidden_size
        # <-- MODEL-SPECIFIC: Each rank holds ceil(10944 / TP) channels (342 at
        # TP 32), zero-padded to a multiple of 128 (384 at TP 32).
        self.intermediate_size_per_rank = _round_up(
            math.ceil(config.intermediate_size / self.world_size), 128
        )
        dtype = config.torch_dtype
        H, inter = config.hidden_size, self.intermediate_size_per_rank
        self.gate_proj_weight = nn.Parameter(torch.empty(H, inter, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(H, inter, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, H, dtype=dtype))

        gate_up = _padded_intermediate_loader(
            config.intermediate_size, self.world_size, inter, is_down=False
        )
        down = _padded_intermediate_loader(
            config.intermediate_size, self.world_size, inter, is_down=True
        )
        set_weight_loader(self.gate_proj_weight, gate_up)
        set_weight_loader(self.up_proj_weight, gate_up)
        set_weight_loader(self.down_proj_weight, down)

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<"""
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: Torch MLP over the real and the zero channels of
        # this rank. Only layer 0 is dense.
        hidden_states = hidden_states.to(self.gate_proj_weight.dtype)
        output = (
            F.silu(hidden_states @ self.gate_proj_weight)
            * (hidden_states @ self.up_proj_weight)
        ) @ self.down_proj_weight

        if self.world_size > 1:
            output = _tp_sum(self.tp_group, output, scatter=is_prefill)
        return output


# =============================================================================
# Section 5: MoE block (layers 1..N-1)
# =============================================================================


class Glm4MoeMoE(nn.Module):
    """Sigmoid-routed MoE with one shared expert.

    >>> PARALLELISM: Experts shard over the TP group. <<<
    Each rank holds ``n_routed_experts / TP`` routed experts with the full
    intermediate dim, and ``1 / TP`` of the shared-expert intermediate dim.
    The router is replicated. Each rank computes its local experts for all
    tokens, scales them by the dense routing weights (zero for a token that
    did not select the expert), and adds its shared-expert partial. One
    reduce-scatter (prefill) or all-reduce (decode) gives the HF sum.

    All ranks share one traced graph. Thus the forward selects the local
    routing columns from the rank tensor, and not from a Python rank.
    """

    def __init__(self, config: Glm4MoeConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.hidden_size = config.hidden_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_local_experts = self.num_experts // self.world_size
        self.dtype = config.torch_dtype

        H = config.hidden_size
        inter = config.moe_intermediate_size
        shared_total = config.moe_intermediate_size * config.n_shared_experts
        # <-- MODEL-SPECIFIC: 1408 / TP shared channels for each rank (44 at
        # TP 32). Pad each rank to a multiple of 128 with zeros. A zero channel
        # adds 0.
        Is = _round_up(shared_total // self.world_size, 128)
        E = self.num_local_experts
        dtype = config.torch_dtype

        # <-- MODEL-SPECIFIC: FP32 router weight and correction bias (HF keeps
        # e_score_correction_bias in FP32 and computes the logits in FP32).
        self.gate_weight = nn.Parameter(
            torch.empty(self.num_experts, H, dtype=torch.float32)
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32)
        )

        self.experts_gate_weight = nn.Parameter(torch.empty(E, H, inter, dtype=dtype))
        self.experts_up_weight = nn.Parameter(torch.empty(E, H, inter, dtype=dtype))
        self.experts_down_weight = nn.Parameter(torch.empty(E, inter, H, dtype=dtype))

        self.shared_gate_weight = nn.Parameter(torch.empty(H, Is, dtype=dtype))
        self.shared_up_weight = nn.Parameter(torch.empty(H, Is, dtype=dtype))
        self.shared_down_weight = nn.Parameter(torch.empty(Is, H, dtype=dtype))

        def stack_transposed(slices, rank):
            # One slice for each local expert. HF [out, in] -> param [in, out].
            return torch.stack([s[:].T for s in slices], dim=0)

        stacked = SafetensorsWeightLoader(transform=stack_transposed)
        set_weight_loader(self.experts_gate_weight, stacked)
        set_weight_loader(self.experts_up_weight, stacked)
        set_weight_loader(self.experts_down_weight, stacked)

        gate_up = _padded_intermediate_loader(
            shared_total, self.world_size, Is, is_down=False
        )
        down = _padded_intermediate_loader(
            shared_total, self.world_size, Is, is_down=True
        )
        set_weight_loader(self.shared_gate_weight, gate_up)
        set_weight_loader(self.shared_up_weight, gate_up)
        set_weight_loader(self.shared_down_weight, down)

    def local_partial(
        self, hidden_states: torch.Tensor, rank: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return this rank's [T, H] partial sum (local experts + shared slice).

        ``rank`` is the TP rank tensor. When it is ``None``, the method uses
        ``tp_group.rank_in_group_tensor``.
        """
        hidden_states = hidden_states.to(self.dtype)
        routing = glm4_moe_route(
            hidden_states,
            self.gate_weight,
            self.e_score_correction_bias,
            self.top_k,
            self.norm_topk_prob,
            self.routed_scaling_factor,
        )
        # >>> PARALLELISM: SPMD-safe selection of the local expert columns. <<<
        if self.world_size > 1:
            local_routing = shard_select(routing, 1, self.tp_group, rank=rank)
        else:
            local_routing = routing

        shared = (
            F.silu(hidden_states @ self.shared_gate_weight)
            * (hidden_states @ self.shared_up_weight)
        ) @ self.shared_down_weight
        output = shared.to(torch.float32)
        for e in range(self.num_local_experts):
            h = F.silu(hidden_states @ self.experts_gate_weight[e]) * (
                hidden_states @ self.experts_up_weight[e]
            )
            y = h @ self.experts_down_weight[e]
            w = local_routing[:, e : e + 1]
            # A token that did not select the expert adds exactly 0, also when
            # its expert output is not finite.
            contrib = torch.where(w > 0, y * w, torch.zeros_like(w))
            output = output + contrib.to(self.dtype)
        return output.to(self.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<"""
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = self.local_partial(hidden_states, rank=rank)

        if self.world_size > 1:
            output = _tp_sum(self.tp_group, output, scatter=is_prefill)
        return output


# =============================================================================
# Section 6: Decoder Layer
# =============================================================================


class Glm4MoeDecoderLayer(nn.Module):
    """hidden -> RMSNorm -> Attention -> residual -> RMSNorm -> MLP/MoE -> residual."""

    def __init__(self, config: Glm4MoeConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = Glm4MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Glm4MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Glm4MoeAttention(config, layer_idx=layer_idx)
        self.is_moe = layer_idx >= config.first_k_dense_replace
        self.mlp = Glm4MoeMoE(config) if self.is_moe else Glm4MoeMLP(config)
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
        rank: torch.Tensor | None = None,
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
        if self.is_moe:
            hidden_states = self.mlp(hidden_states, is_prefill=not is_decode, rank=rank)
        else:
            hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states
        return hidden_states


# =============================================================================
# Section 7: Model Backbone
# =============================================================================


class Glm4MoeModel(nn.Module):
    """GLM-4.5 MoE backbone. SP during prefill: embed, chunk, layers, all-gather."""

    def __init__(self, config: Glm4MoeConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        # <-- MODEL-SPECIFIC: All decoder layers. The MTP layer is not built.
        self.layers = nn.ModuleList(
            [
                Glm4MoeDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Glm4MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Glm4MoeRotaryEmbedding(config)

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
        sp = max_query_len > decode_token_threshold

        hidden_states = self.embed_tokens(input_ids, scatter_tokens=sp, rank=rank)
        if (
            sp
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
                rank=rank,
            )
        hidden_states = self.norm(hidden_states)

        if sp and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 8: LM Head + Weight Loading
# =============================================================================


def validate_loaded_weights(
    model: nn.Module, state_dict: dict[str, torch.Tensor], rank: int
) -> None:
    """Check that ``state_dict`` gives each parameter of ``model`` a finite value.

    The check runs on the CPU tensors before the device transfer. It finds a
    missing parameter, a shape or dtype mismatch, and a NaN or an infinite
    value. It raises one error that names each defect.

    Args:
        model: The model on the meta device.
        state_dict: The loaded tensors of this rank, by parameter name.
        rank: The TP rank, for the error message.

    Raises:
        RuntimeError: If one or more defects exist.

    Example::

        >>> m = nn.Linear(2, 2, bias=False)
        >>> validate_loaded_weights(m, {"weight": torch.ones(2, 2)}, 0)
    """
    defects = []
    for name, param in model.named_parameters():
        tensor = state_dict.get(name)
        if tensor is None:
            defects.append(f"{name}: no loaded value")
            continue
        if tuple(tensor.shape) != tuple(param.shape) or tensor.dtype != param.dtype:
            defects.append(
                f"{name}: loaded {tuple(tensor.shape)} {tensor.dtype}, "
                f"expected {tuple(param.shape)} {param.dtype}"
            )
            continue
        bad = int((~torch.isfinite(tensor)).sum())
        if bad:
            defects.append(f"{name}: {bad} of {tensor.numel()} values are not finite")
    if defects:
        shown = "\n".join(defects[:50])
        raise RuntimeError(
            f"TP rank {rank} loaded {len(defects)} incorrect weights:\n{shown}\n"
            "Examine the checkpoint files on the node of this rank."
        )
    logger.debug("TP rank %d: all %d loaded weights are finite.", rank, len(state_dict))


@async_speculative_decoding
class Glm4MoeForCausalLM(nn.Module):
    """GLM-4.5 MoE model with a column-parallel LM head (untied)."""

    def __init__(self, config: Glm4MoeConfig):
        super().__init__()
        self.config = config
        self.model = Glm4MoeModel(config)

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
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,  # @async_speculative_decoding injects async-spec args
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length {T} is not valid for sequence parallelism. "
                f"Use a prefill bucket that is larger than {self.world_size} "
                f"and a multiple of {self.world_size}."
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
        config = Glm4MoeConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

    def get_kv_spec(self):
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
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Allocate the KV cache before the first forward."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight Loading ────────────────────────────────────────────────────

    def get_weight_mappings(self, tp_rank: int) -> dict[str, str | list[str]]:
        """Return the parameter -> checkpoint key mappings for one TP rank.

        The routed-expert parameters map to the local experts of ``tp_rank``
        only. The checkpoint keys of the MTP layer (index
        ``num_hidden_layers``) are not mapped.
        """
        mappings = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            "lm_head.weight": "lm_head.weight",
            "model.norm.weight": "model.norm.weight",
        }
        for layer_id, layer in enumerate(self.model.layers):
            p = f"model.layers.{layer_id}"
            for proj in ("weight", "bias"):
                mappings[f"{p}.self_attn.qkv_proj_{proj}"] = [
                    f"{p}.self_attn.q_proj.{proj}",
                    f"{p}.self_attn.k_proj.{proj}",
                    f"{p}.self_attn.v_proj.{proj}",
                ]
            mappings[f"{p}.self_attn.o_proj_weight"] = f"{p}.self_attn.o_proj.weight"
            mappings[f"{p}.input_layernorm.weight"] = f"{p}.input_layernorm.weight"
            mappings[f"{p}.post_attention_layernorm.weight"] = (
                f"{p}.post_attention_layernorm.weight"
            )
            if not layer.is_moe:
                for proj in ("gate", "up", "down"):
                    mappings[f"{p}.mlp.{proj}_proj_weight"] = (
                        f"{p}.mlp.{proj}_proj.weight"
                    )
                continue

            moe = layer.mlp
            mappings[f"{p}.mlp.gate_weight"] = f"{p}.mlp.gate.weight"
            mappings[f"{p}.mlp.e_score_correction_bias"] = (
                f"{p}.mlp.gate.e_score_correction_bias"
            )
            start = tp_rank * moe.num_local_experts
            local = range(start, start + moe.num_local_experts)
            for proj in ("gate", "up", "down"):
                mappings[f"{p}.mlp.experts_{proj}_weight"] = [
                    f"{p}.mlp.experts.{e}.{proj}_proj.weight" for e in local
                ]
                mappings[f"{p}.mlp.shared_{proj}_weight"] = (
                    f"{p}.mlp.shared_experts.{proj}_proj.weight"
                )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from the GLM-4.5 MoE HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP and expert sharding. <<<
        The router weight and the correction bias stay in FP32.
        """
        mappings = self.get_weight_mappings(self.rank)
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        # Load to the CPU first and validate there. The runner then moves the
        # model to the device.
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, torch.device("cpu")
        ).state_dict

        param_dtypes = {name: p.dtype for name, p in self.named_parameters()}
        for name, tensor in rank_sharded.items():
            target_dtype = param_dtypes.get(name, self.config.torch_dtype)
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        validate_loaded_weights(self, rank_sharded, self.rank)
        rank_sharded = {name: t.to(device) for name, t in rank_sharded.items()}

        self._load_kv_cache_scales(checkpoint, device)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the KV cache scales only (CPU compile)."""
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        checkpoint._ensure_indexed()
        self._load_kv_cache_scales(checkpoint, device)

    def _load_kv_cache_scales(
        self, checkpoint: SafetensorsCheckpoint, device: torch.device
    ):
        from vllm_neuron.utils.dtype_utils import QUANTIZED_KV_CACHE_DTYPES
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        if vllm_config.cache_config.cache_dtype not in QUANTIZED_KV_CACHE_DTYPES:
            return

        for layer_id in range(len(self.model.layers)):
            attn = self.model.layers[layer_id].self_attn
            for scale_name in ("k_scale", "v_scale"):
                key = f"model.layers.{layer_id}.self_attn.{scale_name}"
                if key in checkpoint._tensor_name_to_file:
                    val = 1.0 / checkpoint._get_slice(key)[:].to(
                        dtype=torch.bfloat16, device=device
                    )
                else:
                    val = torch.ones(1, dtype=torch.bfloat16, device=device)
                setattr(attn, scale_name, val.reshape(1, 1))
            attn.k_scale_float = attn.k_scale.item()
            attn.v_scale_float = attn.v_scale.item()
