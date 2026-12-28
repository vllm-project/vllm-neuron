# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
AliceAI BF16 Implementation
===========================

AliceAI (``AliceAIForCausalLM``) for the Neuron native route.

Architecture (MODEL-SPECIFIC):
  - 48 decoder layers. Layer ``i`` uses gated full attention when
    ``(i + 1) % 4 == 0``. The other layers use Kimi Delta Attention (KDA).
  - Full attention: 16 query heads, 2 KV heads, head dim 256. The query
    projection also gives a per-head output gate. Q/K get a zero-centered
    RMSNorm before a partial RoPE on the first 64 dims.
  - KDA: 32 heads of 128 dims. Q, K and V each get a depthwise causal conv of
    width 4 and SiLU. The recurrent state of each head is a 128 x 128 matrix
    with a per-key-dim decay gate.
  - MoE: 512 experts, sigmoid top-10 router with a score correction bias, one
    shared expert with a sigmoid gate.
  - Block attention residual: a softmax over depth mixes the completed layer
    blocks and the current partial block into each sublayer input.

Parallelism (TP only, no SP):
  - Every rank holds the full hidden state of each token.
  - Full attention: the rank holds ``16 / tp`` query heads. With more ranks
    than KV heads, each rank keeps a copy of the KV head of its query heads.
  - KDA: the rank holds ``32 / tp`` heads and their recurrent state.
  - MoE: the rank holds experts ``[r * E / tp, (r + 1) * E / tp)`` and a slice
    of the shared expert. The router is replicated.
  - Each sublayer gives a float32 partial output. One float32 all-reduce sums
    the partials, and the sum is rounded to bfloat16 one time.
  - The rank-dependent expert index in ``forward`` uses the rank tensor, so
    all ranks trace one identical graph.

Cache layout (Model Runner V2):
  - Each full attention layer has a paged K/V cache
    ``[num_blocks, kv_heads, block_size, head_dim]``. Prefill and decode
    write the new K/V, then read the cached context of each request row.
  - Each KDA layer declares a ``RecurrentLayerSpec`` with two float32 states:
    the conv history ``[K - 1, channels]`` of the fused q|k|v channels and the
    delta-rule state ``[heads, 128, 128]``. The runner gives the read page,
    the write page and the cold flag of each request row in the metadata of
    the layer.

Kernels: none. Every operation is a torch operation. The attention head dim
(256) is larger than the 128 limit of the fused NKI attention kernels.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    AliceAI-specific.
"""

import logging

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    RecurrentLayerSpec,
    paged_slot_indices,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import (
    KDA_STATE_NAMES,
    AliceAIConfig,
    kda_state_geometry,
    rank_geometry,
)
from .factory import check_tp_size

logger = logging.getLogger(__name__)

# Chunk length of the chunked KDA prefill.
KDA_CHUNK_SIZE = 64


def attention_layer_name(layer_idx: int) -> str:
    return f"layers.{layer_idx}.self_attn"


def kda_layer_name(layer_idx: int) -> str:
    return f"layers.{layer_idx}.linear_attn"


# =============================================================================
# Section 1: Per-rank checkpoint transforms
# <-- MODEL-SPECIFIC: Each function takes the full checkpoint tensor (or a
# safetensors slice) and returns the part that one rank holds.
# =============================================================================


def shard_attn_q(s, rank: int, config: AliceAIConfig, tp_size: int) -> torch.Tensor:
    """Return the ``[query | gate]`` rows of the rank query heads.

    HF ``q_proj`` gives ``2 * head_dim`` rows for each head: the query, then
    the output gate.
    """
    g = rank_geometry(config, tp_size, rank)
    rows = 2 * config.head_dim * g.q_heads
    return s[rank * rows : (rank + 1) * rows, :]


def shard_attn_kv(s, rank: int, config: AliceAIConfig, tp_size: int) -> torch.Tensor:
    """Return the rows of the KV heads that the rank query heads use."""
    g = rank_geometry(config, tp_size, rank)
    d = config.head_dim
    return s[g.kv_head_start * d : (g.kv_head_start + g.kv_heads) * d, :]


def shard_attn_o(s, rank: int, config: AliceAIConfig, tp_size: int) -> torch.Tensor:
    """Return the ``o_proj`` input columns of the rank query heads."""
    width = rank_geometry(config, tp_size, rank).q_heads * config.head_dim
    return s[:, rank * width : (rank + 1) * width]


def shard_kda_rows(s, rank: int, rows_per_head: int, heads: int) -> torch.Tensor:
    """Return the dim-0 rows of the rank KDA heads."""
    return s[rank * heads * rows_per_head : (rank + 1) * heads * rows_per_head]


def shard_kda_qkv(
    slices, rank: int, config: AliceAIConfig, tp_size: int
) -> torch.Tensor:
    """Return the fused ``[q | k | v]`` projection rows of the rank KDA heads."""
    heads = rank_geometry(config, tp_size, rank).kda_heads
    dims = (
        config.linear_key_head_dim,
        config.linear_key_head_dim,
        config.linear_value_head_dim,
    )
    return torch.cat(
        [shard_kda_rows(s, rank, d, heads) for s, d in zip(slices, dims, strict=True)]
    )


def shard_kda_conv(
    slices, rank: int, config: AliceAIConfig, tp_size: int
) -> torch.Tensor:
    """Return the fused depthwise conv taps of the rank KDA heads as ``[C, K]``.

    HF stores each conv weight as ``[channels, 1, K]``.
    """
    heads = rank_geometry(config, tp_size, rank).kda_heads
    dims = (
        config.linear_key_head_dim,
        config.linear_key_head_dim,
        config.linear_value_head_dim,
    )
    parts = []
    for s, d in zip(slices, dims, strict=True):
        rows = shard_kda_rows(s, rank, d, heads)
        parts.append(rows.reshape(rows.shape[0], rows.shape[-1]))
    return torch.cat(parts)


def shard_kda_o(s, rank: int, config: AliceAIConfig, tp_size: int) -> torch.Tensor:
    """Return the ``o_proj`` input columns of the rank KDA heads."""
    width = rank_geometry(config, tp_size, rank).kda_heads * (
        config.linear_value_head_dim
    )
    return s[:, rank * width : (rank + 1) * width]


def shard_experts(s, rank: int, config: AliceAIConfig, tp_size: int) -> torch.Tensor:
    """Return the stacked weights of the rank local experts."""
    per_rank = config.num_experts // tp_size
    return s[rank * per_rank : (rank + 1) * per_rank]


def _loader(fn, config: AliceAIConfig, tp_size: int) -> SafetensorsWeightLoader:
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: fn(slices[0], rank, config, tp_size)
    )


def _fused_loader(fn, config: AliceAIConfig, tp_size: int) -> SafetensorsWeightLoader:
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: fn(slices, rank, config, tp_size)
    )


def _kda_rows_loader(
    config: AliceAIConfig, tp_size: int, rows_per_head: int
) -> SafetensorsWeightLoader:
    heads = config.linear_num_key_heads // tp_size
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: shard_kda_rows(
            slices[0], rank, rows_per_head, heads
        )
    )


# =============================================================================
# Section 2: Numerics shared with the HF reference
# <-- MODEL-SPECIFIC
# =============================================================================


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, zero_centered: bool
) -> torch.Tensor:
    """RMSNorm in fp32. A zero-centered norm scales by ``1 + weight``."""
    dtype = x.dtype
    xf = x.float()
    normalized = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    scale = 1.0 + weight.float() if zero_centered else weight.float()
    return (normalized * scale).to(dtype)


def depth_softmax_mix(
    sources: list[torch.Tensor],
    query_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Block attention residual: a softmax over depth of the block outputs.

    Args:
        sources: Block outputs, each ``[T, H]``.
        query_weight: ``[1, H]`` depth query.
        norm_weight: ``[H]`` key norm weight (not zero-centered).
    """
    stacked = torch.stack(sources, dim=0)
    keys = rms_norm(stacked, norm_weight, eps, zero_centered=False)
    scores = F.linear(keys.float(), query_weight.float()).squeeze(-1)
    weights = scores.softmax(dim=0).to(stacked.dtype).unsqueeze(-1)
    return (stacked * weights).sum(dim=0)


def rope_cos_sin(
    positions: torch.Tensor, rotary_dim: int, theta: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cos, sin)``, each ``[T, rotary_dim]``, for the partial RoPE."""
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=positions.device)
            / rotary_dim
        )
    )
    freqs = positions.float().unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_partial_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate the first ``rotary_dim`` dims of ``x`` (rotate_half style).

    ``cos`` and ``sin`` broadcast against ``x[..., :rotary_dim]``.
    """
    rotary_dim = cos.shape[-1]
    rot, rest = x[..., :rotary_dim], x[..., rotary_dim:]
    first, second = rot.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return torch.cat((rot * cos + rotated * sin, rest), dim=-1)


def causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Masked attention with fp32 scores and a bfloat16 value product.

    Args:
        q: ``[B, Hq, Sq, D]``. k, v: ``[B, Hq, Skv, D]``.
        mask: ``[B, 1, Sq, Skv]`` bool. True keeps the key.
    """
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    scores = scores.masked_fill(~mask, torch.finfo(torch.float32).min)
    probs = scores.softmax(dim=-1).to(q.dtype)
    return torch.matmul(probs, v)


def short_conv(
    x: torch.Tensor,
    history: torch.Tensor,
    weight: torch.Tensor,
    num_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv with a carried history, then SiLU.

    Args:
        x: ``[B, T, C]`` new inputs.
        history: ``[B, K - 1, C]`` last inputs before ``x``.
        weight: ``[C, K]`` taps. Tap ``K - 1`` multiplies the current token.
        num_valid: ``[B]`` real token count of each row.

    Returns:
        ``(output [B, T, C], new_history [B, K - 1, C])``. The new history holds
        the last ``K - 1`` inputs up to and including the last real token.
    """
    kernel = weight.shape[-1]
    seq = x.shape[1]
    xpad = torch.cat([history.to(x.dtype), x], dim=1)
    acc = xpad[:, 0:seq, :].float() * weight[:, 0].float()
    for j in range(1, kernel):
        acc = acc + xpad[:, j : j + seq, :].float() * weight[:, j].float()
    out = F.silu(acc.to(x.dtype))
    index = num_valid.to(torch.int64).view(-1, 1) + torch.arange(
        kernel - 1, device=x.device
    )
    index = index.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    new_history = torch.gather(xpad, 1, index)
    return out, new_history


def kda_gate_beta(
    alpha: torch.Tensor,
    b: torch.Tensor,
    a_log_bias: torch.Tensor,
    dt_bias: torch.Tensor,
    allow_negative_eigenvalues: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the fp32 log decay ``g`` and the write strength ``beta``.

    Args:
        alpha: ``[..., heads, K]``. b: ``[..., heads]``.
        a_log_bias: ``[heads]``. dt_bias: ``[heads, K]``.
    """
    g = -a_log_bias.float().exp().unsqueeze(-1) * F.softplus(
        alpha.float() + dt_bias.float()
    )
    beta = b.float().sigmoid()
    if allow_negative_eigenvalues:
        beta = beta * 2.0
    return g, beta


def kda_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One KDA recurrence step for each row and head.

    Args:
        q, k: ``[B, H, K]`` normalized fp32. v: ``[B, H, V]``. g: ``[B, H, K]``.
        beta: ``[B, H]``. state: ``[B, H, K, V]`` fp32.

    Returns:
        ``(output [B, H, V] fp32, new_state [B, H, K, V])``.
    """
    state = state * g.exp().unsqueeze(-1)
    pred = torch.einsum("bhk,bhkv->bhv", k, state)
    delta = (v.float() - pred) * beta.unsqueeze(-1)
    state = state + k.unsqueeze(-1) * delta.unsqueeze(-2)
    return torch.einsum("bhk,bhkv->bhv", q, state), state


def kda_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    chunk_size: int = KDA_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked KDA over one sequence for each head. The result equals the recurrence.

    In a chunk, ``G`` is the cumulative log decay from the chunk start. With the
    chunk start state ``S0``, the pre-update write of token ``t`` is
    ``u_t = beta_t (v_t - (exp(G_t) k_t)^T S0 - sum_{s<t} A_ts u_s)`` and
    ``A_ts = sum_i k_t[i] k_s[i] exp(G_t[i] - G_s[i])``. A log-depth matrix
    inverse solves this unit lower-triangular system for all chunks together.
    Only the chunk-to-chunk state update is sequential.

    Args:
        q, k: ``[N, T, K]`` normalized fp32. v: ``[N, T, V]``. g: ``[N, T, K]``
            fp32. beta: ``[N, T]`` fp32. A pad token must have ``g = 0`` and
            ``beta = 0``. ``N`` counts the heads.
        state: ``[N, K, V]`` fp32 initial state.

    Returns:
        ``(output [N, T, V] fp32, final_state [N, K, V] fp32)``.
    """
    heads, seq, kdim = q.shape
    vdim = v.shape[-1]
    num_chunks = (seq + chunk_size - 1) // chunk_size
    pad = num_chunks * chunk_size - seq
    v = v.float()
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad))
    c = chunk_size
    q = q.reshape(heads, num_chunks, c, kdim)
    k = k.reshape(heads, num_chunks, c, kdim)
    v = v.reshape(heads, num_chunks, c, vdim)
    beta = beta.reshape(heads, num_chunks, c)
    cum = torch.cumsum(g.reshape(heads, num_chunks, c, kdim), dim=2)

    idx = torch.arange(c, device=q.device)
    incl = (idx.view(c, 1) >= idx.view(1, c)).to(torch.float32)
    strict = (idx.view(c, 1) > idx.view(1, c)).to(torch.float32)
    # diff[..., t, s, i] = G_t[i] - G_s[i]. It is <= 0 for s <= t. Zero the
    # other entries before exp, so exp cannot overflow.
    diff = cum.unsqueeze(3) - cum.unsqueeze(2)
    mask = incl.view(1, 1, c, c, 1)
    decay = torch.exp(diff * mask) * mask
    a = (k.unsqueeze(3) * k.unsqueeze(2) * decay).sum(-1) * strict
    b_mat = (q.unsqueeze(3) * k.unsqueeze(2) * decay).sum(-1)
    lower = beta.unsqueeze(-1) * a

    # Invert (I + lower) with ceil(log2(c)) batched matmul pairs. ``lower`` is
    # strictly lower triangular, so N = -lower has N^c = 0, and the inverse is
    # the product of (I + N^(2^j)) for 2^j < c. A row-by-row forward
    # substitution unrolls into c - 1 small steps in the traced prefill graph,
    # and the compile time of that graph is too long.
    eye = torch.eye(c, dtype=torch.float32, device=q.device)
    power = -lower
    t_inv = eye + power
    span = 2
    while span < c:
        power = torch.matmul(power, power)
        t_inv = torch.matmul(t_inv, eye + power)
        span *= 2

    exp_cum = cum.exp()
    w_v = torch.matmul(t_inv, beta.unsqueeze(-1) * v)
    w_k = torch.matmul(t_inv, beta.unsqueeze(-1) * (exp_cum * k))
    q_decay = exp_cum * q
    k_tail = torch.exp(cum[:, :, -1:, :] - cum) * k
    chunk_decay = exp_cum[:, :, -1, :]

    outputs = []
    for n in range(num_chunks):
        u = w_v[:, n] - torch.matmul(w_k[:, n], state)
        outputs.append(
            torch.matmul(q_decay[:, n], state) + torch.matmul(b_mat[:, n], u)
        )
        state = chunk_decay[:, n].unsqueeze(-1) * state + torch.matmul(
            k_tail[:, n].transpose(-1, -2), u
        )
    out = torch.cat(outputs, dim=1)[:, :seq]
    return out, state


def moe_rank_forward(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    score_bias: torch.Tensor | None,
    top_k: int,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    local_expert_ids: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
) -> torch.Tensor:
    """Partial MoE output of one rank. The sum over all ranks is the MoE output.

    Each local expert runs on every token, and the router weight of an
    unselected expert is zero. One batched matmul covers all local experts.

    Args:
        x: ``[T, H]``.
        router_weight: ``[E, H]`` full router.
        gate_up_proj: ``[E_local, 2 * I, H]``. down_proj: ``[E_local, H, I]``.
        local_expert_ids: ``[E_local]`` global ids of the local experts.
        shared_*: the rank slice of the shared expert MLP.

    Returns:
        ``[2, T, H]`` fp32 partials. Row 0 is the routed expert sum. Row 1 is
        the shared expert MLP output before its gate. The caller sums the
        partials of all ranks in fp32. Then it gives the sum to
        ``moe_combine``.

    Example:
        >>> parts = moe_rank_forward(x, router, bias, 8, gu, d, ids, *shared)
        >>> out = moe_combine(all_reduce(parts), x, shared_expert_gate)
    """
    logits = F.linear(x.float(), router_weight.float())
    scores = logits.sigmoid()
    selection = scores if score_bias is None else scores + score_bias.float()
    indices = selection.topk(top_k, dim=-1).indices
    weights = scores.gather(-1, indices)
    weights = (weights / weights.sum(dim=-1, keepdim=True)).to(x.dtype)
    dense = torch.zeros(
        x.shape[0], router_weight.shape[0], dtype=x.dtype, device=x.device
    ).scatter(1, indices, weights)
    local_weights = torch.index_select(dense, 1, local_expert_ids)  # [T, E_local]

    # [E_local, T, 2I] -> [E_local, T, H], each expert in bfloat16 as in HF.
    gate_up = torch.matmul(x.unsqueeze(0), gate_up_proj.transpose(1, 2))
    gate, up = gate_up.chunk(2, dim=-1)
    expert_out = torch.matmul(F.silu(gate) * up, down_proj.transpose(1, 2))
    # HF rounds each weighted expert output to bfloat16. Sum them in fp32.
    weighted = expert_out * local_weights.transpose(0, 1).unsqueeze(-1)
    routed = weighted.float().sum(dim=0)

    # Keep the shared expert partial in fp32. Each rank holds a slice of the
    # intermediate dimension, so a bfloat16 partial adds one rounding per rank.
    hidden = F.silu(F.linear(x, shared_gate_weight)) * F.linear(x, shared_up_weight)
    shared = F.linear(hidden.float(), shared_down_weight.float())
    return torch.stack([routed, shared])


def moe_combine(
    reduced: torch.Tensor,
    x: torch.Tensor,
    shared_expert_gate_weight: torch.Tensor,
) -> torch.Tensor:
    """Combine the reduced MoE partials with the bf16 rounding order of HF.

    HF rounds the routed sum, the shared expert MLP output, the gated shared
    output and the final sum to bf16. One rounding in place of four changes
    the hidden state by one ulp in many elements. A later layer can then
    select a different top-k expert.

    Args:
        reduced: ``[2, T, H]`` fp32 sum over all ranks of ``moe_rank_forward``.
        x: ``[T, H]`` MoE input.
        shared_expert_gate_weight: ``[1, H]`` full shared expert gate.

    Returns:
        ``[T, H]`` MoE output in the dtype of ``x``.

    Example:
        >>> out = moe_combine(all_reduce(parts), x, shared_expert_gate_weight)
    """
    routed = reduced[0].to(x.dtype)
    shared = reduced[1].to(x.dtype)
    shared = shared * torch.sigmoid(F.linear(x, shared_expert_gate_weight))
    return routed + shared


def _rank_tensor(rank: torch.Tensor | None, fallback: int, device) -> torch.Tensor:
    if rank is None:
        return torch.tensor(fallback, dtype=torch.int64, device=device)
    return rank.reshape(()).to(torch.int64)


# =============================================================================
# Section 3: Gated full attention
# =============================================================================


class AliceAIAttention(nn.Module):
    """Gated full attention with partial RoPE and a paged KV cache.

    >>> PARALLELISM: Each rank computes its query heads against its KV heads
    and applies its ``o_proj`` columns. The caller all-reduces the partial
    outputs. <<<
    """

    def __init__(self, config: AliceAIConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_name = attention_layer_name(layer_idx)
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.eps = config.rms_norm_eps
        self.scaling = config.head_dim**-0.5

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        geometry = rank_geometry(config, self.world_size, self.tp_group.rank_in_group)
        self.num_heads = geometry.q_heads
        self.num_kv_heads = geometry.kv_heads

        h, d, dt = config.hidden_size, config.head_dim, config.torch_dtype
        self.q_weight = nn.Parameter(torch.empty(2 * d * self.num_heads, h, dtype=dt))
        self.k_weight = nn.Parameter(torch.empty(d * self.num_kv_heads, h, dtype=dt))
        self.v_weight = nn.Parameter(torch.empty(d * self.num_kv_heads, h, dtype=dt))
        self.q_norm_weight = nn.Parameter(torch.empty(d, dtype=dt))
        self.k_norm_weight = nn.Parameter(torch.empty(d, dtype=dt))
        self.o_weight = nn.Parameter(torch.empty(h, d * self.num_heads, dtype=dt))

        tp = self.world_size
        set_weight_loader(self.q_weight, _loader(shard_attn_q, config, tp))
        set_weight_loader(self.k_weight, _loader(shard_attn_kv, config, tp))
        set_weight_loader(self.v_weight, _loader(shard_attn_kv, config, tp))
        set_weight_loader(self.o_weight, _loader(shard_attn_o, config, tp))

        # KV cache [num_blocks, kv_heads, block_size, head_dim], bound by
        # bind_kv_cache.
        self.k_cache = None
        self.v_cache = None

    def layer_spec(self) -> LayerSpec:
        return LayerSpec(
            name=self.layer_name,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            dtype=self.dtype,
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_metadata: dict,
        rows: int,
    ) -> torch.Tensor:
        """Return the ``[T, H]`` fp32 partial output of this rank."""
        md = attn_metadata[self.layer_name]
        block_size = md["block_size"]
        tokens = x.shape[0]
        seq = tokens // rows
        nh, nkv, d = self.num_heads, self.num_kv_heads, self.head_dim

        qg = F.linear(x, self.q_weight).view(tokens, nh, 2 * d)
        q, gate = qg[..., :d], qg[..., d:]
        k = F.linear(x, self.k_weight).view(tokens, nkv, d)
        v = F.linear(x, self.v_weight).view(tokens, nkv, d)
        q = apply_partial_rotary(
            rms_norm(q, self.q_norm_weight, self.eps, True), cos, sin
        )
        k = apply_partial_rotary(
            rms_norm(k, self.k_norm_weight, self.eps, True), cos, sin
        )

        # >>> PARALLELISM: per-rank KV cache write. A pad slot goes to the null
        # block. <<<
        num_blocks = self.k_cache.shape[0]
        blocks, offsets = paged_slot_indices(md["slot_mapping"], block_size, num_blocks)
        blocks = blocks.to(torch.int64).view(tokens, 1).expand(tokens, nkv).reshape(-1)
        offsets = (
            offsets.to(torch.int64).view(tokens, 1).expand(tokens, nkv).reshape(-1)
        )
        heads = (
            torch.arange(nkv, dtype=torch.int64, device=x.device)
            .view(1, nkv)
            .expand(tokens, nkv)
            .reshape(-1)
        )
        self.k_cache.index_put_(
            (blocks, heads, offsets), k.reshape(-1, d).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            (blocks, heads, offsets), v.reshape(-1, d).to(self.v_cache.dtype)
        )

        # Read the full context of each request from the cache. An unused block
        # table entry reads block 0, and the causal mask hides it.
        table = md["block_table_tensor"].to(torch.int64).clamp(min=0)
        ctx = table.shape[1] * block_size
        k_ctx = self.k_cache[table].permute(0, 2, 1, 3, 4).reshape(rows, nkv, ctx, d)
        v_ctx = self.v_cache[table].permute(0, 2, 1, 3, 4).reshape(rows, nkv, ctx, d)
        if nh != nkv:
            k_ctx = k_ctx.repeat_interleave(nh // nkv, dim=1)
            v_ctx = v_ctx.repeat_interleave(nh // nkv, dim=1)

        q = q.view(rows, seq, nh, d).transpose(1, 2)
        pos = positions.view(rows, 1, seq, 1).to(torch.int64)
        key_pos = torch.arange(ctx, device=x.device).view(1, 1, 1, ctx)
        mask = key_pos <= pos
        out = causal_attention(
            q, k_ctx.to(q.dtype), v_ctx.to(q.dtype), mask, self.scaling
        )
        out = out.transpose(1, 2).reshape(tokens, nh, d)
        out = (out * torch.sigmoid(gate)).reshape(tokens, nh * d)
        # The fp32 partial. The decoder layer sums the partials in fp32.
        return F.linear(out.float(), self.o_weight.float())


# =============================================================================
# Section 4: Kimi Delta Attention (stateful linear attention)
# =============================================================================


class AliceAIKDA(nn.Module):
    """KDA mixer with a per-request conv history and recurrent state.

    >>> PARALLELISM: Each rank computes its KDA heads and applies its
    ``o_proj`` columns. The caller all-reduces the partial outputs. <<<

    The q, k and v projections and their depthwise convs are fused into one
    projection and one conv over ``3 * heads * 128`` channels. A depthwise conv
    treats each channel alone, so the fused conv equals the three HF convs.
    """

    def __init__(self, config: AliceAIConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_name = kda_layer_name(layer_idx)
        self.dtype = config.torch_dtype
        self.eps = config.rms_norm_eps
        self.kdim = config.linear_key_head_dim
        self.vdim = config.linear_value_head_dim
        self.kernel = config.linear_conv_kernel_dim
        self.negative_eigenvalues = config.kda_allow_negative_eigenvalues

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        tp = self.world_size
        self.num_heads = rank_geometry(
            config, tp, self.tp_group.rank_in_group
        ).kda_heads
        self.state_shapes, self.state_dtypes = kda_state_geometry(config, tp)

        h, dt = config.hidden_size, config.torch_dtype
        nh, kd, vd = self.num_heads, self.kdim, self.vdim
        self.channels = nh * (2 * kd + vd)
        self.qkv_weight = nn.Parameter(torch.empty(self.channels, h, dtype=dt))
        self.conv_weight = nn.Parameter(
            torch.empty(self.channels, self.kernel, dtype=dt)
        )
        self.f_a_weight = nn.Parameter(torch.empty(vd, h, dtype=dt))
        self.f_b_weight = nn.Parameter(torch.empty(nh * kd, vd, dtype=dt))
        self.g_a_weight = nn.Parameter(torch.empty(vd, h, dtype=dt))
        self.g_b_weight = nn.Parameter(torch.empty(nh * vd, vd, dtype=dt))
        self.b_weight = nn.Parameter(torch.empty(nh, h, dtype=dt))
        self.a_log_bias = nn.Parameter(torch.empty(nh, dtype=dt))
        self.dt_bias = nn.Parameter(torch.empty(nh * kd, dtype=dt))
        self.o_norm_weight = nn.Parameter(torch.empty(vd, dtype=dt))
        self.o_weight = nn.Parameter(torch.empty(h, nh * vd, dtype=dt))

        set_weight_loader(self.qkv_weight, _fused_loader(shard_kda_qkv, config, tp))
        set_weight_loader(self.conv_weight, _fused_loader(shard_kda_conv, config, tp))
        for param, rows in (
            (self.f_b_weight, kd),
            (self.g_b_weight, vd),
            (self.dt_bias, kd),
            (self.b_weight, 1),
            (self.a_log_bias, 1),
        ):
            set_weight_loader(param, _kda_rows_loader(config, tp, rows))
        set_weight_loader(self.o_weight, _loader(shard_kda_o, config, tp))

        # State cache access, bound by bind_kv_cache.
        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None

    def recurrent_layer_spec(self) -> RecurrentLayerSpec:
        return RecurrentLayerSpec(
            name=self.layer_name,
            state_shapes=self.state_shapes,
            state_dtypes=self.state_dtypes,
            state_names=KDA_STATE_NAMES,
            state_backend_type=MambaAttentionBackendEnum.GDN_ATTN,
        )

    def forward(
        self,
        x: torch.Tensor,
        valid: torch.Tensor,
        attn_metadata: dict,
        rows: int,
    ) -> torch.Tensor:
        """Return the ``[T, H]`` fp32 partial output of this rank.

        Args:
            x: ``[T, H]`` tokens of ``rows`` request rows, the same padded
                length for each row.
            valid: ``[rows, seq]`` bool mask of the real tokens. The real
                tokens of a row come first.
        """
        from vllm_neuron.functional.recurrent_state import (
            read_mamba_state_pages,
            write_mamba_state_pages,
        )

        if not self.state_cache_bases:
            raise RuntimeError(
                f"The state cache of {self.layer_name} is not bound. Call "
                "bind_kv_cache()."
            )
        meta = attn_metadata[self.layer_name]
        tokens = x.shape[0]
        seq = tokens // rows
        nh, kd, vd = self.num_heads, self.kdim, self.vdim
        if seq > 1 and rows != 1:
            raise ValueError(
                f"The prefill step has {rows} request rows. The KDA prefill "
                "runs one request in each step, as the Neuron scheduler does."
            )

        # A cold row (a new request) and an invalid page read zeros.
        conv_state, state = read_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_read_page_ids"],
            cold=meta["recurrent_state_cold"],
        )
        num_valid = valid.to(torch.int64).sum(dim=1)

        qkv = F.linear(x, self.qkv_weight).view(rows, seq, self.channels)
        qkv, new_conv = short_conv(qkv, conv_state, self.conv_weight, num_valid)
        q, k, v = torch.split(qkv, [nh * kd, nh * kd, nh * vd], dim=-1)
        q = q.reshape(rows, seq, nh, kd)
        k = k.reshape(rows, seq, nh, kd)
        v = v.reshape(rows, seq, nh, vd)
        gate = F.linear(F.linear(x, self.g_a_weight), self.g_b_weight)
        alpha = F.linear(F.linear(x, self.f_a_weight), self.f_b_weight)
        b = F.linear(x, self.b_weight)

        qf = F.normalize(q.float(), dim=-1) * kd**-0.5
        kf = F.normalize(k.float(), dim=-1)
        g, beta = kda_gate_beta(
            alpha.view(rows, seq, nh, kd),
            b.view(rows, seq, nh),
            self.a_log_bias,
            self.dt_bias.view(nh, kd),
            self.negative_eigenvalues,
        )
        # A pad token must not change the state: no decay and no write.
        g = g * valid.view(rows, seq, 1, 1).to(g.dtype)
        beta = beta * valid.view(rows, seq, 1).to(beta.dtype)

        if seq > 1:
            out, state = kda_chunked(
                qf[0].transpose(0, 1),
                kf[0].transpose(0, 1),
                v[0].transpose(0, 1),
                g[0].transpose(0, 1),
                beta[0].transpose(0, 1),
                state[0],
            )
            out = out.transpose(0, 1).unsqueeze(0)
            state = state.unsqueeze(0)
        else:
            out, state = kda_step(
                qf[:, 0], kf[:, 0], v[:, 0], g[:, 0], beta[:, 0], state
            )
            out = out.unsqueeze(1)

        write_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_write_page_ids"],
            [new_conv.to(self.state_dtypes[0]), state.to(self.state_dtypes[1])],
        )

        out = out.to(v.dtype)
        out = rms_norm(out, self.o_norm_weight, self.eps, zero_centered=False)
        out = out * torch.sigmoid(gate.view(rows, seq, nh, vd))
        # The fp32 partial. The decoder layer sums the partials in fp32.
        return F.linear(out.reshape(tokens, nh * vd).float(), self.o_weight.float())


# =============================================================================
# Section 5: MoE
# =============================================================================


class AliceAIMoE(nn.Module):
    """Sigmoid top-k MoE with a gated shared expert.

    >>> PARALLELISM: Expert parallel over the TP group. Each rank computes its
    local experts for all tokens with the router weights of those experts, and
    a slice of the shared expert. The caller all-reduces the partials and
    then calls ``combine``. <<<
    """

    def __init__(self, config: AliceAIConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        tp = self.world_size
        self.top_k = config.num_experts_per_tok
        self.num_local_experts = config.num_experts // tp
        h, i, dt = config.hidden_size, config.moe_intermediate_size, config.torch_dtype
        si = config.shared_expert_intermediate_size // tp

        self.gate_weight = nn.Parameter(torch.empty(config.num_experts, h, dtype=dt))
        self.e_score_correction_bias = (
            nn.Parameter(torch.empty(config.num_experts, dtype=dt))
            if config.router_bias_correction
            else None
        )
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_local_experts, 2 * i, h, dtype=dt)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_local_experts, h, i, dtype=dt)
        )
        self.shared_gate_weight = nn.Parameter(torch.empty(si, h, dtype=dt))
        self.shared_up_weight = nn.Parameter(torch.empty(si, h, dtype=dt))
        self.shared_down_weight = nn.Parameter(torch.empty(h, si, dtype=dt))
        self.shared_expert_gate_weight = nn.Parameter(torch.empty(1, h, dtype=dt))

        set_weight_loader(self.gate_up_proj, _loader(shard_experts, config, tp))
        set_weight_loader(self.down_proj, _loader(shard_experts, config, tp))
        row_loader = sharding_weight_loader(shard_dim=0, shard_size=si, num_shards=tp)
        set_weight_loader(self.shared_gate_weight, row_loader)
        set_weight_loader(self.shared_up_weight, row_loader)
        set_weight_loader(
            self.shared_down_weight,
            sharding_weight_loader(shard_dim=1, shard_size=si, num_shards=tp),
        )

    def forward(self, x: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
        local_ids = rank * self.num_local_experts + torch.arange(
            self.num_local_experts, device=x.device
        )
        return moe_rank_forward(
            x,
            self.gate_weight,
            self.e_score_correction_bias,
            self.top_k,
            self.gate_up_proj,
            self.down_proj,
            local_ids,
            self.shared_gate_weight,
            self.shared_up_weight,
            self.shared_down_weight,
        )

    def combine(self, reduced: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Give the MoE output from the ``[2, T, H]`` sum of all rank partials.

        Example:
            >>> out = moe.combine(all_reduce(moe(x, rank)), x)
        """
        return moe_combine(reduced, x, self.shared_expert_gate_weight)


# =============================================================================
# Section 6: Decoder layer, backbone and LM head
# =============================================================================


class AliceAIDecoderLayer(nn.Module):
    """Mixer and MoE sublayers with block attention residual inputs."""

    def __init__(self, config: AliceAIConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.eps = config.rms_norm_eps
        self.layer_type = config.layer_types[layer_idx]
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        h, dt = config.hidden_size, config.torch_dtype
        self.dtype = dt

        if self.layer_type == "linear_attention":
            self.linear_attn = AliceAIKDA(config, layer_idx)
        else:
            self.self_attn = AliceAIAttention(config, layer_idx)
        self.input_layernorm_weight = nn.Parameter(torch.empty(h, dtype=dt))
        self.post_attention_layernorm_weight = nn.Parameter(torch.empty(h, dtype=dt))
        if layer_idx != 0:
            self.attn_res_proj_weight = nn.Parameter(torch.empty(1, h, dtype=dt))
            self.attn_res_norm_weight = nn.Parameter(torch.empty(h, dtype=dt))
        self.mlp_res_proj_weight = nn.Parameter(torch.empty(1, h, dtype=dt))
        self.mlp_res_norm_weight = nn.Parameter(torch.empty(h, dtype=dt))
        self.mlp = AliceAIMoE(config)

    @property
    def mixer(self) -> nn.Module:
        if self.layer_type == "linear_attention":
            return self.linear_attn
        return self.self_attn

    def _all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        # Add the fp32 rank partials in fp32. Then cast the sum to the model
        # dtype one time, as the single matmul of the HF reference does. A
        # bfloat16 partial per rank adds a rounding error that can change the
        # top-k expert selection of a later layer.
        x = x.float()
        if self.world_size > 1:
            x = self.tp_group.all_reduce(x)
        return x.to(self.dtype)

    def forward(
        self,
        embeds: torch.Tensor,
        completed: list[torch.Tensor],
        partial: torch.Tensor | None,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid: torch.Tensor,
        attn_metadata: dict,
        rows: int,
        rank: torch.Tensor,
    ) -> torch.Tensor:
        if self.layer_idx == 0:
            mixed = embeds
        else:
            sources = completed if partial is None else [*completed, partial]
            mixed = depth_softmax_mix(
                sources, self.attn_res_proj_weight, self.attn_res_norm_weight, self.eps
            )
        mixed = rms_norm(mixed, self.input_layernorm_weight, self.eps, True)
        if self.layer_type == "linear_attention":
            out = self.linear_attn(mixed, valid, attn_metadata, rows)
        else:
            out = self.self_attn(mixed, positions, cos, sin, attn_metadata, rows)
        out = self._all_reduce(out)
        partial = out if partial is None else partial + out

        mixed = depth_softmax_mix(
            [*completed, partial],
            self.mlp_res_proj_weight,
            self.mlp_res_norm_weight,
            self.eps,
        )
        mixed = rms_norm(mixed, self.post_attention_layernorm_weight, self.eps, True)
        # Reduce the routed and the shared partials in one fp32 all-reduce.
        # Then round them to bf16 in the HF order.
        moe_parts = self.mlp(mixed, rank)
        if self.world_size > 1:
            moe_parts = self.tp_group.all_reduce(moe_parts)
        return partial + self.mlp.combine(moe_parts, mixed)


class AliceAIModel(nn.Module):
    """AliceAI backbone. There is no sequence parallelism."""

    def __init__(self, config: AliceAIConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        check_tp_size(config, self.world_size)

        h, dt = config.hidden_size, config.torch_dtype
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=h,
            dtype=dt,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [AliceAIDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.final_res_proj_weight = nn.Parameter(torch.empty(1, h, dtype=dt))
        self.final_res_norm_weight = nn.Parameter(torch.empty(h, dtype=dt))
        self.norm_weight = nn.Parameter(torch.empty(h, dtype=dt))
        attention = [
            i for i, t in enumerate(config.layer_types) if t == "full_attention"
        ]
        if not attention:
            raise ValueError(
                "The layer_types list has no full_attention layer. The model "
                "reads the token slots from a full attention layer."
            )
        self.first_attention_layer = attention_layer_name(attention[0])

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cfg = self.config
        md = attn_metadata[self.first_attention_layer]
        rows = md["block_table_tensor"].shape[0]
        tokens = input_ids.shape[0]
        if tokens % rows != 0:
            raise ValueError(
                f"The step has {tokens} tokens for {rows} request rows. Each "
                "row must have the same padded length."
            )
        # A real token has a cache slot outside the null block 0. A pad token
        # has slot 0 or -1.
        valid = (md["slot_mapping"] >= md["block_size"]).view(rows, tokens // rows)

        embeds = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        embeds = NF.merge_prompt_embeds(embeds, inputs_embeds, is_token_ids)
        cos, sin = rope_cos_sin(positions, cfg.rotary_dim, cfg.rope_theta, embeds.dtype)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

        completed = [embeds]
        partial = None
        for i, layer in enumerate(self.layers):
            if i > 0 and i % cfg.block_attn_res_block_size == 0:
                completed.append(partial)
                partial = None
            partial = layer(
                embeds,
                completed,
                partial,
                positions,
                cos,
                sin,
                valid,
                attn_metadata,
                rows,
                rank,
            )
        final_sources = completed if partial is None else [*completed, partial]
        hidden = depth_softmax_mix(
            final_sources,
            self.final_res_proj_weight,
            self.final_res_norm_weight,
            cfg.rms_norm_eps,
        )
        return rms_norm(hidden, self.norm_weight, cfg.rms_norm_eps, True)


class AliceAIForCausalLM(nn.Module):
    """AliceAI with a column-parallel LM head and optional on-device sampling."""

    def __init__(self, config: AliceAIConfig):
        super().__init__()
        self.config = config
        self.model = AliceAIModel(config)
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

        # <-- MODEL-SPECIFIC: No tied embeddings.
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
                "Speculative decoding metadata is set, but AliceAI on Neuron "
                "keeps one recurrent state per request. Remove --speculative-config."
            )
        if attn_metadata is None:
            raise ValueError(
                "AliceAI got no attn_metadata. Give the cache metadata of the "
                "runner in attn_metadata."
            )
        positions = positions.to(torch.int32)
        rank_t = _rank_tensor(rank, self.rank, input_ids.device)

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata,
            rank_t,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )
        if hidden_states.shape[0] == sampling_positions.shape[0]:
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
        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = AliceAIConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV cache and recurrent state -----------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Declare a K/V cache for each attention layer and a state for each KDA layer."""
        layers: list = []
        for layer in self.model.layers:
            if layer.layer_type == "full_attention":
                layers.append(layer.self_attn.layer_spec())
            else:
                layers.append(layer.linear_attn.recurrent_layer_spec())
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the K/V caches of the attention layers and the KDA state views."""
        from vllm_neuron.functional.recurrent_state import (
            prepare_mamba_state_cache_access,
        )

        for layer in self.model.layers:
            mixer = layer.mixer
            views = kv_caches.get(mixer.layer_name)
            if views is None:
                raise KeyError(
                    f"The cache of layer {mixer.layer_name} is not initialized. "
                    "Check that get_kv_spec declares this layer."
                )
            if layer.layer_type == "full_attention":
                if len(views) != 2:
                    raise ValueError(
                        f"Layer {mixer.layer_name} needs a K and a V cache, but got "
                        f"{len(views)} tensors."
                    )
                if views[0].dtype != mixer.dtype:
                    raise ValueError(
                        f"The KV cache of {mixer.layer_name} is {views[0].dtype}. "
                        f"AliceAI on Neuron needs {mixer.dtype}. Leave "
                        "--kv-cache-dtype unset."
                    )
                mixer.k_cache, mixer.v_cache = views[0], views[1]
                continue
            if len(views) != len(mixer.state_shapes):
                raise ValueError(
                    f"The state cache of {mixer.layer_name} has {len(views)} views. "
                    f"It needs {len(mixer.state_shapes)}."
                )
            for view, shape, dtype in zip(
                views, mixer.state_shapes, mixer.state_dtypes, strict=True
            ):
                if tuple(view.shape[1:]) != tuple(shape) or view.dtype != dtype:
                    raise ValueError(
                        f"The state view of {mixer.layer_name} has the shape "
                        f"{tuple(view.shape[1:])} and the dtype {view.dtype}. "
                        f"It needs {tuple(shape)} and {dtype}."
                    )
            bases, layout = prepare_mamba_state_cache_access(views)
            mixer.state_cache_bases = tuple(bases)
            mixer.state_cache_layout = layout

    # -- Weight loading -------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from each parameter name to its checkpoint key(s)."""
        return build_checkpoint_mappings(self.config)

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        ).state_dict
        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)


def build_checkpoint_mappings(config: AliceAIConfig) -> dict[str, str | list[str]]:
    """Map each AliceAI parameter name to its HF checkpoint key(s).

    The multi-token prediction head (``mtp.*``) is not mapped, because this
    implementation has no speculative decoding.
    """
    m: dict[str, str | list[str]] = {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        "model.final_res_proj_weight": "model.attnres_final.res_proj.weight",
        "model.final_res_norm_weight": "model.attnres_final.res_norm_weight",
        "model.norm_weight": "model.norm.weight",
        "lm_head.weight": "lm_head.weight",
    }
    for i, layer_type in enumerate(config.layer_types):
        p = f"model.layers.{i}"
        m[f"{p}.input_layernorm_weight"] = f"{p}.input_layernorm.weight"
        m[f"{p}.post_attention_layernorm_weight"] = (
            f"{p}.post_attention_layernorm.weight"
        )
        if i != 0:
            m[f"{p}.attn_res_proj_weight"] = f"{p}.attn_res_proj.weight"
            m[f"{p}.attn_res_norm_weight"] = f"{p}.attn_res_norm_weight"
        m[f"{p}.mlp_res_proj_weight"] = f"{p}.mlp_res_proj.weight"
        m[f"{p}.mlp_res_norm_weight"] = f"{p}.mlp_res_norm_weight"

        if layer_type == "full_attention":
            a = f"{p}.self_attn"
            for ours, theirs in (
                ("q_weight", "q_proj.weight"),
                ("k_weight", "k_proj.weight"),
                ("v_weight", "v_proj.weight"),
                ("o_weight", "o_proj.weight"),
                ("q_norm_weight", "q_norm.weight"),
                ("k_norm_weight", "k_norm.weight"),
            ):
                m[f"{a}.{ours}"] = f"{a}.{theirs}"
        else:
            a = f"{p}.linear_attn"
            m[f"{a}.qkv_weight"] = [
                f"{a}.q_proj.weight",
                f"{a}.k_proj.weight",
                f"{a}.v_proj.weight",
            ]
            m[f"{a}.conv_weight"] = [
                f"{a}.q_conv1d.weight",
                f"{a}.k_conv1d.weight",
                f"{a}.v_conv1d.weight",
            ]
            for ours, theirs in (
                ("f_a_weight", "f_a_proj.weight"),
                ("f_b_weight", "f_b_proj.weight"),
                ("g_a_weight", "g_a_proj.weight"),
                ("g_b_weight", "g_b_proj.weight"),
                ("b_weight", "b_proj.weight"),
                ("a_log_bias", "a_log_bias"),
                ("dt_bias", "dt_bias"),
                ("o_norm_weight", "o_norm.weight"),
                ("o_weight", "o_proj.weight"),
            ):
                m[f"{a}.{ours}"] = f"{a}.{theirs}"

        e = f"{p}.mlp"
        m[f"{e}.gate_weight"] = f"{e}.gate.weight"
        if config.router_bias_correction:
            m[f"{e}.e_score_correction_bias"] = f"{e}.gate.e_score_correction_bias"
        m[f"{e}.gate_up_proj"] = f"{e}.experts.gate_up_proj"
        m[f"{e}.down_proj"] = f"{e}.experts.down_proj"
        m[f"{e}.shared_gate_weight"] = f"{e}.shared_expert.gate_proj.weight"
        m[f"{e}.shared_up_weight"] = f"{e}.shared_expert.up_proj.weight"
        m[f"{e}.shared_down_weight"] = f"{e}.shared_expert.down_proj.weight"
        m[f"{e}.shared_expert_gate_weight"] = f"{e}.shared_expert_gate.weight"
    return m
