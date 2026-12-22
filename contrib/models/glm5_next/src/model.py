# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GLM-5.3-Flash (Glm5Next) text model (BF16)
==========================================

Neuron implementation of the text model of zai-org/GLM-5.3-Flash
(``Glm5NextForConditionalGeneration``, text config ``glm5_next_text``).

Architecture:
  - Kimi delta attention (KDA) in three of four layers. KDA keeps a short
    convolution state and a recurrent state for each request.
  - Multi-head latent attention (MLA) in each fourth layer, with no positional
    encoding. The paged cache keeps the normalized 512-wide latent, one
    vector for each token.
  - A dense MLP in the first three layers and a MoE (288 routed experts,
    top-8 sigmoid routing, one shared expert) in the other layers.
  - Manifold-constrained hyper-connections (mHC) with 4 residual streams.

Cache layout (vLLM Neuron Model Runner V2):
  - Each KDA layer declares a ``RecurrentLayerSpec`` with a conv state and an
    FP32 recurrent state, and reads and writes one state page for each
    request with ``read_mamba_state_pages`` and ``write_mamba_state_pages``.
  - Each MLA layer declares a key-only ``LayerSpec`` for the latent cache.

Sparse attention indexer: the indexer selects ``index_topk`` (2048) keys for
each query. When the context is at most ``index_topk`` tokens, the indexer
selects each causal key, and MLA is equal to dense causal attention. This
implementation therefore does not load the indexer weights, and the factory
refuses a ``max_model_len`` larger than ``index_topk``.

Supported parallelism: TP. Each rank keeps whole KDA and MLA heads. The
routed experts use ``gcd(tp, num_experts)`` expert groups. Each rank keeps
the experts of its group and a slice of the expert intermediate width. Each
token mixer and each MLP block ends with one FP32 all-reduce.

Quantization: the checkpoint keeps the MLA projections (except
``kv_b_proj``) and the MLP and expert projections in FP8 (E4M3) with one FP32
inverse scale for each 128 x 128 block. The loader dequantizes each block
once, at load time, to the BF16 parameter dtype.

Numerics follow the HF reference in BF16: the residual streams, the
projections and the block outputs are BF16; the norms, the mHC weights, the
router, the KDA recurrence and the attention softmax compute in FP32, as the
HF code does. A TP partial sum adds in FP32 and rounds to BF16 once.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    GLM-5.3-Flash specific code.
"""

import logging
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.recurrent_state import (
    prepare_mamba_state_cache_access,
    read_mamba_state_pages,
    write_mamba_state_pages,
)
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import Glm5NextConfig, kda_recurrent_layer_spec, kda_state_layout
from .factory import validate_tp_size

logger = logging.getLogger(__name__)

# Prefix of the text model in the checkpoint.
CKPT_PREFIX = "model.language_model."
FP8_BLOCK = 128
SCALE_SUFFIX = "_scale_inv"
KDA_CHUNK_SIZE = 64


# =============================================================================
# Section 1: Parallel layout
# >>> PARALLELISM: head ranges and expert groups for TP <<<
# =============================================================================


class HeadLayout:
    """Map a TP rank to its whole attention heads.

    Example:
        >>> HeadLayout(64, 64).full_range(3, 128)
        (384, 128)
    """

    def __init__(self, num_heads: int, tp: int):
        if num_heads % tp != 0:
            raise ValueError(
                f"The head count {num_heads} is not divisible by the TP size {tp}. "
                "Use a TP size that divides the head count."
            )
        self.num_heads = num_heads
        self.tp = tp
        self.heads_per_rank = num_heads // tp

    def first_head(self, rank: int) -> int:
        return rank * self.heads_per_rank

    def full_range(self, rank: int, head_dim: int) -> tuple[int, int]:
        """Get the contiguous ``(start, size)`` rows of the heads of a rank."""
        return self.first_head(rank) * head_dim, self.heads_per_rank * head_dim


class ExpertLayout:
    """Map a TP rank to its routed experts and its intermediate slice.

    Example:
        >>> layout = ExpertLayout(288, 2048, 64)
        >>> layout.experts_per_rank, layout.intermediate_per_rank
        (9, 1024)
    """

    def __init__(self, num_experts: int, intermediate: int, tp: int):
        self.num_groups = math.gcd(tp, num_experts)
        self.experts_per_rank = num_experts // self.num_groups
        self.intermediate_split = tp // self.num_groups
        if intermediate % self.intermediate_split != 0:
            raise ValueError(
                f"Expert intermediate size {intermediate} does not divide by "
                f"{self.intermediate_split} ranks for TP {tp}. Use a different "
                "TP degree."
            )
        self.intermediate_per_rank = intermediate // self.intermediate_split

    def first_expert(self, rank: int) -> int:
        return (rank // self.intermediate_split) * self.experts_per_rank

    def intermediate_start(self, rank: int) -> int:
        return (rank % self.intermediate_split) * self.intermediate_per_rank


# =============================================================================
# Section 2: Weight loading helpers
# <-- MODEL-SPECIFIC: block FP8 dequantization at load time
# =============================================================================


def _is_fp8(tensor_slice) -> bool:
    return tensor_slice.get_dtype().startswith("F8")


def _pairs(slices) -> list[tuple]:
    """Group checkpoint slices as ``(weight, scale or None)`` pairs.

    An FP8 weight is followed by its block scale. Other weights have no scale.
    """
    pairs, i = [], 0
    while i < len(slices):
        if _is_fp8(slices[i]):
            if i + 1 >= len(slices):
                raise ValueError("An FP8 checkpoint weight has no block scale.")
            pairs.append((slices[i], slices[i + 1]))
            i += 2
        else:
            pairs.append((slices[i], None))
            i += 1
    return pairs


def _read_block(
    weight, scale, rows: tuple[int, int], cols: tuple[int, int] | None
) -> torch.Tensor:
    """Read a 2D block of a checkpoint weight in FP32. Dequantize it if it has a scale."""
    r0, nr = rows
    if cols is None:
        c0, nc = 0, weight.get_shape()[1]
    else:
        c0, nc = cols
    block = weight[r0 : r0 + nr, c0 : c0 + nc].float()
    if scale is None:
        return block
    s = scale[:, :].float()
    row_idx = torch.div(torch.arange(r0, r0 + nr), FP8_BLOCK, rounding_mode="floor")
    col_idx = torch.div(torch.arange(c0, c0 + nc), FP8_BLOCK, rounding_mode="floor")
    return block * s[row_idx][:, col_idx]


def _read_weight(weight, scale, rows_fn, cols_fn, rank: int) -> torch.Tensor:
    """Read the ``rows_fn(rank)`` x ``cols_fn(rank)`` ranges of one weight in FP32."""
    shape = weight.get_shape()
    row_ranges = rows_fn(rank) if rows_fn else [(0, shape[0])]
    col_ranges = cols_fn(rank) if cols_fn else [None]
    return torch.cat(
        [
            torch.cat([_read_block(weight, scale, rr, cr) for cr in col_ranges], 1)
            for rr in row_ranges
        ],
        0,
    )


def dequant_loader(
    rows_fns=None, cols_fn=None, dtype: torch.dtype = torch.bfloat16
) -> SafetensorsWeightLoader:
    """Create a loader that slices, dequantizes and concatenates checkpoint weights.

    ``rows_fns`` gives one ``rows_fn(rank) -> [(start, size), ...]`` for each
    checkpoint weight (or None for all rows). The loader stacks the row
    ranges of the weights along dimension 0.

    Example:
        >>> loader = dequant_loader([lambda r: [(r * 16, 16)]])
    """

    def transform(slices, rank):
        pairs = _pairs(slices)
        fns = rows_fns if rows_fns is not None else [None] * len(pairs)
        if len(fns) != len(pairs):
            raise ValueError(
                f"The loader got {len(pairs)} checkpoint weights for {len(fns)} "
                "row selections."
            )
        parts = [
            _read_weight(w, s, fn, cols_fn, rank)
            for (w, s), fn in zip(pairs, fns, strict=True)
        ]
        return torch.cat(parts, 0).to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def stacked_expert_loader(
    num_experts: int,
    weights_per_expert: int,
    rows_fn,
    cols_fn,
    dtype: torch.dtype = torch.bfloat16,
) -> SafetensorsWeightLoader:
    """Create a loader that stacks the weights of the local experts.

    The slices hold ``weights_per_expert`` weights for each expert, in expert
    order, each followed by its scale if it is FP8. The weights of one expert
    stack along dimension 0.

    Example:
        >>> loader = stacked_expert_loader(9, 2, lambda r: [(0, 512)], None)
    """

    def transform(slices, rank):
        pairs = _pairs(slices)
        if len(pairs) != num_experts * weights_per_expert:
            raise ValueError(
                f"The expert loader got {len(pairs)} weights. It needs "
                f"{weights_per_expert} for each of {num_experts} experts."
            )
        experts = []
        for e in range(num_experts):
            chunk = pairs[e * weights_per_expert : (e + 1) * weights_per_expert]
            experts.append(
                torch.cat(
                    [_read_weight(w, s, rows_fn, cols_fn, rank) for w, s in chunk], 0
                )
            )
        return torch.stack(experts, 0).to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def _cast_loader(dtype: torch.dtype, rows_fn=None) -> SafetensorsWeightLoader:
    """Create a loader that slices dimension 0 of a tensor and casts it."""

    def transform(slices, rank):
        t = slices[0]
        if rows_fn is None:
            out = t[:]
        else:
            out = torch.cat([t[s : s + n] for s, n in rows_fn(rank)], 0)
        return out.to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def _conv_loader(rows_fn, dtype: torch.dtype) -> SafetensorsWeightLoader:
    """Create a loader that fuses the q, k and v short convolution weights.

    Each checkpoint weight has the shape ``[channels, 1, kernel]``. The result
    has the shape ``[3 * local_channels, kernel]``.
    """

    def transform(slices, rank):
        parts = []
        for sl in slices:
            for s, n in rows_fn(rank):
                parts.append(sl[s : s + n][:, 0, :])
        return torch.cat(parts, 0).to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def _new_param(shape, dtype) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)


# =============================================================================
# Section 3: Numerical building blocks
# <-- MODEL-SPECIFIC: these functions follow the HF reference numerics
# =============================================================================


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply RMSNorm in FP32 and multiply the result by the weight.

    Example:
        >>> y = rms_norm(torch.ones(2, 4), torch.ones(4), 1e-5)
    """
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(dtype)


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Divide by ``sqrt(sum(x^2) + eps)`` along the last dimension.

    Example:
        >>> y = l2norm(torch.ones(2, 4))
    """
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + eps)


def hyper_connection(
    streams: torch.Tensor,
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    hc: int,
    sinkhorn_iters: int,
    hc_eps: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the mHC ``post`` and ``comb`` weights and the collapsed input.

    Args:
        streams: ``[T, hc, D]`` residual streams.

    Returns:
        ``post [T, hc]`` and ``comb [T, hc, hc]`` in FP32, and the collapsed
        input ``[T, D]`` in the dtype of ``streams``.

    Example:
        >>> s = torch.randn(3, 4, 8)
        >>> post, comb, x = hyper_connection(
        ...     s, torch.randn(24, 32), torch.zeros(24), torch.ones(3), 4, 20, 1e-6, 1e-5)
    """
    flat = streams.flatten(1).float()
    flat = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    mix = F.linear(flat, fn.float())
    pre_w, post_w, comb_w = mix.split([hc, hc, hc * hc], dim=-1)
    base = base.float()
    scale = scale.float()
    pre = torch.sigmoid(pre_w * scale[0] + base[:hc]) + hc_eps
    post = 2 * torch.sigmoid(post_w * scale[1] + base[hc : 2 * hc])
    comb_logits = comb_w.view(-1, hc, hc) * scale[2] + base[2 * hc :].view(hc, hc)
    comb = torch.softmax(comb_logits, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    collapsed = (pre.unsqueeze(-1) * streams).sum(dim=1)
    return post, comb, collapsed.to(streams.dtype)


def hyper_connection_expand(
    post: torch.Tensor,
    comb: torch.Tensor,
    block_out: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    """Place the block output into the streams and mix the residual streams.

    Example:
        >>> out = hyper_connection_expand(
        ...     torch.ones(3, 4), torch.eye(4).expand(3, 4, 4),
        ...     torch.ones(3, 8), torch.ones(3, 4, 8))
    """
    dtype = residual.dtype
    return post.to(dtype).unsqueeze(-1) * block_out.unsqueeze(-2) + torch.matmul(
        comb.to(dtype).transpose(-1, -2), residual
    )


def gated_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Apply the sigmoid-gated RMSNorm over the last dimension in FP32.

    The result has the dtype of ``x``.

    Example:
        >>> y = gated_rms_norm(torch.ones(2, 4), torch.zeros(2, 4), torch.ones(4), 1e-5)
    """
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    xf = weight.float() * xf * torch.sigmoid(gate.float())
    return xf.to(x.dtype)


def short_conv(
    x: torch.Tensor,
    state: torch.Tensor,
    weight: torch.Tensor,
    num_real: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the causal depthwise convolution with SiLU on a rectangular batch.

    Args:
        x: ``[R, L, C]`` inputs. The real tokens of a row come first.
        state: ``[R, C, K - 1]`` previous inputs of each row.
        weight: ``[C, K]`` FP32 convolution weight.
        num_real: ``[R]`` count of real tokens in each row.

    Returns:
        The ``[R, L, C]`` output in the dtype of ``x`` and the new
        ``[R, C, K - 1]`` state. The new state holds the last ``K - 1`` inputs
        before the first padding token.

    Example:
        >>> y, s = short_conv(torch.randn(1, 5, 8), torch.zeros(1, 8, 3),
        ...                   torch.randn(8, 4), torch.tensor([5]))
    """
    R, L, C = x.shape
    K = weight.shape[1]
    xx = torch.cat([state.transpose(1, 2).to(x.dtype), x], dim=1)
    xf = xx.to(weight.dtype)
    out = xf[:, 0:L] * weight[:, 0]
    for k in range(1, K):
        out = out + xf[:, k : k + L] * weight[:, k]
    out = F.silu(out).to(x.dtype)
    idx = num_real.to(torch.int64).view(R, 1) + torch.arange(
        K - 1, device=x.device, dtype=torch.int64
    ).view(1, K - 1)
    new_state = torch.gather(xx, 1, idx.unsqueeze(-1).expand(R, K - 1, C))
    return out, new_state.transpose(1, 2)


def kda_recurrent_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one KDA recurrence step in FP32.

    Args:
        q, k: ``[R, H, Dk]`` (normalized, and ``q`` scaled), v: ``[R, H, Dv]``.
        g: ``[R, H, Dk]`` log decay, beta: ``[R, H]``.
        state: ``[R, H, Dk, Dv]``.

    Example:
        >>> o, s = kda_recurrent_step(*(torch.randn(1, 2, 4),) * 3,
        ...                           -torch.rand(1, 2, 4), torch.rand(1, 2),
        ...                           torch.zeros(1, 2, 4, 4))
    """
    state = state * g.exp().unsqueeze(-1)
    kv_mem = (state * k.unsqueeze(-1)).sum(dim=-2)
    delta = (v - kv_mem) * beta.unsqueeze(-1)
    state = state + k.unsqueeze(-1) * delta.unsqueeze(-2)
    out = (state * q.unsqueeze(-1)).sum(dim=-2)
    return out, state


def _unit_lower_inverse(m: torch.Tensor) -> torch.Tensor:
    """Compute ``(I - M)^-1`` for a strictly lower triangular ``M``.

    The function inverts the diagonal blocks and doubles the block size at
    each step. For ``A = [[P, 0], [Q, S]]``, the inverse is
    ``[[P^-1, 0], [-S^-1 Q P^-1, S^-1]]``. Each product uses only true inverses
    of sub-blocks, so the values stay bounded. A power series
    ``prod_k (I + M^(2^k))`` is not used: its terms grow to about 1e17 for
    correlated keys in a 64-token chunk, and the cancellation then gives inf
    and NaN.

    Example:
        >>> m = torch.tril(-torch.ones(4, 4), -1)
        >>> inv = _unit_lower_inverse(m)
    """
    n = m.shape[-1]
    size = 1 << max(0, math.ceil(math.log2(n)))
    if size != n:
        # Add identity rows and columns. The top-left n x n block of the
        # inverse is then the inverse of the original matrix.
        m = F.pad(m, (0, size - n, 0, size - n))
    batch = m.shape[:-2]
    a = torch.eye(size, dtype=m.dtype, device=m.device) - m
    inv = torch.ones(*batch, size, 1, 1, dtype=m.dtype, device=m.device)
    b = 1
    while b < size:
        nb = size // (2 * b)
        diag = torch.diagonal(a.reshape(*batch, nb, 2 * b, nb, 2 * b), dim1=-4, dim2=-2)
        lower = diag.movedim(-1, -3)[..., b:, :b]  # [..., nb, b, b]
        pairs = inv.reshape(*batch, nb, 2, b, b)
        p_inv, s_inv = pairs[..., 0, :, :], pairs[..., 1, :, :]
        off = -(s_inv @ lower @ p_inv)
        top = torch.cat([p_inv, torch.zeros_like(p_inv)], dim=-1)
        bottom = torch.cat([off, s_inv], dim=-1)
        inv = torch.cat([top, bottom], dim=-2)
        b *= 2
    return inv.reshape(*batch, size, size)[..., :n, :n]


def kda_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    chunk_size: int = KDA_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the chunked KDA recurrence in FP32.

    Args:
        q, k: ``[R, L, H, Dk]`` (normalized, and ``q`` scaled), v: ``[R, L, H, Dv]``.
        g: ``[R, L, H, Dk]`` log decay, beta: ``[R, L, H]``.
        state: ``[R, H, Dk, Dv]`` initial state.

    Returns:
        The ``[R, L, H, Dv]`` output and the final state.

    Example:
        >>> o, s = kda_chunked(*(torch.randn(1, 8, 2, 4),) * 3,
        ...                    -torch.rand(1, 8, 2, 4), torch.rand(1, 8, 2),
        ...                    torch.zeros(1, 2, 4, 4))
    """
    R, L, H, Dk = k.shape
    C = min(chunk_size, L)
    pad = (C - L % C) % C
    q, k, v, g = [x.transpose(1, 2) for x in (q, k, v, g)]
    beta = beta.transpose(1, 2)
    if pad:
        q, k, v, g = [F.pad(x, (0, 0, 0, pad)) for x in (q, k, v, g)]
        beta = F.pad(beta, (0, pad))
    n = (L + pad) // C
    q, k, v, g = [x.reshape(R, H, n, C, x.shape[-1]) for x in (q, k, v, g)]
    beta = beta.reshape(R, H, n, C)
    k_beta = k * beta.unsqueeze(-1)
    v_beta = v * beta.unsqueeze(-1)

    g = g.cumsum(dim=-2)
    upper = torch.triu(torch.ones(C, C, dtype=torch.bool, device=q.device), 1)
    incl_upper = torch.triu(torch.ones(C, C, dtype=torch.bool, device=q.device), 0)
    # decay[i, j, d] = exp(g_i - g_j) for j <= i, else 0. The log decay g is
    # not positive, so g_i - g_j <= 0 for j <= i, and the clamp is exact there.
    # The clamp also keeps exp finite for j > i, before the mask sets 0.
    diff = (g.unsqueeze(-2) - g.unsqueeze(-3)).clamp(max=0.0)
    decay = torch.where(upper[..., None], torch.zeros_like(diff), diff.exp())
    m = -(k_beta.unsqueeze(-2) * k.unsqueeze(-3) * decay).sum(-1)
    m = m.masked_fill(incl_upper, 0.0)
    attn = _unit_lower_inverse(m)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp())

    outs = []
    for i in range(n):
        q_i, k_i, g_i = q[:, :, i], k[:, :, i], g[:, :, i]
        inter = (q_i * g_i.exp()) @ state
        intra = (q_i.unsqueeze(-2) * k_i.unsqueeze(-3) * decay[:, :, i]).sum(-1)
        intra = intra.masked_fill(upper, 0.0)
        v_new = value[:, :, i] - k_cumdecay[:, :, i] @ state
        outs.append(inter + intra @ v_new)
        g_last = g_i[:, :, -1:]
        state = (
            state * g_last.transpose(-1, -2).exp()
            + (k_i * (g_last - g_i).exp()).transpose(-1, -2) @ v_new
        )
    out = torch.stack(outs, 2).reshape(R, H, n * C, -1)[:, :, :L]
    return out.transpose(1, 2), state


def route_tokens(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    norm_topk_prob: bool,
    scaling: float,
) -> torch.Tensor:
    """Compute the dense ``[T, E]`` routing weights of the sigmoid router.

    Example:
        >>> w = route_tokens(torch.randn(3, 8), torch.randn(16, 8),
        ...                  torch.zeros(16), 2, 1, 1, True, 2.5)
    """
    logits = F.linear(x.float(), weight.float())
    scores = logits.sigmoid()
    choice = scores + bias.float()
    E = choice.shape[-1]
    if n_group > 1:
        grouped = choice.view(-1, n_group, E // n_group)
        group_scores = grouped.topk(2, dim=-1)[0].sum(-1)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1)[1]
        group_mask = torch.zeros_like(group_scores).scatter(1, group_idx, 1.0)
        score_mask = group_mask.unsqueeze(-1).expand(-1, n_group, E // n_group)
        choice = choice.masked_fill(score_mask.reshape(-1, E) == 0, float("-inf"))
    idx = torch.topk(choice, k=top_k, dim=-1)[1]
    w = scores.gather(1, idx)
    if norm_topk_prob:
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
    w = w * scaling
    return torch.zeros_like(scores).scatter(1, idx, w)


def swiglu_clamped(gate: torch.Tensor, up: torch.Tensor, limit) -> torch.Tensor:
    """Apply ``silu(min(gate, limit)) * clamp(up, -limit, limit)``.

    Example:
        >>> y = swiglu_clamped(torch.randn(2, 4), torch.randn(2, 4), 10.0)
    """
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


def _rank_tensor(rank: torch.Tensor | None, tp_group) -> torch.Tensor:
    """Return the TP rank as an int64 ``[1]`` tensor.

    The compiled graph is the same on each rank, so the rank-dependent
    selections use the rank tensor of the runner, not a Python integer.
    """
    if rank is None:
        rank = getattr(tp_group, "rank_in_group_tensor", None)
    if rank is None:
        rank = torch.tensor([tp_group.rank_in_group])
    return rank.to(torch.int64).reshape(1)


def _all_reduce_fp32(tp_group, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Sum the FP32 TP partials and round to ``dtype`` once."""
    out = x.float()
    if tp_group.world_size > 1:
        out = tp_group.all_reduce(out)
    return out.to(dtype)


# =============================================================================
# Section 4: Modules
# =============================================================================


class Glm5NextRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = _new_param((hidden_size,), dtype)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


class Glm5NextHyperConnection(nn.Module):
    """The learned mHC parameters of one site (attention or MLP) of a layer."""

    def __init__(self, config: Glm5NextConfig):
        super().__init__()
        hc = config.hc_mult
        mix = (2 + hc) * hc
        self.hc = hc
        self.iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.norm_eps = config.rms_norm_eps
        # <-- MODEL-SPECIFIC: the HF model keeps these in the model dtype and
        # computes with them in FP32.
        dt = config.torch_dtype
        self.fn = _new_param((mix, hc * config.hidden_size), dt)
        self.base = _new_param((mix,), dt)
        self.scale = _new_param((3,), dt)
        for p in (self.fn, self.base, self.scale):
            set_weight_loader(p, _cast_loader(dt))

    def forward(self, streams: torch.Tensor):
        return hyper_connection(
            streams,
            self.fn,
            self.base,
            self.scale,
            self.hc,
            self.iters,
            self.hc_eps,
            self.norm_eps,
        )


class Glm5NextLinearAttention(nn.Module):
    """KDA mixer with a per-request recurrent state.

    >>> PARALLELISM: TP <<<
    - Rank r owns the heads ``[r * hpr, (r + 1) * hpr)``. The q, k, v, gate
      and output projections, the convolution and the per-head parameters
      are sharded by head. ``f_a_proj`` and ``g_a_proj`` (to one head width)
      are replicated. ``o_proj`` is row-parallel and ends with an all-reduce.

    State (``kda_state_layout``, one page for each request, bound by
    ``bind_kv_cache``):
    - conv: ``[3 * hpr * head_dim, K - 1]`` in the model dtype.
    - recurrent: ``[hpr, head_dim, head_dim]`` in FP32.
    The step reads the page in ``recurrent_state_read_page_ids`` (zeros for a
    cold request) and writes the page in ``recurrent_state_write_page_ids``.
    Page 0 is the null page: a pad row reads zeros and writes nothing.
    """

    def __init__(self, config: Glm5NextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.tp_group = get_tp_group()
        tp = self.tp_group.world_size
        H = config.hidden_size
        self.head_dim = config.linear_head_dim
        self.layout = HeadLayout(config.linear_num_heads, tp)
        self.hpr = self.layout.heads_per_rank
        self.width = self.hpr * self.head_dim
        self.kernel = config.linear_conv_kernel_dim
        self.lower_bound = config.linear_lower_bound
        self.eps = config.rms_norm_eps
        self.dtype = config.torch_dtype
        self.state_shapes, self.state_dtypes = kda_state_layout(config, tp)
        dt = self.dtype

        self.qkv_weight = _new_param((3 * self.width, H), dt)
        self.conv_weight = _new_param((3 * self.width, self.kernel), torch.float32)
        self.f_a_weight = _new_param((self.head_dim, H), dt)
        self.f_b_weight = _new_param((self.width, self.head_dim), dt)
        self.dt_bias = _new_param((self.width,), torch.float32)
        self.A_log = _new_param((self.hpr,), torch.float32)
        self.b_weight = _new_param((self.hpr, H), dt)
        self.g_a_weight = _new_param((self.head_dim, H), dt)
        self.g_b_weight = _new_param((self.width, self.head_dim), dt)
        self.o_norm_weight = _new_param((self.head_dim,), dt)
        self.o_weight = _new_param((H, self.width), dt)

        # Bound by bind_kv_cache. The Model Runner V2 forward adapter finds the
        # recurrent cache owners by ``state_cache_bases``.
        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        dt = self.dtype
        lay = self.layout

        def head_rows(rank):
            return [lay.full_range(rank, self.head_dim)]

        def heads(rank):
            return [(lay.first_head(rank), self.hpr)]

        set_weight_loader(
            self.qkv_weight, dequant_loader([head_rows, head_rows, head_rows], None, dt)
        )
        set_weight_loader(self.conv_weight, _conv_loader(head_rows, torch.float32))
        set_weight_loader(self.f_b_weight, _cast_loader(dt, head_rows))
        set_weight_loader(self.dt_bias, _cast_loader(torch.float32, head_rows))
        set_weight_loader(self.A_log, _cast_loader(torch.float32, heads))
        set_weight_loader(self.b_weight, _cast_loader(dt, heads))
        set_weight_loader(self.g_b_weight, _cast_loader(dt, head_rows))
        set_weight_loader(self.o_weight, dequant_loader(None, head_rows, dt))
        for p in (self.f_a_weight, self.g_a_weight, self.o_norm_weight):
            set_weight_loader(p, _cast_loader(dt))

    def checkpoint_keys(self, prefix: str) -> dict[str, list[str]]:
        a = f"{prefix}.self_attn"
        return {
            "qkv_weight": [
                f"{a}.q_proj.weight",
                f"{a}.k_proj.weight",
                f"{a}.v_proj.weight",
            ],
            "conv_weight": [
                f"{a}.q_conv1d.weight",
                f"{a}.k_conv1d.weight",
                f"{a}.v_conv1d.weight",
            ],
            "f_a_weight": [f"{a}.f_a_proj.weight"],
            "f_b_weight": [f"{a}.f_b_proj.weight"],
            "dt_bias": [f"{a}.dt_bias"],
            "A_log": [f"{a}.A_log"],
            "b_weight": [f"{a}.b_proj.weight"],
            "g_a_weight": [f"{a}.g_a_proj.weight"],
            "g_b_weight": [f"{a}.g_b_proj.weight"],
            "o_norm_weight": [f"{a}.o_norm.weight"],
            "o_weight": [f"{a}.o_proj.weight"],
        }

    def recurrent_layer_spec(self, config: Glm5NextConfig):
        return kda_recurrent_layer_spec(
            self.layer_name, config, self.tp_group.world_size
        )

    def forward(
        self, x: torch.Tensor, attn_metadata: dict, valid: torch.Tensor
    ) -> torch.Tensor:
        """Mix the tokens of each request with the KDA recurrence.

        Args:
            x: ``[T, H]`` normalized hidden states. The runner gives ``R``
                request rows of ``T // R`` tokens each, with the real tokens
                of a row first.
            attn_metadata: Per-layer step metadata of the runner.
            valid: ``[T]`` bool, True for a real token.
        """
        if not self.state_cache_bases:
            raise RuntimeError(
                f"The recurrent state of {self.layer_name} is not bound. Call "
                "bind_kv_cache() before the forward."
            )
        meta = attn_metadata[self.layer_name]
        read_pages = meta["recurrent_state_read_page_ids"]
        write_pages = meta["recurrent_state_write_page_ids"]
        T = x.shape[0]
        R = read_pages.shape[0]
        if T % R != 0:
            raise ValueError(
                f"The step has {T} tokens for {R} requests. KDA needs the same "
                "padded length for each request."
            )
        if write_pages.shape[1] != 1:
            raise ValueError(
                f"The step has {write_pages.shape[1]} recurrent write columns. "
                "GLM-5.3-Flash writes one final state for each request; prefix "
                "caching and speculative decoding are not supported."
            )
        L = T // R
        hpr, Dk = self.hpr, self.head_dim
        conv_prev, state = read_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            read_pages.to(torch.int32),
            cold=meta["recurrent_state_cold"],
        )

        valid_rows = valid.view(R, L)
        mixed = F.linear(x, self.qkv_weight)
        # Zero the pad tokens before the convolution.
        mixed = torch.where(valid.view(T, 1), mixed, torch.zeros_like(mixed))
        num_real = valid_rows.to(torch.int64).sum(-1)
        mixed, conv_new = short_conv(
            mixed.view(R, L, 3 * self.width), conv_prev, self.conv_weight, num_real
        )

        q, k, v = mixed.split([self.width, self.width, self.width], dim=-1)
        q = l2norm(q.float().view(R, L, hpr, Dk)) * (Dk**-0.5)
        k = l2norm(k.float().view(R, L, hpr, Dk))
        v = v.float().view(R, L, hpr, Dk)

        f = F.linear(F.linear(x, self.f_a_weight), self.f_b_weight)
        g = (f.float() + self.dt_bias.float()).view(R, L, hpr, Dk)
        decay_rate = self.A_log.float().exp().view(1, 1, hpr, 1)
        if self.lower_bound is not None:
            g = self.lower_bound * torch.sigmoid(decay_rate * g)
        else:
            g = -decay_rate * F.softplus(g, threshold=20.0)
        beta = torch.sigmoid(F.linear(x, self.b_weight)).float().view(R, L, hpr)

        # A pad token does not change the state.
        m = valid_rows.view(R, L, 1, 1)
        g = torch.where(m, g, torch.zeros_like(g))
        k = torch.where(m, k, torch.zeros_like(k))
        v = torch.where(m, v, torch.zeros_like(v))
        beta = torch.where(m[..., 0], beta, torch.zeros_like(beta))

        if L == 1:
            o, new_state = kda_recurrent_step(
                q[:, 0], k[:, 0], v[:, 0], g[:, 0], beta[:, 0], state
            )
            o = o.unsqueeze(1)
        else:
            o, new_state = kda_chunked(q, k, v, g, beta, state)
        write_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            write_pages.to(torch.int32),
            (conv_new.to(self.state_dtypes[0]), new_state.to(self.state_dtypes[1])),
        )

        o = o.to(x.dtype).reshape(T, hpr, Dk)
        gate = F.linear(F.linear(x, self.g_a_weight), self.g_b_weight).view(T, hpr, Dk)
        o = gated_rms_norm(o, gate, self.o_norm_weight, self.eps).reshape(T, self.width)
        # >>> PARALLELISM: row-parallel o_proj, FP32 all-reduce <<<
        return _all_reduce_fp32(self.tp_group, F.linear(o, self.o_weight), x.dtype)


class Glm5NextLatentAttention(nn.Module):
    """MLA with a NoPE latent cache, equal to the sparse reference up to index_topk tokens.

    >>> PARALLELISM: TP <<<
    - Each rank keeps the whole latent (``kv_a_proj``, replicated) and
      ``hpr`` query heads (``q_b_proj``, the key and value rows of
      ``kv_b_proj``, the columns of ``o_proj``).
    - Each rank writes the same latent to its own key-only cache.
    """

    def __init__(self, config: Glm5NextConfig, layer_idx: int):
        super().__init__()
        if config.qk_rope_head_dim != 0:
            raise ValueError(
                f"qk_rope_head_dim is {config.qk_rope_head_dim}. This "
                "implementation supports NoPE MLA only. Set qk_rope_head_dim to 0."
            )
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.tp_group = get_tp_group()
        tp = self.tp_group.world_size
        H = config.hidden_size
        dt = config.torch_dtype
        self.dtype = dt
        self.eps = config.rms_norm_eps
        self.layout = HeadLayout(config.num_attention_heads, tp)
        self.hpr = self.layout.heads_per_rank
        self.nope = config.qk_nope_head_dim
        self.v_dim = config.v_head_dim
        self.kv_lora = config.kv_lora_rank
        self.q_lora = config.q_lora_rank
        self.scaling = (config.qk_nope_head_dim + config.qk_rope_head_dim) ** -0.5

        self.q_a_weight = _new_param((self.q_lora, H), dt)
        self.q_a_norm = _new_param((self.q_lora,), dt)
        self.q_b_weight = _new_param((self.hpr * self.nope, self.q_lora), dt)
        self.kv_a_weight = _new_param((self.kv_lora, H), dt)
        self.kv_a_norm = _new_param((self.kv_lora,), dt)
        self.kv_b_k_weight = _new_param((self.hpr * self.nope, self.kv_lora), dt)
        self.kv_b_v_weight = _new_param((self.hpr * self.v_dim, self.kv_lora), dt)
        self.o_weight = _new_param((H, self.hpr * self.v_dim), dt)
        # Bound by bind_kv_cache: [num_blocks, 1, block_size, kv_lora].
        self.k_cache: torch.Tensor | None = None
        self.v_cache = None
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        dt = self.dtype
        lay, hpr = self.layout, self.hpr
        per_head = self.nope + self.v_dim

        def q_rows(r):
            return [lay.full_range(r, self.nope)]

        def k_rows(r):
            h0 = lay.first_head(r)
            return [((h0 + i) * per_head, self.nope) for i in range(hpr)]

        def v_rows(r):
            h0 = lay.first_head(r)
            return [((h0 + i) * per_head + self.nope, self.v_dim) for i in range(hpr)]

        def o_cols(r):
            return [lay.full_range(r, self.v_dim)]

        set_weight_loader(self.q_a_weight, dequant_loader(None, None, dt))
        set_weight_loader(self.kv_a_weight, dequant_loader(None, None, dt))
        set_weight_loader(self.q_b_weight, dequant_loader([q_rows], None, dt))
        set_weight_loader(self.kv_b_k_weight, dequant_loader([k_rows], None, dt))
        set_weight_loader(self.kv_b_v_weight, dequant_loader([v_rows], None, dt))
        set_weight_loader(self.o_weight, dequant_loader(None, o_cols, dt))
        for p in (self.q_a_norm, self.kv_a_norm):
            set_weight_loader(p, _cast_loader(dt))

    def checkpoint_keys(self, prefix: str) -> dict[str, list[str]]:
        a = f"{prefix}.self_attn"
        return {
            "q_a_weight": [f"{a}.q_a_proj.weight"],
            "q_a_norm": [f"{a}.q_a_layernorm.weight"],
            "q_b_weight": [f"{a}.q_b_proj.weight"],
            "kv_a_weight": [f"{a}.kv_a_proj_with_mqa.weight"],
            "kv_a_norm": [f"{a}.kv_a_layernorm.weight"],
            "kv_b_k_weight": [f"{a}.kv_b_proj.weight"],
            "kv_b_v_weight": [f"{a}.kv_b_proj.weight"],
            "o_weight": [f"{a}.o_proj.weight"],
        }

    def layer_spec(self) -> LayerSpec:
        return LayerSpec(
            name=self.layer_name,
            num_kv_heads=1,
            head_size=self.kv_lora,
            dtype=self.dtype,
            key_only=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Write the latents of the step, then attend to the paged context.

        Args:
            x: ``[T, H]`` normalized hidden states, ``R`` request rows of
                ``T // R`` tokens each.
            positions: ``[T]`` position of each token.
            attn_metadata: Per-layer step metadata of the runner.
        """
        cache = self.k_cache
        if cache is None:
            raise RuntimeError(
                f"The KV cache of {self.layer_name} is not bound. Call "
                "bind_kv_cache() before the forward."
            )
        meta = attn_metadata[self.layer_name]
        block_table = meta["block_table_tensor"]
        num_blocks, block_size = cache.shape[0], cache.shape[2]
        T = x.shape[0]
        R, W = block_table.shape
        L = T // R
        hpr = self.hpr

        q = F.linear(
            rms_norm(F.linear(x, self.q_a_weight), self.q_a_norm, self.eps),
            self.q_b_weight,
        ).view(R, L, hpr, self.nope)
        latent = rms_norm(F.linear(x, self.kv_a_weight), self.kv_a_norm, self.eps)

        # A pad slot (-1) goes to the null block 0.
        blocks, offsets = paged_slot_indices(
            meta["slot_mapping"].reshape(-1).to(torch.int64), block_size, num_blocks
        )
        cache.index_put_(
            (blocks, torch.zeros_like(blocks), offsets), latent.to(cache.dtype)
        )

        # Read one (block, head, slot) row for each context position. Block 0
        # is the null block, and the runner fills the table after the used
        # blocks with -1.
        valid_blocks = (block_table > 0) & (block_table < num_blocks)
        safe = torch.where(valid_blocks, block_table, torch.zeros_like(block_table)).to(
            torch.int64
        )
        S = W * block_size
        in_block = torch.arange(block_size, dtype=torch.int64, device=x.device)
        read_slots = (safe[:, :, None] * block_size + in_block).reshape(R, S)
        slot_block, slot_pos = paged_slot_indices(read_slots, block_size, num_blocks)
        ctx = cache[slot_block, torch.zeros_like(slot_block), slot_pos]  # [R, S, C]
        key_valid = valid_blocks.repeat_interleave(block_size, dim=1)  # [R, S]
        ctx = torch.where(key_valid[..., None], ctx, torch.zeros_like(ctx)).to(x.dtype)

        k = F.linear(ctx, self.kv_b_k_weight).view(R, S, hpr, self.nope)
        v = F.linear(ctx, self.kv_b_v_weight).view(R, S, hpr, self.v_dim)
        scores = torch.einsum("rlhd,rshd->rhls", q, k).float() * self.scaling
        key_pos = torch.arange(S, device=x.device, dtype=torch.int64).view(1, 1, S)
        visible = key_pos <= positions.to(torch.int64).view(R, L, 1)
        visible = visible & key_valid[:, None, :]
        scores = scores.masked_fill(~visible[:, None], torch.finfo(scores.dtype).min)
        probs = torch.softmax(scores, dim=-1).to(x.dtype)
        o = torch.einsum("rhls,rshd->rlhd", probs, v).reshape(T, hpr * self.v_dim)
        # >>> PARALLELISM: row-parallel o_proj, FP32 all-reduce <<<
        return _all_reduce_fp32(self.tp_group, F.linear(o, self.o_weight), x.dtype)


class Glm5NextMLP(nn.Module):
    """Dense or shared-expert SwiGLU MLP. Returns the FP32 partial sum of the rank."""

    def __init__(self, config: Glm5NextConfig, intermediate: int):
        super().__init__()
        tp = get_tp_group().world_size
        if intermediate % tp != 0:
            raise ValueError(
                f"MLP intermediate size {intermediate} does not divide by TP "
                f"{tp}. Use a TP degree that divides {intermediate}."
            )
        self.local = intermediate // tp
        self.limit = config.swiglu_limit
        dt = config.torch_dtype
        H = config.hidden_size
        self.gate_weight = _new_param((self.local, H), dt)
        self.up_weight = _new_param((self.local, H), dt)
        self.down_weight = _new_param((H, self.local), dt)

        def rows(r):
            return [(r * self.local, self.local)]

        set_weight_loader(self.gate_weight, dequant_loader([rows], None, dt))
        set_weight_loader(self.up_weight, dequant_loader([rows], None, dt))
        set_weight_loader(self.down_weight, dequant_loader(None, rows, dt))

    def checkpoint_keys(self, prefix: str) -> dict[str, list[str]]:
        return {
            "gate_weight": [f"{prefix}.gate_proj.weight"],
            "up_weight": [f"{prefix}.up_proj.weight"],
            "down_weight": [f"{prefix}.down_proj.weight"],
        }

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        h = swiglu_clamped(
            F.linear(x, self.gate_weight), F.linear(x, self.up_weight), self.limit
        )
        return F.linear(h, self.down_weight).float()


class Glm5NextDenseBlock(nn.Module):
    def __init__(self, config: Glm5NextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.mlp = Glm5NextMLP(config, config.intermediate_size)

    def checkpoint_keys(self, prefix: str, rank: int) -> dict[str, list[str]]:
        keys = self.mlp.checkpoint_keys(f"{prefix}.mlp")
        return {f"mlp.mlp.{k}": v for k, v in keys.items()}

    def forward(self, x: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
        # >>> PARALLELISM: row-parallel down_proj, FP32 all-reduce <<<
        return _all_reduce_fp32(self.tp_group, self.mlp.partial(x), x.dtype)


class Glm5NextMoE(nn.Module):
    """Sigmoid-routed MoE with one shared expert.

    >>> PARALLELISM: each rank runs its local experts on all tokens. <<<
    A dense combine with the routing weights of the local experts replaces a
    token dispatch. One all-reduce adds the routed and shared partial sums.
    """

    def __init__(self, config: Glm5NextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        tp = self.tp_group.world_size
        H = config.hidden_size
        dt = config.torch_dtype
        self.config = config
        self.num_experts = config.n_routed_experts
        self.layout = ExpertLayout(self.num_experts, config.moe_intermediate_size, tp)
        self.local_experts = self.layout.experts_per_rank
        self.local_inter = self.layout.intermediate_per_rank
        self.limit = config.swiglu_limit

        self.router_weight = _new_param((self.num_experts, H), dt)
        # <-- MODEL-SPECIFIC: the HF model keeps the correction bias in FP32.
        self.router_bias = _new_param((self.num_experts,), torch.float32)
        self.gate_up_weight = _new_param(
            (self.local_experts, 2 * self.local_inter, H), dt
        )
        self.down_weight = _new_param((self.local_experts, H, self.local_inter), dt)
        self.shared = Glm5NextMLP(
            config, config.moe_intermediate_size * config.n_shared_experts
        )

        lay = self.layout

        def rows(r):
            return [(lay.intermediate_start(r), self.local_inter)]

        set_weight_loader(
            self.gate_up_weight,
            stacked_expert_loader(self.local_experts, 2, rows, None, dt),
        )
        set_weight_loader(
            self.down_weight,
            stacked_expert_loader(self.local_experts, 1, None, rows, dt),
        )
        set_weight_loader(self.router_weight, _cast_loader(dt))
        set_weight_loader(self.router_bias, _cast_loader(torch.float32))

    def checkpoint_keys(self, prefix: str, rank: int) -> dict[str, list[str]]:
        m = f"{prefix}.mlp"
        e0 = self.layout.first_expert(rank)
        gate_up, down = [], []
        for e in range(e0, e0 + self.local_experts):
            ex = f"{m}.experts.{e}"
            gate_up += [f"{ex}.gate_proj.weight", f"{ex}.up_proj.weight"]
            down.append(f"{ex}.down_proj.weight")
        keys = {
            "mlp.router_weight": [f"{m}.gate.weight"],
            "mlp.router_bias": [f"{m}.gate.e_score_correction_bias"],
            "mlp.gate_up_weight": gate_up,
            "mlp.down_weight": down,
        }
        for k, v in self.shared.checkpoint_keys(f"{m}.shared_experts").items():
            keys[f"mlp.shared.{k}"] = v
        return keys

    def forward(self, x: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
        c = self.config
        dense_w = route_tokens(
            x,
            self.router_weight,
            self.router_bias,
            c.num_experts_per_tok,
            c.n_group,
            c.topk_group,
            c.norm_topk_prob,
            c.routed_scaling_factor,
        )
        # >>> PARALLELISM: the routing weights of the experts of this rank <<<
        group = torch.div(rank, self.layout.intermediate_split, rounding_mode="floor")
        local_idx = group * self.local_experts + torch.arange(
            self.local_experts, device=x.device, dtype=torch.int64
        )
        local_w = dense_w.index_select(1, local_idx)  # [T, E_local]

        gu = torch.einsum("th,eih->eti", x, self.gate_up_weight)
        gate, up = gu.split(self.local_inter, dim=-1)
        act = swiglu_clamped(gate, up, self.limit)
        y = torch.einsum("eti,ehi->eth", act, self.down_weight).float()
        routed = (y * local_w.transpose(0, 1).unsqueeze(-1)).sum(0)
        out = routed + self.shared.partial(x)
        # >>> PARALLELISM: FP32 all-reduce of the routed and shared partials <<<
        return _all_reduce_fp32(self.tp_group, out, x.dtype)


class Glm5NextDecoderLayer(nn.Module):
    def __init__(self, config: Glm5NextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_linear = config.is_linear_layer(layer_idx)
        self.self_attn = (
            Glm5NextLinearAttention(config, layer_idx)
            if self.is_linear
            else Glm5NextLatentAttention(config, layer_idx)
        )
        self.mlp = (
            Glm5NextMoE(config)
            if config.is_moe_layer(layer_idx)
            else Glm5NextDenseBlock(config)
        )
        dt = config.torch_dtype
        self.input_layernorm = Glm5NextRMSNorm(
            config.hidden_size, config.rms_norm_eps, dt
        )
        self.post_attention_layernorm = Glm5NextRMSNorm(
            config.hidden_size, config.rms_norm_eps, dt
        )
        self.attn_hc = Glm5NextHyperConnection(config)
        self.ffn_hc = Glm5NextHyperConnection(config)

    def checkpoint_keys(self, prefix: str, rank: int) -> dict[str, list[str]]:
        keys = {
            "input_layernorm.weight": [f"{prefix}.input_layernorm.weight"],
            "post_attention_layernorm.weight": [
                f"{prefix}.post_attention_layernorm.weight"
            ],
        }
        for site in ("attn", "ffn"):
            for part in ("fn", "base", "scale"):
                keys[f"{site}_hc.{part}"] = [f"{prefix}.hc_{site}_{part}"]
        for name, key in self.self_attn.checkpoint_keys(prefix).items():
            keys[f"self_attn.{name}"] = key
        keys.update(self.mlp.checkpoint_keys(prefix, rank))
        return keys

    def forward(
        self,
        streams: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        valid: torch.Tensor,
        rank: torch.Tensor,
    ) -> torch.Tensor:
        residual = streams
        post, comb, x = self.attn_hc(streams)
        x = self.input_layernorm(x)
        if self.is_linear:
            x = self.self_attn(x, attn_metadata, valid)
        else:
            x = self.self_attn(x, positions, attn_metadata)
        streams = hyper_connection_expand(post, comb, x, residual)

        residual = streams
        post, comb, x = self.ffn_hc(streams)
        x = self.post_attention_layernorm(x)
        x = self.mlp(x, rank)
        return hyper_connection_expand(post, comb, x, residual)


class Glm5NextTextModel(nn.Module):
    def __init__(self, config: Glm5NextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: vocab-sharded embedding, full token output <<<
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
            [Glm5NextDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Glm5NextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        valid: torch.Tensor,
        rank: torch.Tensor,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        # <-- MODEL-SPECIFIC: hc_mult residual streams in the model dtype.
        streams = x.unsqueeze(1).expand(-1, self.config.hc_mult, -1).contiguous()
        for layer in self.layers:
            streams = layer(streams, positions, attn_metadata, valid, rank)
        # The final collapse is the mean of the streams.
        return self.norm(streams.mean(dim=1))


# =============================================================================
# Section 5: LM head, cache spec and weight loading
# =============================================================================


class Glm5NextForCausalLM(nn.Module):
    """GLM-5.3-Flash text model with a column-parallel LM head.

    <-- MODEL-SPECIFIC: separate lm_head weight (tie_word_embeddings=False).
    """

    def __init__(self, config: Glm5NextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        validate_tp_size(config, self.world_size)
        self.model = Glm5NextTextModel(config)
        self.mla_layer_ids = [
            i for i in range(config.num_hidden_layers) if not config.is_linear_layer(i)
        ]
        if not self.mla_layer_ids:
            raise ValueError(
                "The model has no MLA layer. The runner needs one attention layer "
                "to give the step metadata."
            )
        self.metadata_layer_name = f"layers.{self.mla_layer_ids[0]}.self_attn"

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: column-parallel LM head <<<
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

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None
    ) -> "Glm5NextForCausalLM":
        return cls(Glm5NextConfig.from_configs(hf_config, neuron_config))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if spec_decode_metadata is not None:
            raise ValueError(
                "Speculative decoding is not supported for GLM-5.3-Flash. Remove "
                "the speculative config."
            )
        if inputs_embeds is not None:
            raise ValueError(
                "GLM-5.3-Flash on Neuron takes token ids only. Remove the prompt "
                "embeddings."
            )
        positions = positions.to(torch.int32)
        meta = attn_metadata[self.metadata_layer_name]
        max_query_len = meta["max_query_len"]
        is_prefill = max_query_len > meta["decode_token_threshold"]
        # A real token has a KV slot in a real block (block id >= 1). The
        # runner maps a pad token to the null block 0 or to -1. The recurrent
        # groups have no KV slots, so read the slots of the attention group.
        valid = meta["slot_mapping"].reshape(-1) >= meta["block_size"]
        rank_t = _rank_tensor(rank, self.tp_group)

        hidden = self.model(input_ids, positions, attn_metadata, valid, rank_t)

        if (
            not is_prefill
            and max_query_len == 1
            and sampling_positions is not None
            and hidden.shape[0] == sampling_positions.shape[0]
        ):
            hidden_for_logits = hidden
        else:
            hidden_for_logits = torch.index_select(hidden, 0, sampling_positions)
        logits = self.lm_head(hidden_for_logits)
        if self.on_device_sampling_config is None:
            return logits

        sampled = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank_t
        )
        gathered = None
        if self._gather_logits:
            gathered = self.tp_group.all_gather(logits, dim=1)
        return sampled, gathered

    # ── KV cache and recurrent state ──────────────────────────────────────

    def get_kv_spec(self) -> KVSpec:
        """Return a key-only layer for each MLA layer and a recurrent layer for each KDA layer."""
        layers = []
        for layer in self.model.layers:
            if layer.is_linear:
                layers.append(layer.self_attn.recurrent_layer_spec(self.config))
            else:
                layers.append(layer.self_attn.layer_spec())
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the latent caches of the MLA layers and the state pages of the KDA layers."""
        for layer in self.model.layers:
            mixer = layer.self_attn
            name = mixer.layer_name
            if name not in kv_caches:
                raise KeyError(f"The cache of layer {name} is not initialized.")
            views = kv_caches[name]
            if not layer.is_linear:
                if len(views) != 1:
                    raise ValueError(
                        f"The cache of {name} has {len(views)} tensors, but a "
                        "key-only MLA layer needs 1."
                    )
                cache = views[0]
                if (
                    cache.ndim != 4
                    or cache.shape[1] != 1
                    or cache.shape[3] != (mixer.kv_lora)
                ):
                    raise ValueError(
                        f"The latent cache of {name} has the shape "
                        f"{tuple(cache.shape)}. Use [blocks, 1, block_size, "
                        f"{mixer.kv_lora}]."
                    )
                if cache.dtype != mixer.dtype:
                    raise ValueError(
                        f"The latent cache of {name} is {cache.dtype}. "
                        f"GLM-5.3-Flash needs {mixer.dtype}. Leave "
                        "--kv-cache-dtype unset."
                    )
                mixer.k_cache = cache
                continue
            if len(views) != len(mixer.state_shapes):
                raise ValueError(
                    f"The cache of {name} has {len(views)} state views. Give "
                    f"{len(mixer.state_shapes)} views (conv, recurrent)."
                )
            for view, shape, dtype in zip(
                views, mixer.state_shapes, mixer.state_dtypes, strict=True
            ):
                if tuple(view.shape[1:]) != tuple(shape) or view.dtype != dtype:
                    raise ValueError(
                        f"The state view of {name} has the shape "
                        f"{tuple(view.shape[1:])} {view.dtype}. Use {tuple(shape)} "
                        f"{dtype}."
                    )
            bases, layout = prepare_mamba_state_cache_access(views)
            mixer.state_cache_bases = tuple(bases)
            mixer.state_cache_layout = layout

    # ── Weight loading ────────────────────────────────────────────────────

    def checkpoint_mappings(self, rank: int, fp8_keys: set[str]) -> dict:
        """Map each parameter name to its checkpoint keys.

        A key in ``fp8_keys`` has a block scale. The mapping adds the scale key
        after the weight key.
        """
        raw: dict[str, list[str]] = {
            "model.embed_tokens.weight": [f"{CKPT_PREFIX}embed_tokens.weight"],
            "model.norm.weight": [f"{CKPT_PREFIX}norm.weight"],
            "lm_head.weight": ["lm_head.weight"],
        }
        for i, layer in enumerate(self.model.layers):
            for name, keys in layer.checkpoint_keys(
                f"{CKPT_PREFIX}layers.{i}", rank
            ).items():
                raw[f"model.layers.{i}.{name}"] = keys

        mappings: dict[str, str | list[str]] = {}
        for name, keys in raw.items():
            with_scales = []
            for key in keys:
                with_scales.append(key)
                if key in fp8_keys:
                    with_scales.append(key + SCALE_SUFFIX)
            mappings[name] = with_scales[0] if len(with_scales) == 1 else with_scales
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load and shard the text model of the checkpoint for this rank.

        The loader does not read the vision tower (``model.visual.*``), the
        MTP layer (layer 45) or the sparse attention indexer. See the module
        docstring for the reason.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        names = checkpoint.get_tensor_names()
        fp8_keys = {n[: -len(SCALE_SUFFIX)] for n in names if n.endswith(SCALE_SUFFIX)}
        mappings = self.checkpoint_mappings(self.rank, fp8_keys)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        )
        self.load_state_dict(result.state_dict, strict=False, assign=True)
        missing = [
            name
            for name, param in self.named_parameters()
            if name not in result.state_dict or param.is_meta
        ]
        if missing:
            raise RuntimeError(
                f"{len(missing)} parameters did not load, for example "
                f"{missing[:4]}. Make sure that the checkpoint is complete."
            )

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Index the checkpoint for the CPU compile path. Read no weights."""
        SafetensorsCheckpoint(checkpoint_path, cache_dir)._ensure_indexed()
