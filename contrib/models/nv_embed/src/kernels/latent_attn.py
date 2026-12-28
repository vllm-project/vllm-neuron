# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernels for latent cross attention with a sharded head dimension.

The NV-Embed latent attention head has 8 heads with a head dimension of 4096.
Tensor parallelism shards the head dimension, so each rank holds a slice ``D``
of every head. The attention then has two stages with an all-reduce between
them:

1. ``latent_attn_scores`` computes the partial scores ``q @ k^T`` for the
   local slice in float32. The caller sums the partial scores across ranks.
2. ``latent_attn_softmax_pv`` applies ``softmax(scale * scores)`` over the
   latent axis and multiplies the result by the local slice of ``v``.

Both kernels shard the heads across the logical NeuronCores of the launch grid.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import torch

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)

# Partition-dim tile height. The compiler needs a Python int for SBUF tile shapes.
P_MAX = 128

# Largest float32 free dimension of one PSUM bank.
PSUM_FMAX = 512


def _head_shard(num_heads: int):
    """Return the first head and the head count of this program."""
    _, num_shards, shard_id = get_verified_program_sharding_info("latent_attn", (0, 1))
    kernel_assert(
        num_heads % num_shards == 0,
        f"num_heads ({num_heads}) must divide by the launch grid ({num_shards})",
    )
    heads_per_shard = num_heads // num_shards
    return shard_id * heads_per_shard, heads_per_shard


@nki.jit
def latent_attn_scores(q_t: nl.ndarray, k_t: nl.ndarray) -> nl.ndarray:
    """Compute the partial attention scores ``q @ k^T`` in float32.

    Dimensions:
        N: number of heads. It must divide by the launch grid.
        D: local slice of the head dimension. It must be a multiple of 128.
        T: number of query tokens. It must be a multiple of 128.
        S: number of latents. It must be a multiple of 128 and at most 512.

    Args:
        q_t: Query HBM tensor of shape ``[N, D, T]``. The head dimension comes
            before the token dimension, so a DMA loads the contraction axis
            onto the partitions.
        k_t: Key HBM tensor of shape ``[N, D, S]``, with the same dtype as ``q_t``.

    Returns:
        Float32 HBM tensor of shape ``[N, T, S]``.

    Example:
        >>> # q_t is a [8, 256, 1024] float16 HBM tensor.
        >>> # k_t is a [8, 256, 512] float16 HBM tensor.
        >>> scores = latent_attn_scores(q_t, k_t)  # [8, 1024, 512] float32

    Pseudocode:
        for n in local heads:
            k_sb = load(k_t[n])                      # [128, D / 128, S]
            for t_tile:
                acc = 0
                for d_tile:
                    acc += q_t[n, d_tile, t_tile].T @ k_sb[d_tile]
                store(out[n, t_tile], acc)
    """
    num_heads, head_dim, num_tokens = q_t.shape
    kernel_assert(
        tuple(k_t.shape[:2]) == (num_heads, head_dim),
        f"k_t must be [{num_heads}, {head_dim}, S], got {tuple(k_t.shape)}",
    )
    num_latents = k_t.shape[2]
    kernel_assert(head_dim % P_MAX == 0, f"D ({head_dim}) must be a multiple of 128")
    kernel_assert(
        num_tokens % P_MAX == 0, f"T ({num_tokens}) must be a multiple of 128"
    )
    kernel_assert(
        num_latents % P_MAX == 0 and num_latents <= PSUM_FMAX,
        f"S ({num_latents}) must be a multiple of 128 and at most {PSUM_FMAX}",
    )

    head_start, heads_per_shard = _head_shard(num_heads)
    num_d_tiles = div_ceil(head_dim, P_MAX)
    num_t_tiles = div_ceil(num_tokens, P_MAX)

    q_view = q_t.reshape((num_heads * head_dim, num_tokens))
    k_view = k_t.reshape((num_heads * head_dim, num_latents))
    out = nl.ndarray(
        (num_heads, num_tokens, num_latents), dtype=nl.float32, buffer=nl.shared_hbm
    )
    out_view = out.reshape((num_heads * num_tokens, num_latents))

    for head_idx in nl.affine_range(heads_per_shard):
        head = head_start + head_idx

        k_sb = nl.ndarray(
            (P_MAX, num_d_tiles, num_latents), dtype=k_t.dtype, buffer=nl.sbuf
        )
        for d_idx in nl.affine_range(num_d_tiles):
            row = head * head_dim + d_idx * P_MAX
            nisa.dma_copy(
                dst=k_sb[0:P_MAX, d_idx, 0:num_latents],
                src=k_view[row : row + P_MAX, 0:num_latents],
            )

        for t_idx in nl.affine_range(num_t_tiles):
            t_start = t_idx * P_MAX

            q_sb = nl.ndarray(
                (P_MAX, num_d_tiles, P_MAX), dtype=q_t.dtype, buffer=nl.sbuf
            )
            for d_idx in nl.affine_range(num_d_tiles):
                row = head * head_dim + d_idx * P_MAX
                nisa.dma_copy(
                    dst=q_sb[0:P_MAX, d_idx, 0:P_MAX],
                    src=q_view[row : row + P_MAX, t_start : t_start + P_MAX],
                )

            # The first d tile overwrites PSUM. The other d tiles accumulate.
            scores_psum = nl.ndarray(
                (P_MAX, num_latents), dtype=nl.float32, buffer=nl.psum
            )
            for d_idx in nl.affine_range(num_d_tiles):
                nisa.nc_matmul(
                    dst=scores_psum[0:P_MAX, 0:num_latents],
                    stationary=q_sb[0:P_MAX, d_idx, 0:P_MAX],
                    moving=k_sb[0:P_MAX, d_idx, 0:num_latents],
                    accumulate=(d_idx > 0),
                )

            scores_sb = nl.ndarray(
                (P_MAX, num_latents), dtype=nl.float32, buffer=nl.sbuf
            )
            nisa.tensor_copy(dst=scores_sb, src=scores_psum)
            out_row = head * num_tokens + t_start
            nisa.dma_copy(
                dst=out_view[out_row : out_row + P_MAX, 0:num_latents], src=scores_sb
            )

    return out


@nki.jit
def latent_attn_softmax_pv(
    scores: nl.ndarray, v: nl.ndarray, scale: float
) -> nl.ndarray:
    """Compute ``softmax(scale * scores) @ v`` over the latent axis.

    Dimensions:
        N: number of heads. It must divide by the launch grid.
        T: number of query tokens. It must be a multiple of 128.
        S: number of latents. It must be a multiple of 128 and at most 512.
        D: local slice of the head dimension. It must be at most 512.

    Args:
        scores: Float32 HBM tensor of shape ``[N, T, S]``. It holds the full
            scores, after the all-reduce across ranks.
        v: Value HBM tensor of shape ``[N, S, D]``.
        scale: Softmax scale. NV-Embed uses ``cross_dim_head ** -0.5``.

    Returns:
        HBM tensor of shape ``[N, T, D]``, with the same dtype as ``v``.

    Example:
        >>> # scores is a [8, 1024, 512] float32 HBM tensor.
        >>> # v is a [8, 512, 256] float16 HBM tensor.
        >>> out = latent_attn_softmax_pv(scores, v, 4096**-0.5)  # [8, 1024, 256]

    Pseudocode:
        for n in local heads:
            v_sb = load(v[n])                         # [128, S / 128, D]
            for t_tile:
                x = load(scores[n, t_tile])           # [128, S] float32
                m = max(x, axis=1)
                p = exp(scale * x - scale * m)        # sum(p) goes to l
                acc = 0
                for s_tile:
                    acc += transpose(p[:, s_tile]).T @ v_sb[s_tile]
                store(out[n, t_tile], acc / l)
    """
    num_heads, num_tokens, num_latents = scores.shape
    kernel_assert(
        tuple(v.shape[:2]) == (num_heads, num_latents),
        f"v must be [{num_heads}, {num_latents}, D], got {tuple(v.shape)}",
    )
    head_dim = v.shape[2]
    kernel_assert(
        num_tokens % P_MAX == 0, f"T ({num_tokens}) must be a multiple of 128"
    )
    kernel_assert(
        num_latents % P_MAX == 0 and num_latents <= PSUM_FMAX,
        f"S ({num_latents}) must be a multiple of 128 and at most {PSUM_FMAX}",
    )
    kernel_assert(head_dim <= PSUM_FMAX, f"D ({head_dim}) must be at most {PSUM_FMAX}")

    head_start, heads_per_shard = _head_shard(num_heads)
    num_s_tiles = div_ceil(num_latents, P_MAX)
    num_t_tiles = div_ceil(num_tokens, P_MAX)

    scores_view = scores.reshape((num_heads * num_tokens, num_latents))
    v_view = v.reshape((num_heads * num_latents, head_dim))
    out = nl.ndarray(
        (num_heads, num_tokens, head_dim), dtype=v.dtype, buffer=nl.shared_hbm
    )
    out_view = out.reshape((num_heads * num_tokens, head_dim))

    for head_idx in nl.affine_range(heads_per_shard):
        head = head_start + head_idx

        v_sb = nl.ndarray((P_MAX, num_s_tiles, head_dim), dtype=v.dtype, buffer=nl.sbuf)
        for s_idx in nl.affine_range(num_s_tiles):
            row = head * num_latents + s_idx * P_MAX
            nisa.dma_copy(
                dst=v_sb[0:P_MAX, s_idx, 0:head_dim],
                src=v_view[row : row + P_MAX, 0:head_dim],
            )

        for t_idx in nl.affine_range(num_t_tiles):
            row = head * num_tokens + t_idx * P_MAX

            x_sb = nl.ndarray((P_MAX, num_latents), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_sb, src=scores_view[row : row + P_MAX, 0:num_latents])

            # Subtract the row maximum before the exponent for numerical stability.
            row_max = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(
                dst=row_max, op=nl.maximum, data=x_sb, axis=1, keepdims=True
            )
            neg_bias = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=neg_bias, data=row_max, op0=nl.multiply, operand0=-scale
            )

            # p = exp(scale * x - scale * max). The same instruction sums p.
            p_sb = nl.ndarray((P_MAX, num_latents), dtype=v.dtype, buffer=nl.sbuf)
            row_sum = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation_reduce(
                dst=p_sb,
                op=nl.exp,
                data=x_sb,
                reduce_op=nl.add,
                reduce_res=row_sum,
                bias=neg_bias,
                scale=scale,
            )

            # Put the latent axis on the partitions for the PV contraction.
            p_t_sb = nl.ndarray(
                (P_MAX, num_s_tiles, P_MAX), dtype=v.dtype, buffer=nl.sbuf
            )
            for s_idx in nl.affine_range(num_s_tiles):
                s_start = s_idx * P_MAX
                p_t_psum = nl.ndarray((P_MAX, P_MAX), dtype=v.dtype, buffer=nl.psum)
                nisa.nc_transpose(
                    dst=p_t_psum, data=p_sb[0:P_MAX, s_start : s_start + P_MAX]
                )
                nisa.tensor_copy(dst=p_t_sb[0:P_MAX, s_idx, 0:P_MAX], src=p_t_psum)

            # The first s tile overwrites PSUM. The other s tiles accumulate.
            out_psum = nl.ndarray((P_MAX, head_dim), dtype=nl.float32, buffer=nl.psum)
            for s_idx in nl.affine_range(num_s_tiles):
                nisa.nc_matmul(
                    dst=out_psum[0:P_MAX, 0:head_dim],
                    stationary=p_t_sb[0:P_MAX, s_idx, 0:P_MAX],
                    moving=v_sb[0:P_MAX, s_idx, 0:head_dim],
                    accumulate=(s_idx > 0),
                )

            inv_sum = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=inv_sum, data=row_sum)
            out_sb = nl.ndarray((P_MAX, head_dim), dtype=v.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=out_sb, data=out_psum, op0=nl.multiply, operand0=inv_sum
            )
            nisa.dma_copy(dst=out_view[row : row + P_MAX, 0:head_dim], src=out_sb)

    return out


def latent_attn_scores_torch(q_t: torch.Tensor, k_t: torch.Tensor) -> torch.Tensor:
    """Compute the torch reference of ``latent_attn_scores``.

    Args:
        q_t: Query tensor of shape ``[N, D, T]``.
        k_t: Key tensor of shape ``[N, D, S]``.

    Returns:
        Float32 tensor of shape ``[N, T, S]``.

    Example:
        >>> q_t = torch.randn(8, 256, 128, dtype=torch.float16)
        >>> k_t = torch.randn(8, 256, 512, dtype=torch.float16)
        >>> latent_attn_scores_torch(q_t, k_t).shape
        torch.Size([8, 128, 512])
    """
    return torch.matmul(q_t.float().transpose(1, 2), k_t.float())


def latent_attn_softmax_pv_torch(
    scores: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    """Compute the torch reference of ``latent_attn_softmax_pv``.

    Args:
        scores: Float32 tensor of shape ``[N, T, S]``.
        v: Value tensor of shape ``[N, S, D]``.
        scale: Softmax scale.

    Returns:
        Tensor of shape ``[N, T, D]``, with the same dtype as ``v``.

    Example:
        >>> scores = torch.randn(8, 128, 512)
        >>> v = torch.randn(8, 512, 256, dtype=torch.float16)
        >>> latent_attn_softmax_pv_torch(scores, v, 4096**-0.5).shape
        torch.Size([8, 128, 256])
    """
    probs = torch.softmax(scores.float() * scale, dim=-1)
    return torch.matmul(probs, v.float()).to(v.dtype)
