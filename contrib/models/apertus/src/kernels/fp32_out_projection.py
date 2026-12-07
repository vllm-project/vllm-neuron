# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Output projection NKI kernel with an FP32 output, for decode.

Computes the output projection of one tensor-parallel rank::

    out[t, h] = sum_k x_t[k, t] * w[k, h]

The inputs are BF16. The kernel accumulates in FP32 PSUM and writes FP32 rows.
It does not round the result to BF16. The caller reduces the partial sums
across the tensor-parallel ranks in FP32, then casts to BF16 one time.

The installed output projection kernels write the result in the dtype of the
attention input. At a high tensor-parallel degree, one rank can hold most of a
large output element. A BF16 partial sum then adds a second BF16 rounding of
that element after the reduction.

Data flow:

1. Load ``x_t[k, t]``. The contraction axis is on the partitions, so the
   tile is the stationary operand. No transpose is necessary.
2. For each output H tile, load ``w[k, h]`` and accumulate
   ``sum_k x_t[k, t] * w[k, h]`` over the K tiles in FP32 PSUM.
3. Copy the PSUM tile to an FP32 SBUF tile and store it to HBM.

LNC sharding: a grid of 2 splits the output H axis. The cores write disjoint
slices of ``out``, so they need no reduction.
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

# Partition-dim tile height. The compiler needs Python ints for SBUF shapes.
_P = 128

# Token tile width of one stationary load. Each matmul uses a 128-token
# subtile, because the stationary free size must not exceed 128.
_T_TILE = 512

# Output H tile width (one PSUM bank of 512 FP32 elements).
_H_TILE = 512

# SBUF limit of this tiling, for each partition at K = 4096: the token tile
# x_t and the weight tile use 32 KiB each, and the FP32 output tile uses
# 2 KiB. The total stays below the 192 KiB of one Trn2 partition.
_MAX_K = 4096


@nki.jit
def fp32_out_projection(x_t: nl.ndarray, w: nl.ndarray) -> nl.ndarray:
    """Compute ``x_t.T @ w`` with FP32 accumulation and an FP32 output.

    Dimensions:
        K: Contraction size (query heads of the rank times the head
            dimension), at most 4096. The last PE tile can be partial.
        T: Token count, any size.
        H: Hidden size. It must divide by the LNC grid.

    Args:
        x_t: BF16 HBM ``[K, T]`` attention output. Row ``n * D + d`` holds
            head ``n`` and head-dimension index ``d``.
        w: BF16 HBM ``[K, H]`` output projection shard.

    Returns:
        FP32 HBM ``[T, H]`` partial sum of this rank.

    Pseudocode:
        for each token tile t:
            load x_t[:, t]
            for each H tile j:
                for each 128-token subtile s:
                    out[s, j] = sum_k x_t[k, s] * w[k, j]

    Example:
        >>> # out = fp32_out_projection(x_t, w)
    """
    k_size, t_size = x_t.shape
    kernel_assert(
        tuple(w.shape)[0] == k_size,
        f"w must be [K={k_size}, H]. Got {tuple(w.shape)}.",
    )
    h_size = w.shape[1]
    kernel_assert(k_size <= _MAX_K, f"K ({k_size}) must be at most {_MAX_K}.")

    n_k_tiles = div_ceil(k_size, _P)

    # LNC sharding. Split the output H axis.
    _, num_shards, shard_id = get_verified_program_sharding_info(
        "fp32_out_projection", (0, 1)
    )
    h_begin = 0
    h_end = h_size
    if num_shards > 1:
        kernel_assert(
            h_size % num_shards == 0,
            f"H ({h_size}) must divide by the LNC grid ({num_shards}).",
        )
        h_per_shard = h_size // num_shards
        h_begin = shard_id * h_per_shard
        h_end = h_begin + h_per_shard

    out = nl.ndarray((t_size, h_size), dtype=nl.float32, buffer=nl.shared_hbm)

    for t0 in range(0, t_size, _T_TILE):
        tt = min(_T_TILE, t_size - t0)
        n_t_sub = div_ceil(tt, _P)

        # Step 1: load the stationary tiles x_t[k, j, t].
        a_t = nl.ndarray((_P, n_k_tiles, _T_TILE), dtype=x_t.dtype, buffer=nl.sbuf)
        for j in range(n_k_tiles):
            ksz = min(_P, k_size - j * _P)
            nisa.dma_copy(
                dst=a_t[0:ksz, j, 0:tt],
                src=x_t[j * _P : j * _P + ksz, t0 : t0 + tt],
            )

        # Steps 2 and 3: accumulate over the K tiles, then store FP32 rows.
        for h0 in range(h_begin, h_end, _H_TILE):
            hsz = min(_H_TILE, h_end - h0)
            w_sb = nl.ndarray((_P, n_k_tiles, _H_TILE), dtype=w.dtype, buffer=nl.sbuf)
            for j in range(n_k_tiles):
                ksz = min(_P, k_size - j * _P)
                nisa.dma_copy(
                    dst=w_sb[0:ksz, j, 0:hsz],
                    src=w[j * _P : j * _P + ksz, h0 : h0 + hsz],
                )
            for ts in range(n_t_sub):
                s0 = ts * _P
                tsz = min(_P, tt - s0)
                res_psum = nl.ndarray((_P, _H_TILE), dtype=nl.float32, buffer=nl.psum)
                for j in range(n_k_tiles):
                    ksz = min(_P, k_size - j * _P)
                    nisa.nc_matmul(
                        dst=res_psum[0:tsz, 0:hsz],
                        stationary=a_t[0:ksz, j, s0 : s0 + tsz],
                        moving=w_sb[0:ksz, j, 0:hsz],
                        accumulate=(j > 0),
                    )
                out_sb = nl.ndarray((_P, _H_TILE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=out_sb[0:tsz, 0:hsz], src=res_psum[0:tsz, 0:hsz])
                nisa.dma_copy(
                    dst=out[t0 + s0 : t0 + s0 + tsz, h0 : h0 + hsz],
                    src=out_sb[0:tsz, 0:hsz],
                )

    return out


def fp32_out_projection_torch_ref(
    x_t: torch.Tensor, w: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Torch reference for :func:`fp32_out_projection`.

    The signature matches the kernel.

    Args:
        x_t: ``[K, T]`` attention output.
        w: ``[K, H]`` output projection shard.

    Returns:
        Dict with key ``"out"`` that holds the FP32 ``[T, H]`` result.

    Example:
        >>> import torch
        >>> x_t = torch.zeros(256, 2, dtype=torch.bfloat16)
        >>> w = torch.zeros(256, 128, dtype=torch.bfloat16)
        >>> fp32_out_projection_torch_ref(x_t, w)["out"].shape
        torch.Size([2, 128])
    """
    return {"out": torch.matmul(x_t.float().t(), w.float())}
