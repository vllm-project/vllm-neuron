# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Dense projection NKI kernel with a float32 output, for TP partial sums.

The kernel computes ``out[T, H] = x_t[K, T].T @ weight[K, H]``. PSUM keeps the
float32 sum, and the kernel writes the float32 sum to HBM. No step rounds the
result to the input dtype. The model uses it for the row-parallel attention
output projection, whose partial sums go into a float32 TP reduction, and for
the vocabulary-sharded LM head.

Data flow:

1. Load all K tiles of one weight column block into SBUF, one time.
2. For each token tile, load the K tiles of ``x_t`` and accumulate
   ``sum_k x_t[k, t] * weight[k, h]`` over the K tiles in float32 PSUM.
3. Copy the PSUM tile to a float32 SBUF tile and store it to HBM.

LNC sharding: the cores of the launch grid split the H dimension. Each core
writes a disjoint block of columns, so the cores need no reduction.
"""

from typing import Dict

import nki
import nki.isa as nisa
import nki.language as nl
import torch

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)

# The contraction dimension K is on the partitions.
P_MAX = 128
# Stationary free dimension: the token tile.
T_TILE = 128
# Moving free dimension: the output column tile. One PSUM bank holds 512 float32.
H_TILE = 512
# The kernel keeps all K tiles of one weight column block in SBUF. This limit
# keeps that block at or below 64 KiB for each partition with a 2-byte dtype.
MAX_K = 8192


@nki.jit
def linear_f32_out(
    x_t: nl.ndarray,
    weight: nl.ndarray,
) -> nl.ndarray:
    """
    Compute ``x_t.T @ weight`` with a float32 output.

    Dimensions:
        K: Contraction dimension, for example ``num_heads * head_dim``
        T: Token count
        H: Output dimension, for example the hidden size

    Args:
        x_t (nl.ndarray): [K, T] @ HBM, the activation with K first. A
            ``[N, D, T]`` attention output with ``tp_out=True`` gives this
            layout with a reshape only.
        weight (nl.ndarray): [K, H] @ HBM, same dtype as ``x_t``.

    Returns:
        out (nl.ndarray): [T, H] @ HBM, float32.

    Notes:
        - The LNC cores share the H dimension. Each core computes a contiguous
          block of columns.
        - Each weight column block loads one time. The token tiles reuse it.
        - PSUM accumulates over all K tiles. The float32 PSUM value goes to a
          float32 SBUF tile, then to HBM.

    Example:
        >>> # x_t is a [896, 1024] bf16 HBM tensor, weight is [896, 3584] bf16.
        >>> out = linear_f32_out(x_t, weight)  # [1024, 3584] float32
    """
    kernel_assert(len(x_t.shape) == 2, f"x_t must be [K, T], got {x_t.shape}")
    kernel_assert(len(weight.shape) == 2, f"weight must be [K, H], got {weight.shape}")
    K, T = x_t.shape
    K_weight, H = weight.shape
    kernel_assert(
        K == K_weight,
        f"K of x_t ({K}) is not equal to K of weight ({K_weight})",
    )
    kernel_assert(
        x_t.dtype == weight.dtype,
        f"x_t dtype {x_t.dtype} is not equal to weight dtype {weight.dtype}",
    )
    kernel_assert(K <= MAX_K, f"K ({K}) is larger than the limit ({MAX_K})")

    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)

    _, num_shards, shard_id = get_verified_program_sharding_info(
        "linear_f32_out", (0, 1)
    )
    h_per_shard = div_ceil(H, num_shards)
    h_shard_start = shard_id * h_per_shard
    h_shard_size = min(h_per_shard, H - h_shard_start) if h_shard_start < H else 0

    num_k_tiles = div_ceil(K, P_MAX)
    num_t_tiles = div_ceil(T, T_TILE)
    num_h_tiles = div_ceil(h_shard_size, H_TILE)

    for h_idx in nl.affine_range(num_h_tiles):
        h_start = h_shard_start + h_idx * H_TILE
        h_size = min(H_TILE, h_shard_start + h_shard_size - h_start)

        # Load all K tiles of this weight column block one time.
        weight_sb = nl.ndarray(
            (P_MAX, num_k_tiles, H_TILE), dtype=weight.dtype, buffer=nl.sbuf
        )
        for k_idx in nl.affine_range(num_k_tiles):
            k_start = k_idx * P_MAX
            k_size = min(P_MAX, K - k_start)
            nisa.dma_copy(
                dst=weight_sb[0:k_size, k_idx, 0:h_size],
                src=weight[k_start : k_start + k_size, h_start : h_start + h_size],
            )

        for t_idx in nl.affine_range(num_t_tiles):
            t_start = t_idx * T_TILE
            t_size = min(T_TILE, T - t_start)

            x_sb = nl.ndarray(
                (P_MAX, num_k_tiles, T_TILE), dtype=x_t.dtype, buffer=nl.sbuf
            )
            for k_idx in nl.affine_range(num_k_tiles):
                k_start = k_idx * P_MAX
                k_size = min(P_MAX, K - k_start)
                nisa.dma_copy(
                    dst=x_sb[0:k_size, k_idx, 0:t_size],
                    src=x_t[k_start : k_start + k_size, t_start : t_start + t_size],
                )

            # The first K tile sets PSUM. The other K tiles add to it.
            acc_psum = nl.ndarray((T_TILE, H_TILE), dtype=nl.float32, buffer=nl.psum)
            for k_idx in nl.affine_range(num_k_tiles):
                k_size = min(P_MAX, K - k_idx * P_MAX)
                nisa.nc_matmul(
                    dst=acc_psum[0:t_size, 0:h_size],
                    stationary=x_sb[0:k_size, k_idx, 0:t_size],
                    moving=weight_sb[0:k_size, k_idx, 0:h_size],
                    accumulate=(k_idx > 0),
                )

            # Keep float32 from PSUM to HBM.
            result_sb = nl.ndarray((T_TILE, H_TILE), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=result_sb[0:t_size, 0:h_size],
                src=acc_psum[0:t_size, 0:h_size],
            )
            nisa.dma_copy(
                dst=out[t_start : t_start + t_size, h_start : h_start + h_size],
                src=result_sb[0:t_size, 0:h_size],
            )

    return out


def linear_f32_out_torch_ref(
    x_t: torch.Tensor,
    weight: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute the torch reference for :func:`linear_f32_out`.

    The function promotes both inputs to float32 before the matmul. A bf16 value
    is exact in float32, so the reference has no rounding before the sum.

    Args:
        x_t: Activation with shape ``[K, T]``.
        weight: Weight with shape ``[K, H]``.

    Returns:
        A dictionary with the float32 ``"out"`` tensor of shape ``[T, H]``.

    Example:
        >>> x_t = torch.ones((256, 4), dtype=torch.bfloat16)
        >>> weight = torch.ones((256, 8), dtype=torch.bfloat16)
        >>> tuple(linear_f32_out_torch_ref(x_t, weight)["out"].shape)
        (4, 8)
    """
    return {"out": x_t.float().t() @ weight.float()}
