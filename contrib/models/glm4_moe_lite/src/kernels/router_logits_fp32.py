# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernel: FP32 router logits for a learned MoE router.

This kernel is part of this contrib model; vLLM Neuron 0.32.0.1.3.0 does not
ship it. ``src/router_logits_fp32.py`` gates and launches it.

The kernel computes ``logits = FP32(x) @ FP32(w)`` with FP32 PSUM accumulation.
It returns the FP32 logits and does no activation or selection. A router that
adds a correction bias only to the selection scores (for example the sigmoid
``noaux_tc`` router of GLM-4.7-Flash) cannot use the nkilib ``router_topk``
kernel, because that kernel adds its bias to the logits. Such a router runs
this kernel for the matmul and keeps the selection on the ``[T, E]`` result.

The kernel loads each token tile of ``x`` with contiguous rows. The Tensor
Engine transposes each 128-column block, and the copy from PSUM converts it to
FP32. A conversion from BF16 to FP32 is exact, so a BF16 ``x`` gives the same
logits as an FP32 copy of ``x``.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)

# Partition-dim tile height. The compiler needs a Python int for SBUF shapes.
P_MAX = 128

# The largest expert count. The moving free size of nc_matmul limits it.
MAX_EXPERTS = 512


@nki.jit
def router_logits_fp32(x: nl.ndarray, w: nl.ndarray) -> nl.ndarray:
    """Compute ``x @ w`` in FP32 for a learned MoE router.

    The kernel divides the token rows between the programs of the launch grid.
    Each program processes its rows in tiles of 128 tokens.

    Dimensions:
        T: Token count.
        H: Hidden size. H must be a multiple of 128.
        E: Expert count. E must be 512 or less.

    Args:
        x (nl.ndarray): [T, H] @ HBM, hidden states in BF16 or FP32.
        w (nl.ndarray): [H, E] @ HBM, router weight in FP32.

    Returns:
        out (nl.ndarray): [T, E] @ HBM, FP32 router logits.

    Example:
        >>> # x is a [T, 2048] bfloat16 HBM tensor.
        >>> # w is a [2048, 64] float32 HBM tensor.
        >>> logits = router_logits_fp32[2](x, w)  # [T, 64] float32
    """
    kernel_assert(len(x.shape) == 2, f"x must be [T, H], got {x.shape}")
    kernel_assert(len(w.shape) == 2, f"w must be [H, E], got {w.shape}")
    T, H = x.shape
    H_w, E = w.shape
    kernel_assert(H == H_w, f"H of x ({H}) and H of w ({H_w}) must be equal")
    kernel_assert(H % P_MAX == 0, f"H ({H}) must be a multiple of {P_MAX}")
    kernel_assert(E <= MAX_EXPERTS, f"E ({E}) must be {MAX_EXPERTS} or less")
    kernel_assert(w.dtype == nl.float32, f"w must be float32, got {w.dtype}")
    kernel_assert(
        x.dtype == nl.float32 or x.dtype == nl.bfloat16,
        f"x must be float32 or bfloat16, got {x.dtype}",
    )

    num_h_tiles = H // P_MAX

    _, num_shards, shard_id = get_verified_program_sharding_info(
        "router_logits_fp32", (0, 1)
    )
    nominal_shard = div_ceil(T, num_shards)
    shard_offset = shard_id * nominal_shard
    shard_size = min(nominal_shard, T - shard_offset) if shard_offset < T else 0

    out = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.shared_hbm)

    # Load w once. Partition p of block j holds row j * 128 + p of w.
    w_sb = nl.ndarray((P_MAX, num_h_tiles, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=w_sb,
        src=w.ap(pattern=[[E, P_MAX], [P_MAX * E, num_h_tiles], [1, E]], offset=0),
    )

    for t_start in range(shard_offset, shard_offset + shard_size, P_MAX):
        tile_t = min(P_MAX, shard_offset + shard_size - t_start)

        x_rows = nl.ndarray((P_MAX, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=x_rows[0:tile_t, 0:H],
            src=x[t_start : t_start + tile_t, 0:H],
        )

        # Put H on the partitions. The PSUM-to-SBUF copy converts to FP32.
        x_t = nl.ndarray((P_MAX, num_h_tiles, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        for h_idx in range(num_h_tiles):
            transpose_psum = nl.ndarray((P_MAX, P_MAX), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(
                dst=transpose_psum[0:P_MAX, 0:tile_t],
                data=x_rows[0:tile_t, nl.ds(h_idx * P_MAX, P_MAX)],
            )
            nisa.tensor_copy(
                dst=x_t[0:P_MAX, h_idx, 0:tile_t],
                src=transpose_psum[0:P_MAX, 0:tile_t],
            )

        logits_psum = nl.ndarray((P_MAX, E), dtype=nl.float32, buffer=nl.psum)
        for h_idx in nl.affine_range(num_h_tiles):
            nisa.nc_matmul(
                dst=logits_psum[0:tile_t, 0:E],
                stationary=x_t[0:P_MAX, h_idx, 0:tile_t],
                moving=w_sb[0:P_MAX, h_idx, 0:E],
                accumulate=(h_idx > 0),
            )

        logits_sb = nl.ndarray((P_MAX, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=logits_sb[0:tile_t, 0:E], src=logits_psum[0:tile_t, 0:E])
        nisa.dma_copy(
            dst=out[t_start : t_start + tile_t, 0:E],
            src=logits_sb[0:tile_t, 0:E],
        )

    return out
