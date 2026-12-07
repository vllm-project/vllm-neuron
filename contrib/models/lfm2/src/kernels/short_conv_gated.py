# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Gated depthwise causal short convolution: the NKI kernel of the LFM2 conv layers.

This kernel computes the mixer of the LFM2 short-convolution layer::

    bx  = b * x
    fir = causal_depthwise_conv(concat(prev_bx, bx), conv_weight)
    y   = c * fir

``prev_bx`` holds the ``K - 1`` values of ``bx`` before the first token. The
caller reads them from the paged state cache. Zero values give a fresh
sequence. The kernel also returns ``bx``, so that the caller can write it to
the state cache.

Layout and mechanics:
    The channels go on the partition axis (128-wide tiles). The time axis is
    the free axis. Each tap is one per-partition scalar multiply-accumulate on
    the vector engine, the same as ``_causal_fir`` in
    ``nkilib.experimental.gdn.gdn_conv1d``. A time tile keeps a ``K - 1``
    halo in front of it, so that each tap reads a plain slice and no tap needs
    a zero pad.

    At an LNC degree larger than 1, each program takes an equal channel range.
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

# Partition-dim tile height. Use a Python int for the SBUF tile shapes.
P_MAX = 128

# Free-dim time tile width. Five fp32 tiles of this width use 20 KiB of each
# partition, which is much less than the SBUF size.
T_TILE_SIZE = 1024


@nki.jit
def short_conv_gated(
    b: nl.ndarray,
    c: nl.ndarray,
    x: nl.ndarray,
    prev_bx: nl.ndarray,
    conv_weight: nl.ndarray,
):
    """Compute the gated depthwise causal short convolution.

    Dimensions:
        B: Number of sequences.
        C: Number of channels on this rank. C divided by the LNC degree must be
            a multiple of the partition tile height.
        T: Number of tokens in each sequence.
        K: Convolution kernel width (3 for LFM2).

    Args:
        b: [B, C, T] @ HBM, input gate.
        c: [B, C, T] @ HBM, output gate.
        x: [B, C, T] @ HBM, convolution input.
        prev_bx: [B, C, K - 1] @ HBM, the values of ``b * x`` for the K - 1
            positions before the first token, oldest first.
        conv_weight: [C, K] @ HBM, depthwise taps. Tap K - 1 multiplies the
            current token.

    Returns:
        y: [B, C, T] @ HBM, ``c * fir``, in the dtype of ``x``.
        bx: [B, C, T] @ HBM, ``b * x``, in the dtype of ``x``.

    Pseudocode:
        for each (sequence, channel tile, time tile):
            ext[:, 0:K-1]     = halo (prev_bx for the first tile, else b * x)
            ext[:, K-1:K-1+t] = b * x
            fir[:, i] = sum_j conv_weight[:, j] * ext[:, i + j]
            y = c * fir
    """
    B, C, T = x.shape
    K = conv_weight.shape[1]
    halo = K - 1

    kernel_assert(K >= 2, f"short_conv_gated needs K >= 2, got K={K}")
    kernel_assert(
        tuple(prev_bx.shape) == (B, C, halo),
        f"prev_bx must be [{B}, {C}, {halo}], got {tuple(prev_bx.shape)}",
    )

    _, n_prgs, prg_id = get_verified_program_sharding_info("short_conv_gated")
    kernel_assert(
        C % n_prgs == 0,
        f"C={C} must divide by the number of programs ({n_prgs})",
    )
    c_per_prg = C // n_prgs
    p_size = min(P_MAX, c_per_prg)
    kernel_assert(
        c_per_prg % p_size == 0,
        f"Channels per program ({c_per_prg}) must be a multiple of {p_size}",
    )
    num_c_tiles = c_per_prg // p_size
    num_t_tiles = div_ceil(T, T_TILE_SIZE)
    c_base = prg_id * c_per_prg

    y = nl.ndarray((B, C, T), dtype=x.dtype, buffer=nl.shared_hbm)
    bx = nl.ndarray((B, C, T), dtype=x.dtype, buffer=nl.shared_hbm)

    for batch_idx in nl.affine_range(B):
        for c_tile_idx in nl.affine_range(num_c_tiles):
            c0 = c_base + c_tile_idx * p_size

            w_sb = nl.ndarray((P_MAX, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=w_sb[0:p_size, 0:K], src=conv_weight[c0 : c0 + p_size, 0:K]
            )

            # The time tiles use a static range, because the first tile reads its
            # halo from prev_bx and the other tiles compute it from b and x.
            for t_tile_idx in range(num_t_tiles):
                t0 = t_tile_idx * T_TILE_SIZE
                t_size = min(T_TILE_SIZE, T - t0)

                # ext keeps bx in the output dtype. The state cache keeps the same
                # rounded values, so a later chunk reads equal values.
                ext = nl.ndarray(
                    (P_MAX, halo + T_TILE_SIZE), dtype=x.dtype, buffer=nl.sbuf
                )

                if t0 == 0:
                    nisa.dma_copy(
                        dst=ext[0:p_size, 0:halo],
                        src=prev_bx[batch_idx, c0 : c0 + p_size, 0:halo],
                    )
                else:
                    hb_sb = nl.ndarray((P_MAX, halo), dtype=nl.float32, buffer=nl.sbuf)
                    hx_sb = nl.ndarray((P_MAX, halo), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(
                        dst=hb_sb[0:p_size, 0:halo],
                        src=b[batch_idx, c0 : c0 + p_size, t0 - halo : t0],
                    )
                    nisa.dma_copy(
                        dst=hx_sb[0:p_size, 0:halo],
                        src=x[batch_idx, c0 : c0 + p_size, t0 - halo : t0],
                    )
                    nisa.tensor_tensor(
                        dst=ext[0:p_size, 0:halo],
                        data1=hb_sb[0:p_size, 0:halo],
                        data2=hx_sb[0:p_size, 0:halo],
                        op=nl.multiply,
                    )

                b_sb = nl.ndarray(
                    (P_MAX, T_TILE_SIZE), dtype=nl.float32, buffer=nl.sbuf
                )
                x_sb = nl.ndarray(
                    (P_MAX, T_TILE_SIZE), dtype=nl.float32, buffer=nl.sbuf
                )
                nisa.dma_copy(
                    dst=b_sb[0:p_size, 0:t_size],
                    src=b[batch_idx, c0 : c0 + p_size, t0 : t0 + t_size],
                )
                nisa.dma_copy(
                    dst=x_sb[0:p_size, 0:t_size],
                    src=x[batch_idx, c0 : c0 + p_size, t0 : t0 + t_size],
                )
                nisa.tensor_tensor(
                    dst=ext[0:p_size, halo : halo + t_size],
                    data1=b_sb[0:p_size, 0:t_size],
                    data2=x_sb[0:p_size, 0:t_size],
                    op=nl.multiply,
                )
                nisa.dma_copy(
                    dst=bx[batch_idx, c0 : c0 + p_size, t0 : t0 + t_size],
                    src=ext[0:p_size, halo : halo + t_size],
                )

                # fir[:, i] = sum_j w[:, j] * ext[:, i + j]. Tap K - 1 multiplies
                # the current token and starts the accumulator.
                acc = nl.ndarray((P_MAX, T_TILE_SIZE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=acc[0:p_size, 0:t_size],
                    data=ext[0:p_size, halo : halo + t_size],
                    op0=nl.multiply,
                    operand0=w_sb[0:p_size, halo:K],
                )
                for tap_idx in range(halo):
                    nisa.scalar_tensor_tensor(
                        dst=acc[0:p_size, 0:t_size],
                        data=ext[0:p_size, tap_idx : tap_idx + t_size],
                        op0=nl.multiply,
                        operand0=w_sb[0:p_size, tap_idx : tap_idx + 1],
                        op1=nl.add,
                        operand1=acc[0:p_size, 0:t_size],
                    )

                c_sb = nl.ndarray(
                    (P_MAX, T_TILE_SIZE), dtype=nl.float32, buffer=nl.sbuf
                )
                nisa.dma_copy(
                    dst=c_sb[0:p_size, 0:t_size],
                    src=c[batch_idx, c0 : c0 + p_size, t0 : t0 + t_size],
                )
                y_sb = nl.ndarray((P_MAX, T_TILE_SIZE), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(
                    dst=y_sb[0:p_size, 0:t_size],
                    data1=c_sb[0:p_size, 0:t_size],
                    data2=acc[0:p_size, 0:t_size],
                    op=nl.multiply,
                )
                nisa.dma_copy(
                    dst=y[batch_idx, c0 : c0 + p_size, t0 : t0 + t_size],
                    src=y_sb[0:p_size, 0:t_size],
                )

    return y, bx


def short_conv_gated_torch_ref(
    b: torch.Tensor,
    c: torch.Tensor,
    x: torch.Tensor,
    prev_bx: torch.Tensor,
    conv_weight: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Torch reference for :func:`short_conv_gated`.

    The signature must match the kernel signature, and the return must be a dict
    keyed by output name. The reference rounds ``b * x`` to the dtype of ``x``
    before the convolution, the same as the kernel.

    Args:
        b: [B, C, T] input gate.
        c: [B, C, T] output gate.
        x: [B, C, T] convolution input.
        prev_bx: [B, C, K - 1] values of ``b * x`` before the first token.
        conv_weight: [C, K] depthwise taps.

    Returns:
        Dict with ``"y"`` and ``"bx"``, each [B, C, T] in the dtype of ``x``.

    Example:
        >>> import torch
        >>> b = c = x = torch.ones(1, 2, 4)
        >>> out = short_conv_gated_torch_ref(b, c, x, torch.zeros(1, 2, 2), torch.ones(2, 3))
        >>> out["y"][0, 0].tolist()
        [1.0, 2.0, 3.0, 3.0]
    """
    T = x.shape[-1]
    K = conv_weight.shape[1]
    bx = (b.float() * x.float()).to(x.dtype)
    ext = torch.cat([prev_bx.to(x.dtype), bx], dim=-1).float()
    w = conv_weight.float()
    fir = torch.zeros_like(bx, dtype=torch.float32)
    for tap_idx in range(K):
        fir = fir + w[None, :, tap_idx : tap_idx + 1] * ext[..., tap_idx : tap_idx + T]
    y = (c.float() * fir).to(x.dtype)
    return {"y": y, "bx": bx}
