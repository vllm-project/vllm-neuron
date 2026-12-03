# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Causal depthwise conv1d with bias and SiLU NKI kernels for Mamba-2.

Each channel has its own ``K``-tap filter::

    out[c, t] = silu(bias[c] + sum_k weight[c, k] * xpad[c, t + k])

``xpad`` holds the ``K - 1`` tokens before the first output token, followed by
the tokens of the sequence. The channels are on the partitions, and the
tokens are in the free dimension.

The prefill kernel reads one padded sequence. The decode kernel reads one
window of ``K`` tokens for each decode sequence.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)

# Channels in one partition tile.
P_MAX = 128

# Tokens in one free-dimension tile.
F_TILE = 512

# Maximum filter width.
MAX_TAPS = 8


def _channel_tiles(channels: int, kernel_name: str):
    """Return the channel tile starts of this logical core."""
    _, num_shards, shard_id = get_verified_program_sharding_info(kernel_name, (0, 1))
    num_tiles = div_ceil(channels, P_MAX)
    tiles_per_shard = div_ceil(num_tiles, num_shards)
    first = min(num_tiles, shard_id * tiles_per_shard)
    last = min(num_tiles, first + tiles_per_shard)
    return [tile * P_MAX for tile in range(first, last)]


def _load_filter(weight, bias, c0, cs, taps):
    w_sb = nl.ndarray((P_MAX, taps), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb[0:cs, 0:taps], src=weight[c0 : c0 + cs, 0:taps])
    b_sb = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_sb[0:cs, 0:1], src=bias[c0 : c0 + cs, 0:1])
    return w_sb, b_sb


def causal_conv1d_prefill_impl(xpad, weight, bias):
    """Run the prefill conv. Call this body from a jit or trace entry.

    Dimensions:
        C: channels on this rank.
        T: output tokens.
        K: filter taps.

    Args:
        xpad: ``[C, T + K - 1]`` input. The first ``K - 1`` columns are the
            conv state, and the last ``T`` columns are the sequence tokens.
        weight: fp32 ``[C, K]`` filter. Tap ``K - 1`` multiplies the newest token.
        bias: fp32 ``[C, 1]`` bias.

    Returns:
        ``[C, T]`` output with the dtype of ``xpad``.
    """
    C, TK = xpad.shape
    _, K = weight.shape
    T = TK - (K - 1)
    kernel_assert(K <= MAX_TAPS, f"K={K} must be at most {MAX_TAPS}.")
    kernel_assert(T >= 1, f"xpad width {TK} must be larger than K - 1.")

    out = nl.ndarray((C, T), dtype=xpad.dtype, buffer=nl.shared_hbm)

    for c0 in _channel_tiles(C, "causal_conv1d_prefill"):
        cs = min(P_MAX, C - c0)
        w_sb, b_sb = _load_filter(weight, bias, c0, cs, K)

        for t0 in range(0, T, F_TILE):
            fs = min(F_TILE, T - t0)
            win = nl.ndarray(
                (P_MAX, F_TILE + MAX_TAPS), dtype=xpad.dtype, buffer=nl.sbuf
            )
            nisa.dma_copy(
                dst=win[0:cs, 0 : fs + K - 1],
                src=xpad[c0 : c0 + cs, t0 : t0 + fs + K - 1],
            )

            acc = nl.ndarray((P_MAX, F_TILE), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=acc[0:cs, 0:fs],
                data=win[0:cs, 0:fs],
                op0=nl.multiply,
                operand0=w_sb[0:cs, 0:1],
            )
            for k in range(1, K):
                nisa.scalar_tensor_tensor(
                    dst=acc[0:cs, 0:fs],
                    data=win[0:cs, k : k + fs],
                    op0=nl.multiply,
                    operand0=w_sb[0:cs, k : k + 1],
                    op1=nl.add,
                    operand1=acc[0:cs, 0:fs],
                )

            res = nl.ndarray((P_MAX, F_TILE), dtype=xpad.dtype, buffer=nl.sbuf)
            nisa.activation(
                dst=res[0:cs, 0:fs],
                op=nl.silu,
                data=acc[0:cs, 0:fs],
                bias=b_sb[0:cs, 0:1],
            )
            nisa.dma_copy(dst=out[c0 : c0 + cs, t0 : t0 + fs], src=res[0:cs, 0:fs])

    return out


def causal_conv1d_decode_impl(window, weight, bias):
    """Run the decode conv. Call this body from a jit or trace entry.

    Dimensions:
        K: filter taps.
        C: channels on this rank.
        B: decode sequences.

    Args:
        window: ``[K, C, B]`` input. Row ``k`` holds token ``k`` of the window.
            Row ``K - 1`` holds the new token.
        weight: fp32 ``[C, K]`` filter.
        bias: fp32 ``[C, 1]`` bias.

    Returns:
        ``[C, B]`` output with the dtype of ``window``.
    """
    K, C, batch = window.shape
    kernel_assert(K == weight.shape[1], "window rows must equal the filter taps.")
    kernel_assert(K <= MAX_TAPS, f"K={K} must be at most {MAX_TAPS}.")

    out = nl.ndarray((C, batch), dtype=window.dtype, buffer=nl.shared_hbm)

    for c0 in _channel_tiles(C, "causal_conv1d_decode"):
        cs = min(P_MAX, C - c0)
        w_sb, b_sb = _load_filter(weight, bias, c0, cs, K)

        for t0 in range(0, batch, F_TILE):
            fs = min(F_TILE, batch - t0)
            acc = nl.ndarray((P_MAX, F_TILE), dtype=nl.float32, buffer=nl.sbuf)
            for k in range(K):
                tap = nl.ndarray((P_MAX, F_TILE), dtype=window.dtype, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=tap[0:cs, 0:fs], src=window[k, c0 : c0 + cs, t0 : t0 + fs]
                )
                if k == 0:
                    nisa.tensor_scalar(
                        dst=acc[0:cs, 0:fs],
                        data=tap[0:cs, 0:fs],
                        op0=nl.multiply,
                        operand0=w_sb[0:cs, 0:1],
                    )
                else:
                    nisa.scalar_tensor_tensor(
                        dst=acc[0:cs, 0:fs],
                        data=tap[0:cs, 0:fs],
                        op0=nl.multiply,
                        operand0=w_sb[0:cs, k : k + 1],
                        op1=nl.add,
                        operand1=acc[0:cs, 0:fs],
                    )

            res = nl.ndarray((P_MAX, F_TILE), dtype=window.dtype, buffer=nl.sbuf)
            nisa.activation(
                dst=res[0:cs, 0:fs],
                op=nl.silu,
                data=acc[0:cs, 0:fs],
                bias=b_sb[0:cs, 0:1],
            )
            nisa.dma_copy(dst=out[c0 : c0 + cs, t0 : t0 + fs], src=res[0:cs, 0:fs])

    return out


@nki.jit
def causal_conv1d_prefill(xpad, weight, bias):
    """Run the causal depthwise conv1d with bias and SiLU for one sequence.

    See :func:`causal_conv1d_prefill_impl` for the arguments.

    Returns:
        ``[C, T]`` output.

    Pseudocode:
        for each channel tile and token tile:
            acc = sum_k weight[:, k] * xpad[:, t + k]
            out = silu(acc + bias)
    """
    return causal_conv1d_prefill_impl(xpad, weight, bias)


@nki.jit
def causal_conv1d_decode(window, weight, bias):
    """Run the causal depthwise conv1d with bias and SiLU for decode windows.

    See :func:`causal_conv1d_decode_impl` for the arguments.

    Returns:
        ``[C, B]`` output.

    Pseudocode:
        for each channel tile:
            acc = sum_k weight[:, k] * window[k]
            out = silu(acc + bias)
    """
    return causal_conv1d_decode_impl(window, weight, bias)
