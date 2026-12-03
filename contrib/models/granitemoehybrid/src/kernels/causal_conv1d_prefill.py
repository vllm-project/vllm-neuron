# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Causal depthwise conv1d NKI kernel for the prefill of a Mamba-2 mixer.

The kernel computes, for each channel ``c`` and each output position ``t``::

    out[c, t] = bias[c] + sum_k weight[c, k] * x_ext[c, t + k]

``x_ext`` holds the ``K - 1`` previous inputs of the request, then the new
inputs. The kernel puts the channels on the partitions and the sequence on
the free dimension. Each tap is one vector instruction over a full tile. The
accumulation and the output are fp32.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil

# Partition tile height. Use a Python int for the SBUF tile shapes.
P_MAX = 128
# Free tile width of the output. This keeps the SBUF use small for a long
# prefill.
Q_TILE = 2048
# Largest number of taps. Mamba-2 uses 4.
K_MAX = 16


@nki.jit
def causal_conv1d_prefill(
    x_ext: nl.ndarray, weight: nl.ndarray, bias: nl.ndarray
) -> nl.ndarray:
    """Compute a depthwise conv with no padding and add the bias in fp32.

    Dimensions:
        C: Number of channels. The launch grid splits C into equal shards.
        W: Input width, ``K - 1 + T``.
        K: Number of taps.
        T: Output width, ``W - K + 1``.

    Args:
        x_ext: ``[C, W]`` input on HBM (bf16 or fp32).
        weight: ``[C, K]`` depthwise filter on HBM.
        bias: ``[C, 1]`` bias on HBM.

    Returns:
        ``[C, T]`` fp32 output on HBM.

    Notes:
        - C must be a multiple of the launch grid.
        - The tap order of the sum is ``k = 0 .. K - 1``. This is the order of
          the torch path in ``mamba_ops.py``.

    Pseudocode:
        for each channel tile of this shard:
            w, b = load(weight[tile]), load(bias[tile])
            for each output tile [q0, q0 + qs):
                x = load(x_ext[tile, q0 : q0 + qs + K - 1])
                acc = x[:, 0:qs] * w[:, 0] + b
                for k in 1 .. K - 1:
                    acc = x[:, k : k + qs] * w[:, k] + acc
                store(out[tile, q0 : q0 + qs], acc)
    """
    channels, width = x_ext.shape
    taps = weight.shape[1]
    kernel_assert(
        weight.shape[0] == channels, "weight must have one row for each channel"
    )
    kernel_assert(bias.shape[0] == channels, "bias must have one row for each channel")
    kernel_assert(
        taps <= K_MAX, f"The kernel supports a maximum of {K_MAX} taps, got {taps}"
    )
    kernel_assert(
        width >= taps, f"Input width {width} must be at least the tap count {taps}"
    )
    out_width = width - taps + 1

    n_prgs = nl.num_programs()
    prg_id = nl.program_id(axis=0)
    kernel_assert(
        channels % n_prgs == 0, f"Channels {channels} must divide by the grid {n_prgs}"
    )
    c_per_shard = channels // n_prgs
    c_base = prg_id * c_per_shard

    out = nl.ndarray((channels, out_width), dtype=nl.float32, buffer=nl.shared_hbm)

    num_c_tiles = div_ceil(c_per_shard, P_MAX)
    num_q_tiles = div_ceil(out_width, Q_TILE)

    for c_idx in nl.affine_range(num_c_tiles):
        c_start = c_base + c_idx * P_MAX
        c_size = min(P_MAX, c_per_shard - c_idx * P_MAX)

        w_raw = nl.ndarray((P_MAX, K_MAX), dtype=weight.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=w_raw[0:c_size, 0:taps], src=weight[c_start : c_start + c_size, 0:taps]
        )
        w_sb = nl.ndarray((P_MAX, K_MAX), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=w_sb[0:c_size, 0:taps], src=w_raw[0:c_size, 0:taps])

        b_raw = nl.ndarray((P_MAX, 1), dtype=bias.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=b_raw[0:c_size, 0:1], src=bias[c_start : c_start + c_size, 0:1]
        )
        b_sb = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=b_sb[0:c_size, 0:1], src=b_raw[0:c_size, 0:1])

        for q_idx in nl.affine_range(num_q_tiles):
            q_start = q_idx * Q_TILE
            q_size = min(Q_TILE, out_width - q_start)
            in_size = q_size + taps - 1

            x_raw = nl.ndarray(
                (P_MAX, Q_TILE + K_MAX - 1), dtype=x_ext.dtype, buffer=nl.sbuf
            )
            nisa.dma_copy(
                dst=x_raw[0:c_size, 0:in_size],
                src=x_ext[c_start : c_start + c_size, q_start : q_start + in_size],
            )
            x_sb = nl.ndarray(
                (P_MAX, Q_TILE + K_MAX - 1), dtype=nl.float32, buffer=nl.sbuf
            )
            nisa.tensor_copy(
                dst=x_sb[0:c_size, 0:in_size], src=x_raw[0:c_size, 0:in_size]
            )

            acc = nl.ndarray((P_MAX, Q_TILE), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=acc[0:c_size, 0:q_size],
                data=x_sb[0:c_size, 0:q_size],
                op0=nl.multiply,
                operand0=w_sb[0:c_size, 0:1],
                op1=nl.add,
                operand1=b_sb[0:c_size, 0:1],
            )
            for tap in nl.sequential_range(1, taps):
                nisa.scalar_tensor_tensor(
                    dst=acc[0:c_size, 0:q_size],
                    data=x_sb[0:c_size, nl.ds(tap, q_size)],
                    op0=nl.multiply,
                    operand0=w_sb[0:c_size, nl.ds(tap, 1)],
                    op1=nl.add,
                    operand1=acc[0:c_size, 0:q_size],
                )

            nisa.dma_copy(
                dst=out[c_start : c_start + c_size, q_start : q_start + q_size],
                src=acc[0:c_size, 0:q_size],
            )

    return out
