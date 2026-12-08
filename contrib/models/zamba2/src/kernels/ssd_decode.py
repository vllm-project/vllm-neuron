# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Selective state update NKI kernel for Mamba-2 decode.

The kernel does one recurrence step for each decode sequence of one
tensor-parallel rank::

    state = exp(dtA) * state + dt * B (outer) x
    y     = C . state + D * x

The sequences are on the partitions. The state of one sequence and one head is
a ``[N, P]`` block in the free dimension, so each DMA moves a contiguous row.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)

# Sequences in one partition tile.
P_MAX = 128


def ssd_decode_impl(state, x, dt, dt_a, b_mat, c_mat, d_bc):
    """Run one selective state update. Call this body from a jit or trace entry.

    Dimensions:
        B: decode sequences, any size. The kernel tiles B by ``P_MAX``.
        H: heads on this rank.
        P: head dimension.
        N: state size.

    Args:
        state: ``[B, H * N * P]`` state before the step, in the cache dtype.
            Column ``(h * N + n) * P + p`` holds ``state[h, n, p]``.
        x: fp32 ``[B, H * P]`` conv output for the heads, head-major.
        dt: fp32 ``[B, H]`` step size after softplus.
        dt_a: fp32 ``[B, H]`` value ``dt * A``.
        b_mat: fp32 ``[B, N]`` input matrix B.
        c_mat: fp32 ``[B, N]`` output matrix C.
        d_bc: fp32 ``[P_MAX, H]`` skip weight D, broadcast on the rows.

    Returns:
        A tuple ``(y, new_state)``. ``y`` is fp32 ``[B, H * P]``. ``new_state``
        has the shape and the dtype of ``state``.
    """
    batch, HNP = state.shape
    _, H = dt.shape
    _, N = b_mat.shape
    _, HP = x.shape
    P = HP // H

    kernel_assert(HP == H * P, f"x width {HP} must equal H * P.")
    kernel_assert(HNP == H * N * P, f"state width {HNP} must equal H * N * P.")

    y = nl.ndarray((batch, HP), dtype=nl.float32, buffer=nl.shared_hbm)
    new_state = nl.ndarray((batch, HNP), dtype=state.dtype, buffer=nl.shared_hbm)

    # Shard the heads across the logical cores.
    _, num_shards, shard_id = get_verified_program_sharding_info("ssd_decode", (0, 1))
    heads_per_shard = div_ceil(H, num_shards)
    h_begin = min(H, shard_id * heads_per_shard)
    h_end = min(H, h_begin + heads_per_shard)
    NP = N * P

    d_sb = nl.ndarray((P_MAX, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=d_sb, src=d_bc[0:P_MAX, 0:H])

    for b0 in range(0, batch, P_MAX):
        bs = min(P_MAX, batch - b0)

        x_sb = nl.ndarray((P_MAX, HP), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb[0:bs, 0:HP], src=x[b0 : b0 + bs, 0:HP])
        dt_sb = nl.ndarray((P_MAX, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dt_sb[0:bs, 0:H], src=dt[b0 : b0 + bs, 0:H])
        dta_sb = nl.ndarray((P_MAX, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dta_sb[0:bs, 0:H], src=dt_a[b0 : b0 + bs, 0:H])
        b_sb = nl.ndarray((P_MAX, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_sb[0:bs, 0:N], src=b_mat[b0 : b0 + bs, 0:N])
        c_sb = nl.ndarray((P_MAX, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=c_sb[0:bs, 0:N], src=c_mat[b0 : b0 + bs, 0:N])

        da_sb = nl.ndarray((P_MAX, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=da_sb[0:bs, 0:H], op=nl.exp, data=dta_sb[0:bs, 0:H])

        for h in range(h_begin, h_end):
            p0 = h * P
            s0 = h * NP

            st_in = nl.ndarray((P_MAX, NP), dtype=state.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=st_in[0:bs, 0:NP], src=state[b0 : b0 + bs, s0 : s0 + NP])

            # Decay the old state in fp32.
            st_sb = nl.ndarray((P_MAX, NP), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=st_sb[0:bs, 0:NP],
                data=st_in[0:bs, 0:NP],
                op0=nl.multiply,
                operand0=da_sb[0:bs, h : h + 1],
            )

            xdt_sb = nl.ndarray((P_MAX, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=xdt_sb[0:bs, 0:P],
                data=x_sb[0:bs, p0 : p0 + P],
                op0=nl.multiply,
                operand0=dt_sb[0:bs, h : h + 1],
            )

            # Skip term first: y = D[h] * x.
            y_sb = nl.ndarray((P_MAX, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=y_sb[0:bs, 0:P],
                data=x_sb[0:bs, p0 : p0 + P],
                op0=nl.multiply,
                operand0=d_sb[0:bs, h : h + 1],
            )

            for n in range(N):
                n0 = n * P
                # state[n, :] += B[n] * xdt.
                nisa.scalar_tensor_tensor(
                    dst=st_sb[0:bs, n0 : n0 + P],
                    data=xdt_sb[0:bs, 0:P],
                    op0=nl.multiply,
                    operand0=b_sb[0:bs, n : n + 1],
                    op1=nl.add,
                    operand1=st_sb[0:bs, n0 : n0 + P],
                )
                # y += C[n] * state[n, :].
                nisa.scalar_tensor_tensor(
                    dst=y_sb[0:bs, 0:P],
                    data=st_sb[0:bs, n0 : n0 + P],
                    op0=nl.multiply,
                    operand0=c_sb[0:bs, n : n + 1],
                    op1=nl.add,
                    operand1=y_sb[0:bs, 0:P],
                )

            st_out = nl.ndarray((P_MAX, NP), dtype=state.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=st_out[0:bs, 0:NP], src=st_sb[0:bs, 0:NP])
            nisa.dma_copy(
                dst=new_state[b0 : b0 + bs, s0 : s0 + NP], src=st_out[0:bs, 0:NP]
            )
            nisa.dma_copy(dst=y[b0 : b0 + bs, p0 : p0 + P], src=y_sb[0:bs, 0:P])

    return y, new_state


@nki.jit
def ssd_decode(state, x, dt, dt_a, b_mat, c_mat, d_bc):
    """Run one Mamba-2 selective state update for each decode sequence.

    See :func:`ssd_decode_impl` for the dimensions and the arguments.

    Returns:
        A tuple ``(y, new_state)``.

    Pseudocode:
        for each sequence b and head h:
            s = exp(dtA[b, h]) * state[b, h]
            s += B[b] (outer) (dt[b, h] * x[b, h])
            y[b, h] = C[b] @ s + D[h] * x[b, h]
            new_state[b, h] = s
    """
    return ssd_decode_impl(state, x, dt, dt_a, b_mat, c_mat, d_bc)
