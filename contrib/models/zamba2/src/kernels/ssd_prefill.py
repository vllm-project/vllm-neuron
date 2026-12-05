# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Chunked SSD (Mamba-2) prefill scan NKI kernel.

The kernel computes the selective state space recurrence of one Mamba-2 mixer
for one sequence and one tensor-parallel rank::

    state_t = exp(dtA_t) * state_{t-1} + dt_t * B_t (outer) x_t
    y_t     = C_t . state_t + D * x_t

The kernel uses the SSD chunk form. Each chunk has 128 tokens, and the tokens
are on the partitions. The intra-chunk part is a masked matrix product. The
inter-chunk part carries the state from one chunk to the next chunk.

The kernel subtracts cumulative sums before it applies ``exp``, and it clamps
each exponent to a maximum of 0. Thus every ``exp`` value is in ``[0, 1]``.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)

# Tokens in one chunk. This is also the partition count of a token tile.
CHUNK = 128

# Maximum state size and head dimension. Both go on the partitions or in one
# PSUM bank.
MAX_STATE = 128
MAX_HEAD_DIM = 128


def ssd_prefill_impl(x, dt, dt_a, b_mat, b_t, c_t, d_bc, tri, init_state):
    """Run the chunked SSD scan. Call this body from a jit or trace entry.

    Dimensions:
        T: tokens, a multiple of ``CHUNK``.
        H: heads on this rank.
        P: head dimension.
        N: state size.

    Args:
        x: fp32 ``[T, H * P]`` conv output for the heads, head-major.
        dt: fp32 ``[T, H]`` step size after softplus and clamp. It is 0 for a
            pad token.
        dt_a: fp32 ``[T, H]`` value ``dt * A``. It is 0 for a pad token.
        b_mat: fp32 ``[T, N]`` input matrix B.
        b_t: fp32 ``[N, T]`` transpose of B.
        c_t: fp32 ``[N, T]`` transpose of the output matrix C.
        d_bc: fp32 ``[CHUNK, H]`` skip weight D, broadcast on the rows.
        tri: fp32 ``[CHUNK, CHUNK]`` mask. ``tri[k, t]`` is 1 for ``k <= t``.
        init_state: fp32 ``[H * N, P]`` state before the first token. Row
            ``h * N + n`` holds ``state[h, n, :]``.

    Returns:
        A tuple ``(y, final_state)``. ``y`` is fp32 ``[T, H * P]``.
        ``final_state`` is fp32 ``[H * N, P]``, in the layout of
        ``init_state``.
    """
    T, HP = x.shape
    _, H = dt.shape
    N, _ = b_t.shape
    P = HP // H

    kernel_assert(T % CHUNK == 0, f"T={T} must be a multiple of {CHUNK}.")
    kernel_assert(HP == H * P, f"x width {HP} must equal H * P.")
    kernel_assert(N <= MAX_STATE, f"N={N} must be at most {MAX_STATE}.")
    kernel_assert(P <= MAX_HEAD_DIM, f"P={P} must be at most {MAX_HEAD_DIM}.")
    kernel_assert(
        tuple(tri.shape) == (CHUNK, CHUNK), f"tri must be [{CHUNK}, {CHUNK}]."
    )

    y = nl.ndarray((T, HP), dtype=nl.float32, buffer=nl.shared_hbm)
    final_state = nl.ndarray((H * N, P), dtype=nl.float32, buffer=nl.shared_hbm)

    # Shard the heads across the logical cores. Each core reads all of B and C,
    # and it writes only the columns and the state of its heads.
    _, num_shards, shard_id = get_verified_program_sharding_info("ssd_prefill", (0, 1))
    heads_per_shard = div_ceil(H, num_shards)
    h_begin = min(H, shard_id * heads_per_shard)
    h_end = min(H, h_begin + heads_per_shard)
    num_chunks = T // CHUNK

    tri_sb = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tri_sb, src=tri[0:CHUNK, 0:CHUNK])
    ones_sb = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_sb, value=1.0)
    d_sb = nl.ndarray((CHUNK, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=d_sb, src=d_bc[0:CHUNK, 0:H])

    # The state of each head stays in SBUF for the full sequence. The layout is
    # [N, H * P], so the state of one head is a [N, P] matmul operand.
    state_sb = nl.ndarray((N, HP), dtype=nl.float32, buffer=nl.sbuf)
    for h in range(h_begin, h_end):
        nisa.dma_copy(
            dst=state_sb[0:N, h * P : (h + 1) * P],
            src=init_state[h * N : (h + 1) * N, 0:P],
        )

    for c in nl.sequential_range(num_chunks):
        t0 = c * CHUNK

        x_sb = nl.ndarray((CHUNK, HP), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=x[nl.ds(t0, CHUNK), 0:HP])
        dt_sb = nl.ndarray((CHUNK, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dt_sb, src=dt[nl.ds(t0, CHUNK), 0:H])
        dta_sb = nl.ndarray((CHUNK, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dta_sb, src=dt_a[nl.ds(t0, CHUNK), 0:H])
        b_sb = nl.ndarray((CHUNK, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_sb, src=b_mat[nl.ds(t0, CHUNK), 0:N])
        bt_sb = nl.ndarray((N, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=bt_sb, src=b_t[0:N, nl.ds(t0, CHUNK)])
        ct_sb = nl.ndarray((N, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ct_sb, src=c_t[0:N, nl.ds(t0, CHUNK)])

        # G^T[s, t] = B_s . C_t. Keep only the causal part (s <= t).
        gt_ps = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=gt_ps, stationary=bt_sb, moving=ct_sb)
        gtri_sb = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gtri_sb, data1=gt_ps, data2=tri_sb, op=nl.multiply)

        # cs[s, h] is the inclusive cumulative sum of dtA in the chunk.
        cs_ps = nl.ndarray((CHUNK, H), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=cs_ps, stationary=tri_sb, moving=dta_sb)
        cs_sb = nl.ndarray((CHUNK, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cs_sb, src=cs_ps)
        exp_cs_sb = nl.ndarray((CHUNK, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=exp_cs_sb, op=nl.exp, data=cs_sb)

        y_sb = nl.ndarray((CHUNK, HP), dtype=nl.float32, buffer=nl.sbuf)

        for h in range(h_begin, h_end):
            p0 = h * P

            # Put dtA[k, h] on every column of row k. The product with tri then
            # gives cs[t, h] on every row s: r[s, t] = cs[t, h].
            abc_sb = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=abc_sb,
                data=ones_sb,
                op0=nl.multiply,
                operand0=dta_sb[0:CHUNK, h : h + 1],
            )
            r_ps = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=r_ps, stationary=abc_sb, moving=tri_sb)

            # decay[s, t] = exp(min(cs[t] - cs[s], 0)). The clamp keeps the
            # non-causal part finite. The tri mask in gtri removes that part.
            diff_sb = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=diff_sb,
                data=r_ps,
                op0=nl.subtract,
                operand0=cs_sb[0:CHUNK, h : h + 1],
                op1=nl.minimum,
                operand1=0.0,
            )
            decay_sb = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=decay_sb, op=nl.exp, data=diff_sb)
            mt_sb = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=mt_sb, data1=gtri_sb, data2=decay_sb, op=nl.multiply)

            # xdt[s, p] = dt[s, h] * x[s, h, p].
            xdt_sb = nl.ndarray((CHUNK, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=xdt_sb,
                data=x_sb[0:CHUNK, p0 : p0 + P],
                op0=nl.multiply,
                operand0=dt_sb[0:CHUNK, h : h + 1],
            )

            # Intra-chunk output: y_intra[t, p] = sum_s M^T[s, t] * xdt[s, p].
            yin_ps = nl.ndarray((CHUNK, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=yin_ps, stationary=mt_sb, moving=xdt_sb)
            yin_sb = nl.ndarray((CHUNK, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=yin_sb, src=yin_ps)

            # Inter-chunk output: C_t . state, scaled by exp(cs[t]).
            inter_ps = nl.ndarray((CHUNK, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(
                dst=inter_ps, stationary=ct_sb, moving=state_sb[0:N, p0 : p0 + P]
            )
            ysum_sb = nl.ndarray((CHUNK, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=ysum_sb,
                data=inter_ps,
                op0=nl.multiply,
                operand0=exp_cs_sb[0:CHUNK, h : h + 1],
                op1=nl.add,
                operand1=yin_sb,
            )
            # Skip term: y += D[h] * x.
            nisa.scalar_tensor_tensor(
                dst=y_sb[0:CHUNK, p0 : p0 + P],
                data=x_sb[0:CHUNK, p0 : p0 + P],
                op0=nl.multiply,
                operand0=d_sb[0:CHUNK, h : h + 1],
                op1=nl.add,
                operand1=ysum_sb,
            )

            # State update. decay[s, CHUNK - 1] = exp(cs[last] - cs[s]).
            bw_sb = nl.ndarray((CHUNK, N), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=bw_sb,
                data=b_sb,
                op0=nl.multiply,
                operand0=decay_sb[0:CHUNK, CHUNK - 1 : CHUNK],
            )
            upd_ps = nl.ndarray((N, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=upd_ps, stationary=bw_sb, moving=xdt_sb)
            # Every row of r holds cs[last] in the last column.
            chunk_decay_sb = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(
                dst=chunk_decay_sb, op=nl.exp, data=r_ps[0:N, CHUNK - 1 : CHUNK]
            )
            nisa.scalar_tensor_tensor(
                dst=state_sb[0:N, p0 : p0 + P],
                data=state_sb[0:N, p0 : p0 + P],
                op0=nl.multiply,
                operand0=chunk_decay_sb,
                op1=nl.add,
                operand1=upd_ps,
            )

            nisa.dma_copy(
                dst=y[nl.ds(t0, CHUNK), p0 : p0 + P],
                src=y_sb[0:CHUNK, p0 : p0 + P],
            )

    for h in range(h_begin, h_end):
        nisa.dma_copy(
            dst=final_state[h * N : (h + 1) * N, 0:P],
            src=state_sb[0:N, h * P : (h + 1) * P],
        )

    return y, final_state


@nki.jit
def ssd_prefill(x, dt, dt_a, b_mat, b_t, c_t, d_bc, tri, init_state):
    """Run the chunked SSD prefill scan for one sequence.

    See :func:`ssd_prefill_impl` for the dimensions and the arguments.

    Returns:
        A tuple ``(y, final_state)``.

    Pseudocode:
        for each chunk c of 128 tokens:
            G = B_c @ C_c^T masked to s <= t
            cs = cumsum(dtA_c)
            for each head h:
                M = G * exp(min(cs[t] - cs[s], 0))
                y_c = M^T @ (dt * x) + exp(cs) * (C_c @ state) + D * x
                state = exp(cs[last]) * state + (B * exp(cs[last] - cs))^T @ (dt * x)
    """
    return ssd_prefill_impl(x, dt, dt_a, b_mat, b_t, c_t, d_bc, tri, init_state)
