# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Numerically stable Mamba-2 SSD scan NKI kernel (head-outer, chunked).

The structure follows ``nkilib.experimental.scan.ssd_head_outer``. Each core
keeps the state of one head in SBUF across the chunks. The math of the decay
is different:

- The nkilib kernel computes ``exp(-cs)`` as ``reciprocal(exp(cs))``. A large
  decay makes ``exp(cs)`` underflow to 0, so the kernel gives inf and NaN.
- This kernel computes the masked segment decay ``exp(cs_i - cs_j)`` for
  ``j <= i`` as one ``[Q, Q]`` matrix. It adds ``-1e30`` at ``j > i`` before
  the ``exp``, so each ``exp`` argument is ``<= 0`` and each value is ``<= 1``.
- It computes the decay to the chunk end as ``exp(cs_last - cs_j)`` with one
  activation. It does not multiply ``exp(cs_last)`` by ``exp(-cs_j)``.

This is the math of ``_ssd_scan_torch`` in ``mamba_ops.py`` of this package.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.experimental.scan.ssd_utils import (
    broadcast_scalar_to_column,
    compute_lnc_sharding,
    transpose_row_to_column,
)

# Partition limit for the chunk length and dstate.
P_MAX = 128
# PSUM free limit for headdim.
HEADDIM_MAX = 512
# Additive mask for j > i. exp(-1e30) is 0 in fp32.
MASK_NEG = -1.0e30


@nki.jit
def ssd_scan(
    x: nl.ndarray,
    dt: nl.ndarray,
    A: nl.ndarray,
    B: nl.ndarray,
    C: nl.ndarray,
    D: nl.ndarray,
    initial_state: nl.ndarray,
    causal_mask: nl.ndarray,
) -> tuple:
    """Run the chunked SSD scan for one group of B/C (``ngroups == 1``).

    Dimensions:
        batch: Batch size.
        nheads: Number of heads. The launch grid splits the heads.
        seqlen: Sequence length. It must be a multiple of Q.
        headdim: Head dimension, ``<= 512``.
        dstate: State dimension, ``<= 128``.
        Q: Chunk length (``causal_mask.shape[0]``), ``<= 128``.

    Args:
        x: ``[batch, nheads, seqlen, headdim]`` fp32 input.
        dt: ``[batch, nheads, seqlen]`` fp32 step after softplus.
        A: ``[nheads]`` fp32 negative decay rate.
        B: ``[batch, seqlen, dstate]`` fp32 input projection.
        C: ``[batch, seqlen, dstate]`` fp32 output projection.
        D: ``[nheads]`` fp32 skip weight.
        initial_state: ``[batch, nheads, dstate, headdim]`` fp32 state.
        causal_mask: ``[Q, Q]`` fp32 lower-triangular mask of ones.

    Returns:
        ``(y, final_state)``. ``y`` is ``[batch, nheads, seqlen, headdim]`` with
        the dtype of ``x``. ``final_state`` is fp32
        ``[batch, nheads, dstate, headdim]``.

    Pseudocode:
        for each batch, for each head of this core:
            state = initial_state[b, h]
            for each chunk (in sequence):
                cs = cumsum(dt * A)                          # [Q]
                L[j, i] = exp(cs_i - cs_j + (0 if j <= i else -1e30))
                y = (CB^T * L)^T @ (dt * x)                  # intra-chunk
                y += exp(cs) * (C @ state)                   # from the state
                y += D * x
                state = exp(cs_last) * state + B^T @ (exp(cs_last - cs) * dt * x)
    """
    batch, nheads, seqlen, headdim = x.shape
    dstate = B.shape[2]
    Q = causal_mask.shape[0]
    kernel_assert(Q <= P_MAX, f"Chunk length {Q} must be at most {P_MAX}")
    kernel_assert(dstate <= P_MAX, f"dstate {dstate} must be at most {P_MAX}")
    kernel_assert(
        headdim <= HEADDIM_MAX, f"headdim {headdim} must be at most {HEADDIM_MAX}"
    )
    kernel_assert(
        seqlen % Q == 0,
        f"Sequence length {seqlen} must be a multiple of the chunk length {Q}",
    )
    num_chunks = seqlen // Q

    A_2d = A.reshape((nheads, 1))
    D_2d = D.reshape((nheads, 1))
    dt_2d = dt.reshape((batch * nheads, seqlen))
    dt_flat = dt.reshape((batch * nheads * seqlen, 1))

    y = nl.ndarray(
        (batch, nheads, seqlen, headdim), dtype=x.dtype, buffer=nl.shared_hbm
    )
    final_state = nl.ndarray(
        (batch, nheads, dstate, headdim), dtype=nl.float32, buffer=nl.shared_hbm
    )

    heads_per_core, head_offset = compute_lnc_sharding(nheads)

    # Constants for all heads: the transposed mask and the additive mask.
    causal_sb = nl.ndarray((Q, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=causal_sb[0:Q, 0:Q], src=causal_mask[0:Q, 0:Q])
    triu_psum = nl.ndarray((Q, Q), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=triu_psum[0:Q, 0:Q], data=causal_sb[0:Q, 0:Q])
    # mask_bias[j, i] = 0 for j <= i, MASK_NEG for j > i.
    mask_bias = nl.ndarray((Q, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=mask_bias[0:Q, 0:Q],
        data=triu_psum[0:Q, 0:Q],
        op0=nl.subtract,
        operand0=1.0,
        op1=nl.multiply,
        operand1=-MASK_NEG,
    )
    ones_row = nl.ndarray((1, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    zero_scalar = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero_scalar, value=0.0)

    for batch_idx in range(batch):
        for local_head in range(heads_per_core):
            head_idx = head_offset + local_head
            dt_row_idx = batch_idx * nheads + head_idx

            A_h = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=A_h[0:1, 0:1], src=A_2d[head_idx : head_idx + 1, 0:1])
            D_h = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=D_h[0:1, 0:1], src=D_2d[head_idx : head_idx + 1, 0:1])
            D_col = broadcast_scalar_to_column(D_h, Q)

            state_sb = nl.ndarray((dstate, headdim), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=state_sb[0:dstate, 0:headdim],
                src=initial_state[batch_idx, head_idx, 0:dstate, 0:headdim],
            )

            for chunk_idx in range(num_chunks):
                chunk_start = chunk_idx * Q
                _ssd_chunk(
                    x,
                    dt_2d,
                    dt_flat,
                    B,
                    C,
                    y,
                    A_h,
                    D_col,
                    state_sb,
                    mask_bias,
                    ones_row,
                    zero_scalar,
                    batch_idx,
                    head_idx,
                    dt_row_idx,
                    chunk_start,
                    seqlen,
                    Q,
                    headdim,
                    dstate,
                )

            nisa.dma_copy(
                dst=final_state[batch_idx, head_idx, 0:dstate, 0:headdim],
                src=state_sb[0:dstate, 0:headdim],
            )

    return y, final_state


def _ssd_chunk(
    x,
    dt_2d,
    dt_flat,
    B,
    C,
    y,
    A_h,
    D_col,
    state_sb,
    mask_bias,
    ones_row,
    zero_scalar,
    batch_idx: int,
    head_idx: int,
    dt_row_idx: int,
    chunk_start: int,
    seqlen: int,
    Q: int,
    headdim: int,
    dstate: int,
):
    """Compute the output of one chunk of one head. Update ``state_sb`` in place."""
    # -- Load the chunk -------------------------------------------------------
    x_sb = nl.ndarray((Q, headdim), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=x_sb[0:Q, 0:headdim],
        src=x[batch_idx, head_idx, chunk_start : chunk_start + Q, 0:headdim],
    )
    dt_row = nl.ndarray((1, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=dt_row[0:1, 0:Q],
        src=dt_2d[dt_row_idx : dt_row_idx + 1, chunk_start : chunk_start + Q],
    )
    dt_flat_start = dt_row_idx * seqlen + chunk_start
    dt_col = nl.ndarray((Q, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=dt_col[0:Q, 0:1], src=dt_flat[dt_flat_start : dt_flat_start + Q, 0:1]
    )
    B_sb = nl.ndarray((Q, dstate), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=B_sb[0:Q, 0:dstate],
        src=B[batch_idx, chunk_start : chunk_start + Q, 0:dstate],
    )
    C_sb = nl.ndarray((Q, dstate), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=C_sb[0:Q, 0:dstate],
        src=C[batch_idx, chunk_start : chunk_start + Q, 0:dstate],
    )

    # -- Cumulative decay cs = cumsum(dt * A) ---------------------------------
    log_decay = nl.ndarray((1, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=log_decay[0:1, 0:Q],
        data=dt_row[0:1, 0:Q],
        op0=nl.multiply,
        operand0=A_h[0:1, 0:1],
    )
    cs_row = nl.ndarray((1, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(
        dst=cs_row[0:1, 0:Q],
        data0=ones_row[0:1, 0:Q],
        data1=log_decay[0:1, 0:Q],
        initial=zero_scalar[0:1, 0:1],
        op0=nl.multiply,
        op1=nl.add,
    )
    cs_col = transpose_row_to_column(cs_row, Q)  # [Q, 1]
    cs_last = cs_row[0:1, Q - 1 : Q]
    cs_last_q = broadcast_scalar_to_column(cs_last, Q)  # [Q, 1]

    # exp(cs_i) <= 1 and exp(cs_last) <= 1, because A < 0 and dt >= 0.
    exp_cs_col = nl.ndarray((Q, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=exp_cs_col[0:Q, 0:1], op=nl.exp, data=cs_col[0:Q, 0:1])
    exp_last = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=exp_last[0:1, 0:1], op=nl.exp, data=cs_last)
    exp_last_n = broadcast_scalar_to_column(exp_last, dstate)  # [dstate, 1]
    # decay_to_end[j] = exp(cs_last - cs_j) <= 1.
    decay_to_end = nl.ndarray((Q, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(
        dst=decay_to_end[0:Q, 0:1],
        op=nl.exp,
        data=cs_col[0:Q, 0:1],
        scale=-1.0,
        bias=cs_last_q[0:Q, 0:1],
    )

    # -- Masked segment decay L[j, i] = exp(cs_i - cs_j) for j <= i -----------
    # Broadcast cs along the partitions: cs_bcast[j, i] = cs_i.
    cs_bcast_psum = nl.ndarray((Q, Q), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(
        dst=cs_bcast_psum[0:Q, 0:Q],
        stationary=ones_row[0:1, 0:Q],
        moving=cs_row[0:1, 0:Q],
    )
    seg = nl.ndarray((Q, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=seg[0:Q, 0:Q],
        data=cs_bcast_psum[0:Q, 0:Q],
        op0=nl.subtract,
        operand0=cs_col[0:Q, 0:1],
    )
    # Apply the mask before the exp.
    nisa.tensor_tensor(
        dst=seg[0:Q, 0:Q], data1=seg[0:Q, 0:Q], data2=mask_bias[0:Q, 0:Q], op=nl.add
    )
    decay_t = nl.ndarray((Q, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=decay_t[0:Q, 0:Q], op=nl.exp, data=seg[0:Q, 0:Q])

    # -- CB^T[j, i] = B_j . C_i -----------------------------------------------
    C_T_psum = nl.ndarray((dstate, Q), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=C_T_psum[0:dstate, 0:Q], data=C_sb[0:Q, 0:dstate])
    C_T = nl.ndarray((dstate, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=C_T[0:dstate, 0:Q], src=C_T_psum[0:dstate, 0:Q])
    B_T_psum = nl.ndarray((dstate, Q), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=B_T_psum[0:dstate, 0:Q], data=B_sb[0:Q, 0:dstate])
    B_T = nl.ndarray((dstate, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=B_T[0:dstate, 0:Q], src=B_T_psum[0:dstate, 0:Q])
    cb_t_psum = nl.ndarray((Q, Q), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(
        dst=cb_t_psum[0:Q, 0:Q],
        stationary=B_T[0:dstate, 0:Q],
        moving=C_T[0:dstate, 0:Q],
    )
    m_t = nl.ndarray((Q, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=m_t[0:Q, 0:Q],
        data1=cb_t_psum[0:Q, 0:Q],
        data2=decay_t[0:Q, 0:Q],
        op=nl.multiply,
    )

    # -- Output ---------------------------------------------------------------
    dtx = nl.ndarray((Q, headdim), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=dtx[0:Q, 0:headdim],
        data=x_sb[0:Q, 0:headdim],
        op0=nl.multiply,
        operand0=dt_col[0:Q, 0:1],
    )

    y_intra_psum = nl.ndarray((Q, headdim), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(
        dst=y_intra_psum[0:Q, 0:headdim],
        stationary=m_t[0:Q, 0:Q],
        moving=dtx[0:Q, 0:headdim],
    )
    y_intra = nl.ndarray((Q, headdim), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y_intra[0:Q, 0:headdim], src=y_intra_psum[0:Q, 0:headdim])

    y_off_psum = nl.ndarray((Q, headdim), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(
        dst=y_off_psum[0:Q, 0:headdim],
        stationary=C_T[0:dstate, 0:Q],
        moving=state_sb[0:dstate, 0:headdim],
    )
    y_off = nl.ndarray((Q, headdim), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y_off[0:Q, 0:headdim], src=y_off_psum[0:Q, 0:headdim])

    # y = (y_intra + exp(cs) * y_off) + D * x
    y_sb = nl.ndarray((Q, headdim), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=y_sb[0:Q, 0:headdim],
        data=y_off[0:Q, 0:headdim],
        op0=nl.multiply,
        operand0=exp_cs_col[0:Q, 0:1],
        op1=nl.add,
        operand1=y_intra[0:Q, 0:headdim],
    )
    nisa.scalar_tensor_tensor(
        dst=y_sb[0:Q, 0:headdim],
        data=x_sb[0:Q, 0:headdim],
        op0=nl.multiply,
        operand0=D_col[0:Q, 0:1],
        op1=nl.add,
        operand1=y_sb[0:Q, 0:headdim],
    )
    y_out = nl.ndarray((Q, headdim), dtype=y.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y_out[0:Q, 0:headdim], src=y_sb[0:Q, 0:headdim])
    nisa.dma_copy(
        dst=y[batch_idx, head_idx, chunk_start : chunk_start + Q, 0:headdim],
        src=y_out[0:Q, 0:headdim],
    )

    # -- State update ---------------------------------------------------------
    # The output above reads the old state. Update the state after it.
    dtx_end = nl.ndarray((Q, headdim), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=dtx_end[0:Q, 0:headdim],
        data=dtx[0:Q, 0:headdim],
        op0=nl.multiply,
        operand0=decay_to_end[0:Q, 0:1],
    )
    chunk_state_psum = nl.ndarray((dstate, headdim), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(
        dst=chunk_state_psum[0:dstate, 0:headdim],
        stationary=B_sb[0:Q, 0:dstate],
        moving=dtx_end[0:Q, 0:headdim],
    )
    chunk_state = nl.ndarray((dstate, headdim), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(
        dst=chunk_state[0:dstate, 0:headdim], src=chunk_state_psum[0:dstate, 0:headdim]
    )
    nisa.scalar_tensor_tensor(
        dst=state_sb[0:dstate, 0:headdim],
        data=state_sb[0:dstate, 0:headdim],
        op0=nl.multiply,
        operand0=exp_last_n[0:dstate, 0:1],
        op1=nl.add,
        operand1=chunk_state[0:dstate, 0:headdim],
    )
