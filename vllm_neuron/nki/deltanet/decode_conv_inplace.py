# SPDX-License-Identifier: Apache-2.0
"""DeltaNet decode step with the causal conv, for the whole batch in one call, with the states updated in place.

This kernel does the work of decode_inplace.py and also the work that the model did before that kernel:

- The causal conv (kernel width KC) of the new q, k and v columns of each row over the conv window of the row,
  then the SiLU. The kernel reads the conv window rows of the batch from the conv state buffer by slot index, and
  writes the new windows back to the same rows.
- The split of q, k and v, and the GQA repeat of q and k to the v-heads.
- The broadcast of A_log and dt_bias to the rows.
- The a and b projections of the layer input (Hv columns each). In the graph of the model, each of these 2 small
  matmuls takes more time than the qkv matmul. In the kernel, they are 40 small matmuls (hidden 5120) into one PSUM
  tile.

The inputs are the qkv and z projections of each row, the layer input of each row, and the a and b weights. The
math after the conv is the math of decode_inplace.py.

Layouts. One DMA reads the qkv projections of the rows of a tile, one row on each partition (the same for z). A DMA
puts only one HBM dimension on the partitions, so matmuls with 0/1 selection matrices (bf16, exact) move the values
to the other layouts:

- The conv: (row, 128-channel block) pairs on the partitions. A DMA reads the conv window of a row in contiguous runs.
- The recurrence: (row, v-head) pairs on the partitions, as in decode_inplace.py. The selection of q and k also does
  the GQA repeat.

The rounding follows the torch path of the model: a and b, the conv output and the SiLU output are rounded to bf16.
The products of the conv are float32 (the torch path rounds each product to bf16 first). The sums of the a and b
projections are float32, in a different order than the matmuls of the graph.

Every NKI range is fully unrolled. The persistent NKI cache key hashes the source of the kernel function only, so this
file has no helper functions.
"""

import nki
import nki.isa as nisa
import nki.language as nl

P_MAX = 128
DIM = 128
L2_EPS_SQUARED = 1.0e-12
QUERY_SCALE = DIM**-0.5


@nki.jit
def deltanet_decode_conv_inplace(
    qkv: nl.ndarray,  # (B, C) qkv projection of each row (the conv input)
    z: nl.ndarray,  # (B, Hv * V) z projection of each row (the output gate)
    hidden: nl.ndarray,  # (B, H) layer input of each row, H a multiple of 128
    a_w: nl.ndarray,  # (H, Hv) a projection weight
    b_w: nl.ndarray,  # (H, Hv) b projection weight
    conv_buf: nl.ndarray,  # (N, C, KC - 1) conv window buffer, updated in place at the rows slot[b]
    conv_w: nl.ndarray,  # (C, 1, KC) depthwise conv weight
    a_log: nl.ndarray,  # (Hv,) float32
    dt_bias: nl.ndarray,  # (Hv,) float32
    norm_weight: nl.ndarray,  # (1, V) gated-norm weight
    state_buf: nl.ndarray,  # (N, Hv, K, V) state buffer, updated in place at the rows slot[b]
    slot: nl.ndarray,  # (B, 1) int32 state row of each batch row
    num_k_heads=2,
    norm_eps=1e-6,
    revision=6,
):
    """One DeltaNet decode step with the conv for B rows. Returns (out (B * Hv, V), conv_buf, state_buf).

    Program p of the grid owns batch rows [p * B / n, (p + 1) * B / n). Row r of out is batch r // Hv, v-head
    r % Hv. out is after the gated norm, in the dtype of qkv.
    """
    Hv = state_buf.shape[1]
    K = state_buf.shape[2]
    V = state_buf.shape[3]
    B = slot.shape[0]
    C = conv_buf.shape[1]
    H = hidden.shape[1]
    J = (
        H // P_MAX
    )  # hidden index k = p * J + j: partition p, step j of the a and b matmuls
    KC1 = conv_buf.shape[2]
    KC = KC1 + 1
    Hk = num_k_heads
    R = Hv // Hk
    NB = C // DIM  # 128-channel blocks of a row: Hk q blocks, Hk k blocks, Hv v blocks
    assert K == DIM and V == DIM, "The conv decode kernel needs head_dim 128"
    assert NB * DIM == C and NB == 2 * Hk + Hv, (
        "The conv channels must be the q, k and v heads of 128"
    )
    assert R * Hk == Hv, "The v-heads must be a multiple of the k-heads"
    assert conv_w.shape[0] == C and conv_w.shape[2] == KC, (
        "The conv weight must be (C, 1, KC)"
    )
    assert qkv.shape[0] == B and qkv.shape[1] == C, "qkv must be (B, C)"
    assert z.shape[0] == B and z.shape[1] == Hv * V, "z must be (B, Hv * V)"
    assert hidden.shape[0] == B and J * P_MAX == H, (
        "hidden must be (B, H), H a multiple of 128"
    )
    assert a_w.shape[0] == H and a_w.shape[1] == Hv, "a_w must be (H, Hv)"
    assert b_w.shape[0] == H and b_w.shape[1] == Hv, "b_w must be (H, Hv)"
    n_prog = nl.num_programs(axes=0)
    pid = nl.program_id(axis=0)
    rows = B // n_prog
    assert rows * n_prog == B, (
        "The conv decode kernel needs B to be a multiple of the grid"
    )
    assert Hv <= P_MAX and NB <= P_MAX, "The conv decode kernel needs at most 128 heads"
    b0 = pid * rows
    max_tile_rows = min(P_MAX // Hv, P_MAX // NB)
    n_tiles = (rows + max_tile_rows - 1) // max_tile_rows
    tile_rows = (rows + n_tiles - 1) // n_tiles
    p_max = tile_rows * Hv
    pc_max = tile_rows * NB

    out = nl.ndarray((B * Hv, V), dtype=qkv.dtype, buffer=nl.shared_hbm)

    # The state rows of the program: one indirect DMA for each batch row. k on the
    # partitions, (head, v) on the free axis.
    slot_sb = nl.ndarray((1, rows), dtype=nl.int32, buffer=nl.sbuf)
    # The first DMAs of the kernel need the slots. Put this DMA on the queue of the
    # Sync engine, which is free at the start. On the queue of the Scalar engine it
    # waits for the first activations of the kernel.
    nisa.dma_copy(
        dst=slot_sb,
        src=slot.ap(pattern=[[1, 1], [1, rows]], offset=b0),
        dge_mode=nisa.dge_mode.hwdge,
        engine=nisa.engine.sync,
    )
    row_pat = [[V, K], [K * V, Hv], [1, V]]
    s_rows = []
    for r in nl.static_range(rows):
        s = nl.ndarray((K, Hv * V), dtype=state_buf.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=s,
            src=state_buf.ap(
                pattern=row_pat,
                offset=0,
                scalar_offset=slot_sb.ap(pattern=[[rows, 1], [1, 1]], offset=r),
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        s_rows.append(s)

    # The hi / lo rows of a tile on their way to the contraction rows (see hl below).
    scratch = nl.ndarray((p_max, 6 * K), dtype=nl.bfloat16, buffer=nl.hbm)
    # diag_f[p, q] = q - p. The diagonal of a tile is (diag_f == 0). The kernel makes
    # it, so the graph has no identity matrix input.
    diag_f = nl.ndarray((p_max, p_max), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=diag_f, pattern=[[1, p_max]], offset=0, channel_multiplier=-1)
    consts = nl.ndarray(
        (p_max, 2), dtype=nl.float32, buffer=nl.sbuf
    )  # L2 eps^2, norm eps
    nisa.memset(
        dst=consts[0:p_max, 0:1], value=L2_EPS_SQUARED, engine=nisa.vector_engine
    )
    nisa.memset(dst=consts[0:p_max, 1:2], value=norm_eps, engine=nisa.vector_engine)
    ones = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=nisa.vector_engine)
    w_rows = nl.ndarray((p_max, V), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=w_rows, src=norm_weight.ap(pattern=[[0, p_max], [1, V]], offset=0)
    )

    # 0/1 selection matrices. A matmul with one of them moves values between partitions. Each output
    # element gets one input element and zeros, so the move is exact. Each matrix is (value == 0) of
    # an iota.
    # sel_x[r, b * pc_max + i] = (i == r * NB + b): block b of row r to the (row, block) pair i.
    sel_f = nl.ndarray((tile_rows, NB * pc_max), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(
        dst=sel_f, pattern=[[-1, NB], [1, pc_max]], offset=0, channel_multiplier=-NB
    )
    sel_x = nl.ndarray((tile_rows, NB * pc_max), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=sel_x, data=sel_f, op0=nl.equal, operand0=0.0, engine=nisa.vector_engine
    )
    # sel_z[r, h * p_max + p] = (p == r * Hv + h): head h of row r to the (row, v-head) pair p.
    sel_zf = nl.ndarray((tile_rows, Hv * p_max), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(
        dst=sel_zf, pattern=[[-1, Hv], [1, p_max]], offset=0, channel_multiplier=-Hv
    )
    sel_z = nl.ndarray((tile_rows, Hv * p_max), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=sel_z, data=sel_zf, op0=nl.equal, operand0=0.0, engine=nisa.vector_engine
    )
    # sel_cw[b, i] = (i % NB == b) and sel_h[h, p] = (p % Hv == h): the sum over the rows r of
    # (i == r * NB + b), and of (p == r * Hv + h).
    rep_f = nl.ndarray((NB, pc_max, tile_rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(
        dst=rep_f,
        pattern=[[1, pc_max], [-NB, tile_rows]],
        offset=0,
        channel_multiplier=-1,
    )
    rep_eq = nl.ndarray((NB, pc_max, tile_rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=rep_eq, data=rep_f, op0=nl.equal, operand0=0.0, engine=nisa.vector_engine
    )
    sel_cw = nl.ndarray((NB, pc_max), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=sel_cw, op=nl.add, data=rep_eq, axis=2)
    reph_f = nl.ndarray((Hv, p_max, tile_rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(
        dst=reph_f,
        pattern=[[1, p_max], [-Hv, tile_rows]],
        offset=0,
        channel_multiplier=-1,
    )
    reph_eq = nl.ndarray((Hv, p_max, tile_rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=reph_eq, data=reph_f, op0=nl.equal, operand0=0.0, engine=nisa.vector_engine
    )
    sel_h = nl.ndarray((Hv, p_max), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=sel_h, op=nl.add, data=reph_eq, axis=2)
    # q: i = row * NB + v-head // R, k: i = row * NB + Hk + v-head // R, v: i = row * NB + 2 Hk + v-head.
    sel_qf = nl.ndarray((pc_max, p_max), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(
        dst=sel_qf,
        pattern=[[-NB, tile_rows], [-1, Hk], [0, R]],
        offset=0,
        channel_multiplier=1,
    )
    sel_q = nl.ndarray((pc_max, p_max), dtype=nl.bfloat16, buffer=nl.sbuf)
    sel_k = nl.ndarray((pc_max, p_max), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=sel_q, data=sel_qf, op0=nl.equal, operand0=0.0, engine=nisa.vector_engine
    )
    nisa.tensor_scalar(
        dst=sel_k,
        data=sel_qf,
        op0=nl.equal,
        operand0=float(Hk),
        engine=nisa.vector_engine,
    )
    sel_vf = nl.ndarray((pc_max, p_max), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(
        dst=sel_vf,
        pattern=[[-NB, tile_rows], [-1, Hv]],
        offset=-2 * Hk,
        channel_multiplier=1,
    )
    sel_v = nl.ndarray((pc_max, p_max), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=sel_v, data=sel_vf, op0=nl.equal, operand0=0.0, engine=nisa.vector_engine
    )

    # A_log and dt_bias of the v-head of each pair: pair p = (row p // Hv, v-head p % Hv).
    hc = nl.ndarray((Hv, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=hc[0:Hv, 0:1], src=a_log.ap(pattern=[[1, Hv], [1, 1]], offset=0))
    nisa.dma_copy(
        dst=hc[0:Hv, 1:2], src=dt_bias.ap(pattern=[[1, Hv], [1, 1]], offset=0)
    )
    hc_ps = nl.ndarray((p_max, 2), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(
        dst=hc_ps[0:p_max, 0:2],
        stationary=sel_h[0:Hv, 0:p_max],
        moving=hc[0:Hv, 0:2],
        accumulate=False,
    )
    head_consts = nl.ndarray((p_max, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(
        dst=head_consts, src=hc_ps[0:p_max, 0:2], engine=nisa.vector_engine
    )
    # The conv weight of each (row, block) pair: (channel in the block, tap) on the free axis.
    cw_blk = nl.ndarray((NB, DIM * KC), dtype=conv_w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=cw_blk, src=conv_w.ap(pattern=[[DIM * KC, NB], [1, DIM * KC]], offset=0)
    )
    cw_ps = nl.ndarray((pc_max, DIM * KC), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(
        dst=cw_ps[0:pc_max, 0 : DIM * KC],
        stationary=sel_cw[0:NB, 0:pc_max],
        moving=cw_blk[0:NB, 0 : DIM * KC],
        accumulate=False,
    )
    cw = nl.ndarray((pc_max, DIM * KC), dtype=conv_w.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(
        dst=cw, src=cw_ps[0:pc_max, 0 : DIM * KC], engine=nisa.vector_engine
    )
    cw3 = cw.reshape_dim(1, (DIM, KC))
    # The a and b weights: wab[p, j * 2 Hv + c] = a_w[p * J + j, c], and b_w at c - Hv. Each
    # partition reads J * Hv contiguous elements of each weight. A DMA into the interleaved
    # layout writes runs of Hv elements, so 2 copies on the engines interleave the weights.
    wa = nl.ndarray((P_MAX, J * Hv), dtype=a_w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=wa, src=a_w.ap(pattern=[[J * Hv, P_MAX], [1, J * Hv]], offset=0))
    wb = nl.ndarray((P_MAX, J * Hv), dtype=b_w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=wb, src=b_w.ap(pattern=[[J * Hv, P_MAX], [1, J * Hv]], offset=0))
    wab = nl.ndarray((P_MAX, J * 2 * Hv), dtype=a_w.dtype, buffer=nl.sbuf)
    wab3 = wab.reshape_dim(1, (J, 2 * Hv))
    nisa.tensor_copy(
        dst=wab3[0:P_MAX, 0:J, 0:Hv],
        src=wa.reshape_dim(1, (J, Hv))[0:P_MAX, 0:J, 0:Hv],
        engine=nisa.gpsimd_engine,
    )
    nisa.tensor_copy(
        dst=wab3[0:P_MAX, 0:J, Hv : 2 * Hv],
        src=wb.reshape_dim(1, (J, Hv))[0:P_MAX, 0:J, 0:Hv],
        engine=nisa.gpsimd_engine,
    )
    # The 3 contraction rows of the outer products of a tile: KS = [k_hi; k_hi; k_lo],
    # DS = [delta_hi; delta_lo; delta_hi], pair p in columns p * 128 to p * 128 + 127.
    ks = nl.ndarray((3, p_max * K), dtype=nl.bfloat16, buffer=nl.sbuf)
    ds = nl.ndarray((3, p_max * V), dtype=nl.bfloat16, buffer=nl.sbuf)

    for t in nl.static_range(n_tiles):
        tr0 = t * tile_rows
        nr = tile_rows
        if tr0 + tile_rows > rows:
            nr = rows - tr0
        P = nr * Hv
        PC = nr * NB
        g0 = b0 + tr0  # first batch row of the tile

        # The qkv and z projections of the rows of the tile, one row on each partition.
        qkv_sb = nl.ndarray((tile_rows, C), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=qkv_sb[0:nr, 0:C], src=qkv.ap(pattern=[[C, nr], [1, C]], offset=g0 * C)
        )
        z_sb = nl.ndarray((tile_rows, Hv * V), dtype=z.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=z_sb[0:nr, 0 : Hv * V],
            src=z.ap(pattern=[[Hv * V, nr], [1, Hv * V]], offset=g0 * Hv * V),
        )
        # The layer input of the rows: h_t[p, r * J + j] = hidden[g0 + r, p * J + j].
        h_t = nl.ndarray((P_MAX, tile_rows * J), dtype=hidden.dtype, buffer=nl.sbuf)
        h_t3 = h_t.reshape_dim(1, (tile_rows, J))
        nisa.dma_copy(
            dst=h_t3[0:P_MAX, 0:nr, 0:J],
            src=hidden.ap(pattern=[[J, P_MAX], [H, nr], [1, J]], offset=g0 * H),
        )
        # a and b of each row: ab[r, c] = sum over k of hidden[r, k] * [a_w | b_w][k, c], one matmul for each j.
        ab_ps = nl.ndarray((tile_rows, 2 * Hv), dtype=nl.float32, buffer=nl.psum)
        for j in nl.static_range(J):
            nisa.nc_matmul(
                dst=ab_ps[0:nr, 0 : 2 * Hv],
                stationary=h_t[0:P_MAX, j : (nr - 1) * J + j + 1 : J],
                moving=wab[0:P_MAX, j * 2 * Hv : (j + 1) * 2 * Hv],
                accumulate=(j > 0),
            )
        ab_sb = nl.ndarray((tile_rows, 2 * Hv), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=ab_sb[0:nr, 0 : 2 * Hv],
            src=ab_ps[0:nr, 0 : 2 * Hv],
            engine=nisa.scalar_engine,
        )

        # ---- Causal conv of the new q, k and v columns. (row, block) i on the partitions.
        win = nl.ndarray((pc_max, DIM * KC1), dtype=conv_buf.dtype, buffer=nl.sbuf)
        for r in nl.static_range(nr):
            nisa.dma_copy(
                dst=win[r * NB : (r + 1) * NB, 0 : DIM * KC1],
                src=conv_buf.ap(
                    pattern=[[DIM * KC1, NB], [1, DIM * KC1]],
                    offset=0,
                    scalar_offset=slot_sb.ap(
                        pattern=[[rows, 1], [1, 1]], offset=tr0 + r
                    ),
                    indirect_dim=0,
                ),
                dge_mode=nisa.dge_mode.hwdge,
            )
        x_ps = nl.ndarray((pc_max, DIM), dtype=nl.float32, buffer=nl.psum)
        for blk in nl.static_range(NB):
            nisa.nc_matmul(
                dst=x_ps[0:PC, 0:DIM],
                stationary=sel_x[0:nr, blk * pc_max : blk * pc_max + PC],
                moving=qkv_sb[0:nr, blk * DIM : (blk + 1) * DIM],
                accumulate=(blk > 0),
            )
        # Window [w_0 .. w_{KC-2}, x_new] of each channel.
        xw = nl.ndarray((pc_max, DIM, KC), dtype=conv_buf.dtype, buffer=nl.sbuf)
        win3 = win.reshape_dim(1, (DIM, KC1))
        nisa.tensor_copy(
            dst=xw[0:PC, 0:DIM, 0:KC1],
            src=win3[0:PC, 0:DIM, 0:KC1],
            engine=nisa.vector_engine,
        )
        nisa.tensor_copy(
            dst=xw[0:PC, 0:DIM, KC1], src=x_ps[0:PC, 0:DIM], engine=nisa.scalar_engine
        )
        # The new window drops the oldest column. Write it back to the conv state rows.
        win_new = nl.ndarray((pc_max, DIM * KC1), dtype=conv_buf.dtype, buffer=nl.sbuf)
        win_new3 = win_new.reshape_dim(1, (DIM, KC1))
        nisa.tensor_copy(
            dst=win_new3[0:PC, 0:DIM, 0:KC1],
            src=xw[0:PC, 0:DIM, 1:KC],
            engine=nisa.gpsimd_engine,
        )
        for r in nl.static_range(nr):
            nisa.dma_copy(
                dst=conv_buf.ap(
                    pattern=[[DIM * KC1, NB], [1, DIM * KC1]],
                    offset=0,
                    scalar_offset=slot_sb.ap(
                        pattern=[[rows, 1], [1, 1]], offset=tr0 + r
                    ),
                    indirect_dim=0,
                ),
                src=win_new[r * NB : (r + 1) * NB, 0 : DIM * KC1],
                dge_mode=nisa.dge_mode.hwdge,
            )
        prod = nl.ndarray((pc_max, DIM, KC), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=prod[0:PC, 0:DIM, 0:KC],
            data1=xw[0:PC, 0:DIM, 0:KC],
            data2=cw3[0:PC, 0:DIM, 0:KC],
            op=nl.multiply,
            engine=nisa.vector_engine,
        )
        conv = nl.ndarray((pc_max, DIM), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.tensor_reduce(
            dst=conv[0:PC, 0:DIM], op=nl.add, data=prod[0:PC, 0:DIM, 0:KC], axis=2
        )
        x_act = nl.ndarray((pc_max, DIM), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.activation(
            dst=x_act[0:PC, 0:DIM], op=nl.silu, data=conv[0:PC, 0:DIM], scale=1.0
        )

        # ---- q, k and v of the (row, v-head) pairs: one selection matmul each.
        qkv_ps = nl.ndarray((p_max, 3 * DIM), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(
            dst=qkv_ps[0:P, 0:DIM],
            stationary=sel_q[0:PC, 0:P],
            moving=x_act[0:PC, 0:DIM],
            accumulate=False,
        )
        nisa.nc_matmul(
            dst=qkv_ps[0:P, DIM : 2 * DIM],
            stationary=sel_k[0:PC, 0:P],
            moving=x_act[0:PC, 0:DIM],
            accumulate=False,
        )
        nisa.nc_matmul(
            dst=qkv_ps[0:P, 2 * DIM : 3 * DIM],
            stationary=sel_v[0:PC, 0:P],
            moving=x_act[0:PC, 0:DIM],
            accumulate=False,
        )
        qkv_in = nl.ndarray((p_max, 3 * DIM), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=qkv_in[0:P, 0 : 3 * DIM],
            src=qkv_ps[0:P, 0 : 3 * DIM],
            engine=nisa.vector_engine,
        )
        q_in = qkv_in[0:P, 0:K]
        k_in = qkv_in[0:P, K : 2 * K]
        v_in = qkv_in[0:P, 2 * K : 2 * K + V]

        # z, a and b of the (row, v-head) pairs: a selection matmul for each head.
        p0 = g0 * Hv
        z_ps = nl.ndarray((p_max, V), dtype=nl.float32, buffer=nl.psum)
        ab_ps = nl.ndarray((p_max, 2), dtype=nl.float32, buffer=nl.psum)
        for h in nl.static_range(Hv):
            nisa.nc_matmul(
                dst=z_ps[0:P, 0:V],
                stationary=sel_z[0:nr, h * p_max : h * p_max + P],
                moving=z_sb[0:nr, h * V : (h + 1) * V],
                accumulate=(h > 0),
            )
        for h in nl.static_range(Hv):
            nisa.nc_matmul(
                dst=ab_ps[0:P, 0:2],
                stationary=sel_z[0:nr, h * p_max : h * p_max + P],
                moving=ab_sb[0:nr, h : Hv + h + 1 : Hv],
                accumulate=(h > 0),
            )
        silu_z = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=silu_z[0:P, 0:DIM], op=nl.silu, data=z_ps[0:P, 0:V], scale=1.0
        )
        scalars = nl.ndarray((p_max, 2), dtype=nl.float32, buffer=nl.sbuf)  # a, b
        nisa.tensor_copy(
            dst=scalars[0:P, 0:2], src=ab_ps[0:P, 0:2], engine=nisa.vector_engine
        )

        # l2norm of q and k: x * rsqrt(sum(x^2) + 1e-12). q also gets 1 / sqrt(128).
        sum_sq = nl.ndarray((p_max, 2), dtype=nl.float32, buffer=nl.sbuf)
        sq_q = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(
            dst=sq_q[0:P, 0:DIM],
            op=nl.square,
            data=q_in,
            reduce_op=nl.add,
            reduce_res=sum_sq[0:P, 0:1],
        )
        sq_k = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(
            dst=sq_k[0:P, 0:DIM],
            op=nl.square,
            data=k_in,
            reduce_op=nl.add,
            reduce_res=sum_sq[0:P, 1:2],
        )
        inv_norm = nl.ndarray((p_max, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=inv_norm[0:P, 0:1],
            op=nl.rsqrt,
            data=sum_sq[0:P, 0:1],
            bias=consts[0:P, 0:1],
            scale=1.0,
        )
        nisa.activation(
            dst=inv_norm[0:P, 1:2],
            op=nl.rsqrt,
            data=sum_sq[0:P, 1:2],
            bias=consts[0:P, 0:1],
            scale=1.0,
        )
        qn = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=qn[0:P, 0:DIM],
            data=q_in,
            op0=nl.multiply,
            operand0=inv_norm[0:P, 0:1],
            op1=nl.multiply,
            operand1=QUERY_SCALE,
            engine=nisa.vector_engine,
        )
        kn = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=kn[0:P, 0:DIM],
            data=k_in,
            op0=nl.multiply,
            operand0=inv_norm[0:P, 1:2],
            engine=nisa.vector_engine,
        )

        # Gates: g = -exp(a_log) * softplus(a + dt_bias), beta = sigmoid(b).
        softplus = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=softplus[0:P, 0:1],
            op=nl.softplus,
            data=scalars[0:P, 0:1],
            bias=head_consts[0:P, 1:2],
            scale=1.0,
        )
        exp_a = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=exp_a[0:P, 0:1], op=nl.exp, data=head_consts[0:P, 0:1], scale=1.0
        )
        # neuronx-cc rejects a scalar_tensor_tensor whose SBUF operands start on different
        # partitions (NCC_IBIR297), and tiles of fewer than 128 rows can, so this kernel uses
        # a tensor_scalar and a tensor_tensor instead (as decode_inplace.py).
        neg_g = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=neg_g[0:P, 0:1],
            data1=exp_a[0:P, 0:1],
            data2=softplus[0:P, 0:1],
            op=nl.multiply,
            engine=nisa.vector_engine,
        )
        eg = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=eg[0:P, 0:1], op=nl.exp, data=neg_g[0:P, 0:1], scale=-1.0)
        neg_beta = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=neg_beta[0:P, 0:1], op=nl.sigmoid, data=scalars[0:P, 1:2], scale=1.0
        )
        nisa.tensor_scalar(
            dst=neg_beta[0:P, 0:1],
            data=neg_beta[0:P, 0:1],
            op0=nl.multiply,
            operand0=-1.0,
            engine=nisa.vector_engine,
        )

        # Column layouts of k and q for the Tensor Engine (k on the partitions).
        # Columns 4p to 4p + 3 are k_hi, k_lo, q_hi and q_lo of pair p.
        kt_ps = nl.ndarray((DIM, p_max), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=kt_ps[0:DIM, 0:P], data=kn[0:P, 0:DIM])
        qt_ps = nl.ndarray((DIM, p_max), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=qt_ps[0:DIM, 0:P], data=qn[0:P, 0:DIM])
        kq_t = nl.ndarray((DIM, 4 * p_max), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=kq_t[0:DIM, 0 : 4 * P : 4],
            src=kt_ps[0:DIM, 0:P],
            engine=nisa.vector_engine,
        )
        nisa.tensor_tensor(
            dst=kq_t[0:DIM, 1 : 4 * P : 4],
            data1=kt_ps[0:DIM, 0:P],
            data2=kq_t[0:DIM, 0 : 4 * P : 4],
            op=nl.subtract,
            engine=nisa.vector_engine,
        )
        nisa.tensor_copy(
            dst=kq_t[0:DIM, 2 : 4 * P : 4],
            src=qt_ps[0:DIM, 0:P],
            engine=nisa.vector_engine,
        )
        nisa.tensor_tensor(
            dst=kq_t[0:DIM, 3 : 4 * P : 4],
            data1=qt_ps[0:DIM, 0:P],
            data2=kq_t[0:DIM, 2 : 4 * P : 4],
            op=nl.subtract,
            engine=nisa.vector_engine,
        )

        # e^g on every partition: eg_bcast[m, p] = e^g of pair p.
        diag = nl.ndarray((p_max, p_max), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=diag[0:P, 0:P],
            data=diag_f[0:P, 0:P],
            op0=nl.equal,
            operand0=0.0,
            op1=nl.multiply,
            operand1=eg[0:P, 0:1],
            engine=nisa.vector_engine,
        )
        eg_bcast_ps = nl.ndarray((DIM, p_max), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(
            dst=eg_bcast_ps[0:DIM, 0:P],
            stationary=ones[0:P, 0:DIM],
            moving=diag[0:P, 0:P],
            accumulate=False,
        )
        eg_bcast = nl.ndarray((DIM, p_max), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=eg_bcast[0:DIM, 0:P],
            src=eg_bcast_ps[0:DIM, 0:P],
            engine=nisa.vector_engine,
        )

        # Phase 1: S^T k and S^T q of each pair, with v on the partitions.
        p1 = nl.ndarray((DIM, 4 * p_max), dtype=nl.float32, buffer=nl.psum)
        for p in nl.static_range(P):
            sr = s_rows[tr0 + p // Hv]
            h = p % Hv
            nisa.nc_matmul(
                dst=p1[0:DIM, 4 * p : 4 * (p + 1)],
                stationary=sr[0:K, h * V : (h + 1) * V],
                moving=kq_t[0:DIM, 4 * p : 4 * (p + 1)],
                accumulate=False,
            )
        p1_sb = nl.ndarray((DIM, 4 * p_max), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=p1_sb[0:DIM, 0 : 4 * P],
            src=p1[0:DIM, 0 : 4 * P],
            engine=nisa.vector_engine,
        )
        kvm_t = nl.ndarray((DIM, p_max), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=kvm_t[0:DIM, 0:P],
            data1=p1_sb[0:DIM, 0 : 4 * P : 4],
            data2=p1_sb[0:DIM, 1 : 4 * P : 4],
            op=nl.add,
            engine=nisa.vector_engine,
        )
        qs_t = nl.ndarray((DIM, p_max), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=qs_t[0:DIM, 0:P],
            data1=p1_sb[0:DIM, 2 : 4 * P : 4],
            data2=p1_sb[0:DIM, 3 : 4 * P : 4],
            op=nl.add,
            engine=nisa.vector_engine,
        )
        kvm_ps = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=kvm_ps[0:P, 0:DIM], data=kvm_t[0:DIM, 0:P])
        qs_ps = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=qs_ps[0:P, 0:DIM], data=qs_t[0:DIM, 0:P])

        # delta = (v - e^g * S^T k) * beta
        kvm_minus_v = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=kvm_minus_v[0:P, 0:DIM],
            data=kvm_ps[0:P, 0:DIM],
            op0=nl.multiply,
            operand0=eg[0:P, 0:1],
            engine=nisa.vector_engine,
        )
        nisa.tensor_tensor(
            dst=kvm_minus_v[0:P, 0:DIM],
            data1=kvm_minus_v[0:P, 0:DIM],
            data2=v_in,
            op=nl.subtract,
            engine=nisa.vector_engine,
        )
        delta = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=delta[0:P, 0:DIM],
            data=kvm_minus_v[0:P, 0:DIM],
            op0=nl.multiply,
            operand0=neg_beta[0:P, 0:1],
            engine=nisa.vector_engine,
        )

        # hi / lo bf16 parts of k and delta, then the 3 contraction rows (one partition
        # each, the pairs on the free axis). The columns of hl are the rows of KS and DS:
        # k_hi | k_hi | k_lo | delta_hi | delta_lo | delta_hi. The rows go through an HBM
        # scratch tensor, because a DMA from SBUF to SBUF needs the same number of
        # elements in each partition on both sides. With this column order, one DMA
        # reads the 3 rows of KS and one DMA reads the 3 rows of DS.
        hl = nl.ndarray((p_max, 6 * K), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=hl[0:P, 0:K], src=kn[0:P, 0:DIM], engine=nisa.vector_engine
        )
        nisa.tensor_copy(
            dst=hl[0:P, K : 2 * K], src=kn[0:P, 0:DIM], engine=nisa.gpsimd_engine
        )
        nisa.tensor_tensor(
            dst=hl[0:P, 2 * K : 3 * K],
            data1=kn[0:P, 0:DIM],
            data2=hl[0:P, 0:K],
            op=nl.subtract,
            engine=nisa.vector_engine,
        )
        nisa.tensor_copy(
            dst=hl[0:P, 3 * K : 4 * K], src=delta[0:P, 0:DIM], engine=nisa.vector_engine
        )
        nisa.tensor_tensor(
            dst=hl[0:P, 4 * K : 5 * K],
            data1=delta[0:P, 0:DIM],
            data2=hl[0:P, 3 * K : 4 * K],
            op=nl.subtract,
            engine=nisa.vector_engine,
        )
        nisa.tensor_copy(
            dst=hl[0:P, 5 * K : 6 * K], src=delta[0:P, 0:DIM], engine=nisa.gpsimd_engine
        )
        nisa.dma_copy(
            dst=scratch[0:P, 0 : 6 * K],
            src=hl[0:P, 0 : 6 * K],
            dge_mode=nisa.dge_mode.hwdge,
            engine=nisa.engine.sync,
        )
        nisa.dma_copy(
            dst=ks[0:3, 0 : P * K],
            src=scratch.ap(pattern=[[K, 3], [6 * K, P], [1, K]], offset=0),
        )
        nisa.dma_copy(
            dst=ds[0:3, 0 : P * V],
            src=scratch.ap(pattern=[[K, 3], [6 * K, P], [1, K]], offset=3 * K),
        )

        # Phase 2: S_new = e^g * S + k delta^T for each pair, in place in SBUF. After the
        # last head of a row, write the row back to its state row.
        for p in nl.static_range(P):
            r = tr0 + p // Hv
            h = p % Hv
            sr = s_rows[r]
            outer_ps = nl.ndarray((DIM, DIM), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(
                dst=outer_ps,
                stationary=ks[0:3, p * K : (p + 1) * K],
                moving=ds[0:3, p * V : (p + 1) * V],
                accumulate=False,
            )
            nisa.scalar_tensor_tensor(
                dst=sr[0:K, h * V : (h + 1) * V],
                data=sr[0:K, h * V : (h + 1) * V],
                op0=nl.multiply,
                operand0=eg_bcast[0:DIM, p : p + 1],
                op1=nl.add,
                operand1=outer_ps,
            )
            if h == Hv - 1:
                nisa.dma_copy(
                    dst=state_buf.ap(
                        pattern=row_pat,
                        offset=0,
                        scalar_offset=slot_sb.ap(pattern=[[rows, 1], [1, 1]], offset=r),
                        indirect_dim=0,
                    ),
                    src=sr,
                    dge_mode=nisa.dge_mode.hwdge,
                )

        # o = e^g (S^T q) + (q . k) delta = q^T S_new, then the gated norm:
        # o * rsqrt(mean(o^2) + eps) * weight * silu(z).
        qk = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
        qk_prod = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=qk_prod[0:P, 0:DIM],
            data1=qn[0:P, 0:DIM],
            data2=kn[0:P, 0:DIM],
            op=nl.multiply,
            engine=nisa.vector_engine,
        )
        nisa.tensor_reduce(
            dst=qk[0:P, 0:1], data=qk_prod[0:P, 0:DIM], op=nl.add, axis=1
        )
        qk_delta = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=qk_delta[0:P, 0:DIM],
            data=delta[0:P, 0:DIM],
            op0=nl.multiply,
            operand0=qk[0:P, 0:1],
            engine=nisa.vector_engine,
        )
        o = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=o[0:P, 0:DIM],
            data=qs_ps[0:P, 0:DIM],
            op0=nl.multiply,
            operand0=eg[0:P, 0:1],
            engine=nisa.vector_engine,
        )
        nisa.tensor_tensor(
            dst=o[0:P, 0:DIM],
            data1=o[0:P, 0:DIM],
            data2=qk_delta[0:P, 0:DIM],
            op=nl.add,
            engine=nisa.vector_engine,
        )
        o_ss = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
        o_sq = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(
            dst=o_sq[0:P, 0:DIM],
            op=nl.square,
            data=o[0:P, 0:DIM],
            reduce_op=nl.add,
            reduce_res=o_ss[0:P, 0:1],
        )
        rstd = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=rstd[0:P, 0:1],
            op=nl.rsqrt,
            data=o_ss[0:P, 0:1],
            bias=consts[0:P, 1:2],
            scale=1.0 / DIM,
        )
        normed = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=normed[0:P, 0:DIM],
            data=o[0:P, 0:DIM],
            op0=nl.multiply,
            operand0=rstd[0:P, 0:1],
            engine=nisa.vector_engine,
        )
        nisa.tensor_tensor(
            dst=normed[0:P, 0:DIM],
            data1=normed[0:P, 0:DIM],
            data2=w_rows[0:P, 0:V],
            op=nl.multiply,
            engine=nisa.vector_engine,
        )
        y = nl.ndarray((p_max, DIM), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=y[0:P, 0:DIM],
            data1=normed[0:P, 0:DIM],
            data2=silu_z[0:P, 0:DIM],
            op=nl.multiply,
            engine=nisa.vector_engine,
        )
        nisa.dma_copy(dst=out[p0 : p0 + P, 0:V], src=y[0:P, 0:DIM])

    return out, conv_buf, state_buf
