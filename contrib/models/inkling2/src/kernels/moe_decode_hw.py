# SPDX-License-Identifier: Apache-2.0
"""The decode MoE as one NKI kernel that loads each routed expert with hardware DMA descriptors.

Why: in the torch decode graph the experts' weights are gathered with ``index_select``, which the compiler lowers to
a software-generated DMA (descriptors written by the GpSimd engine during execution) with one descriptor per
576-byte row of an expert's ``gate_up`` slice (``[H, 2 I_r]``, ``I_r = 144``): 2304 descriptors an expert, 1.9 M a
decode step (device profile). Here an expert's ``gate_up`` is read as ``[128, 18 * 2 I_r]`` (hidden index
``h = p * 18 + j`` on partition ``p``), so each partition gets one contiguous 10 KB run, and the DMA uses
hardware descriptor generation (``dge_mode=hwdge``) with the expert id in a register.

Per token ``t`` and routed slot ``k`` (expert ``e``, routing weight ``r``)::

    gu   = x[t] @ gate_up[e]                       # [2 I_r], 18 matmuls of [128, 1] x [128, 2 I_r]
    a    = r * 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)
    y[t] += a @ down[e]                            # PSUM accumulation over the token's k experts

Inputs (HBM): ``x [T, H]`` bf16, ``idx [1, T * K]`` int32 (row-major ``[T, K]``), ``w [1, T * K]`` fp32,
``gate_up [E, H, 2 I_r]`` bf16 (``[in, out]``, gate then up), ``down [E, I_r, H]`` bf16. Output ``[T, H]`` fp32
(this rank's partial sum). ``H`` a multiple of 128, ``2 I_r <= 512``, ``T <= 4``. An expert id ``>= E`` (a padding
row) skips that expert's weight loads (``oob_mode=skip``); the row's output is then not meaningful.

fp8 experts: ``gate_up`` / ``down`` are ``float8_e4m3fn`` codes with ``gu_scale [E, 1, 2 I_r]`` (one scale per
gate/up output column) and ``dn_scale [E, I_r, 1]`` (one scale per down input row), both bf16. The weight DMAs move
the codes (half the bytes of bf16), the matmuls take the codes as their moving tile, and the scales never touch the
weights:

    gu = (x[t] @ codes_gu[e]) * gu_scale[e]                 # per-column scale on the [1, 2 I_r] PSUM result
    a  = r * dn_scale[e] * act(gu)                          # down's per-row scale folds into the activation
    y[t] += a @ codes_dn[e]                                 # still one PSUM accumulation over the k experts
"""

from __future__ import annotations

import torch

import os

GATE_CAP, UP_CAP = 4.0, 25.0
# fp8 experts: the e4m3 codes go to the tensor engine as the moving tile (bf16 stationary), with no bf16 copy in SBUF.
# Measured 31.0 against 31.9 ms a token (1 client) for widening first; INKLING2_FP8_DIRECT=0 widens.
FP8_DIRECT = os.environ.get("INKLING2_FP8_DIRECT", "1") != "0"
# the weight-stationary kernel (inkling2_moe_decode_ws: expert weight tiles stationary, the token column moving) by
# default: 20.9 -> 19.85 ms a decode step at one row; INKLING2_MOE_WS=0 runs inkling2_moe_decode_hw (token column
# stationary, expert weights moving)
MOE_WS = os.environ.get("INKLING2_MOE_WS", "1") != "0"
# ws kernel program order: 1 issues slot n + 1's gate/up matmuls before slot n's activation and down (default)
MOE_WS_PIPE = os.environ.get("INKLING2_MOE_WS_PIPE", "1") != "0"
# ws kernel: expert buffers in flight (10 KB a partition each with fp8 experts), and whether the down codes / scale
# DMAs are triggered from the Scalar queue (the second hardware DGE) while gate/up ones stay on Sync
WS_RING = int(os.environ.get("INKLING2_MOE_WS_RING", "8"))
WS_DMA2 = os.environ.get("INKLING2_MOE_WS_DMA2", "1") != "0"
P = 128
N_TILE = 512          # PSUM bank: 512 fp32 a partition
ROW = 32              # PSUM partition of token t: t * ROW (matmul column tiling of 32)
RING = 4              # expert weight buffers in flight

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def inkling2_moe_decode_hw(x, idx, w, gate_up, down, gu_scale=None, dn_scale=None):
        T, H = x.shape
        TK = idx.shape[1]
        K = TK // T
        E, _, I2 = gate_up.shape
        I = I2 // 2
        H1 = H // P
        out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)

        # x^T: hidden h = p * H1 + j at (partition p, free j), one [P, H1] block a token
        xT = nl.ndarray((P, T, H1), dtype=x.dtype, buffer=nl.sbuf)
        for t in range(T):
            nisa.dma_copy(dst=xT[:, t, :], src=x[t:t + 1, :].reshape((P, H1)))
        idx_sb = nl.ndarray((1, TK), dtype=idx.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx_sb, src=idx)
        w_sb = nl.ndarray((1, TK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=w_sb, src=w)

        gu_view = gate_up.reshape((E, P, H1 * I2))          # partition p: rows p * H1 .. p * H1 + H1 - 1
        n_tiles = [(c * N_TILE, min(N_TILE, H - c * N_TILE)) for c in range((H + N_TILE - 1) // N_TILE)]
        i_parts = [(s, min(P, I - s)) for s in range(0, I, P)]
        y_ps = [nl.ndarray((T * ROW, N_TILE), dtype=nl.float32, buffer=nl.psum) for _ in n_tiles]

        fp8 = gu_scale is not None
        # weight landing buffers in the stored dtype (e4m3 codes for fp8), and bf16 working copies for the matmuls
        wgu = [nl.ndarray((P, H1 * I2), dtype=gate_up.dtype, buffer=nl.sbuf) for _ in range(RING)]
        wd = [[nl.ndarray((P, H), dtype=down.dtype, buffer=nl.sbuf) for _ in i_parts] for _ in range(RING)]
        if fp8 and FP8_DIRECT:
            wgu_b, wd_b = wgu, wd
        if fp8 and not FP8_DIRECT:
            wgu_b = [nl.ndarray((P, H1 * I2), dtype=x.dtype, buffer=nl.sbuf) for _ in range(RING)]
            wd_b = [[nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf) for _ in i_parts] for _ in range(RING)]
        if fp8:
            gs_r = [nl.ndarray((1, I2), dtype=gu_scale.dtype, buffer=nl.sbuf) for _ in range(RING)]
            ds_r = [[nl.ndarray((P, 1), dtype=dn_scale.dtype, buffer=nl.sbuf) for _ in i_parts] for _ in range(RING)]
        else:
            wgu_b, wd_b = wgu, wd
        mm_dt = x.dtype
        # a skipped (padding) expert computes on whatever its buffer holds: start them at zero, so a padding row
        # never yields inf / NaN (it would reach the null block's KV and state, which every request reads past its
        # length)
        for r in range(RING):
            nisa.memset(dst=wgu[r], value=0.0)
            for t_ in wd[r]:
                nisa.memset(dst=t_, value=0.0)
            if fp8:
                nisa.memset(dst=gs_r[r], value=0.0)
                for t_ in ds_r[r]:
                    nisa.memset(dst=t_, value=0.0)

        for t in range(T):
            for k in range(K):
                n = t * K + k
                slot = n % RING
                reg = nisa.register_alloc()
                nisa.register_load(reg, idx_sb[0:1, n:n + 1])
                nisa.dma_copy(dst=wgu[slot], src=gu_view.select(0, reg), dge_mode=nisa.dge_mode.hwdge,
                              oob_mode=nisa.oob_mode.skip)
                d_e = down.select(0, reg)                     # [I, H]
                for pi, (s, sz) in enumerate(i_parts):
                    nisa.dma_copy(dst=wd[slot][pi][0:sz, :], src=d_e[s:s + sz, :], dge_mode=nisa.dge_mode.hwdge,
                                  oob_mode=nisa.oob_mode.skip)
                if fp8:
                    nisa.dma_copy(dst=gs_r[slot], src=gu_scale.select(0, reg), dge_mode=nisa.dge_mode.hwdge,
                                  oob_mode=nisa.oob_mode.skip)
                    ds_e = dn_scale.select(0, reg)            # [I, 1]
                    for pi, (s, sz) in enumerate(i_parts):
                        nisa.dma_copy(dst=ds_r[slot][pi][0:sz, :], src=ds_e[s:s + sz, :],
                                      dge_mode=nisa.dge_mode.hwdge, oob_mode=nisa.oob_mode.skip)
                    if not FP8_DIRECT:
                        # e4m3 -> bf16 in SBUF (the HBM read stayed at 1 byte a weight)
                        nisa.tensor_copy(dst=wgu_b[slot], src=wgu[slot])
                        for pi, (s, sz) in enumerate(i_parts):
                            nisa.tensor_copy(dst=wd_b[slot][pi][0:sz, :], src=wd[slot][pi][0:sz, :])

                # gate / up of this token: [1, 2I] in PSUM, accumulated over the H1 hidden blocks
                gu_ps = nl.ndarray((1, I2), dtype=nl.float32, buffer=nl.psum)
                for j in range(H1):
                    nisa.nc_matmul(dst=gu_ps, stationary=xT[:, t, j:j + 1],
                                   moving=wgu_b[slot][:, j * I2:(j + 1) * I2], accumulate=(j > 0))
                if fp8:
                    # per-column scale on the [1, 2I] result: x @ (codes * s) == (x @ codes) * s
                    gu_sb = nl.ndarray((1, I2), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=gu_sb, data1=gu_ps, data2=gs_r[slot], op=nl.multiply)
                    gu_src = gu_sb
                else:
                    gu_src = gu_ps
                sig = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf)
                g = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf)
                u = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=sig, op=nl.sigmoid, data=gu_src[0:1, 0:I])
                nisa.activation(dst=g, op=nl.tanh, data=gu_src[0:1, 0:I], scale=1.0 / GATE_CAP)
                nisa.tensor_tensor(dst=g, data1=g, data2=sig, op=nl.multiply)
                nisa.activation(dst=u, op=nl.tanh, data=gu_src[0:1, I:I2], scale=1.0 / UP_CAP)
                # u * (GATE_CAP * UP_CAP) * routing weight
                nisa.tensor_scalar(dst=u, data=u, op0=nl.multiply, operand0=GATE_CAP * UP_CAP,
                                   op1=nl.multiply, operand1=w_sb[0:1, n:n + 1])
                a = nl.ndarray((1, I), dtype=mm_dt, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=a, data1=g, data2=u, op=nl.multiply)

                # a^T on partitions (the down projection contracts over I)
                aT = []
                for pi, (s, sz) in enumerate(i_parts):
                    tp = nl.ndarray((sz, 1), dtype=mm_dt, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=a[0:1, s:s + sz])
                    sb = nl.ndarray((sz, 1), dtype=mm_dt, buffer=nl.sbuf)
                    if fp8:
                        # down's per-row scale folds into a: (a * s) @ codes == a @ (s * codes)
                        nisa.tensor_tensor(dst=sb, data1=tp, data2=ds_r[slot][pi][0:sz, :], op=nl.multiply)
                    else:
                        nisa.tensor_copy(dst=sb, src=tp)
                    aT.append(sb)

                for c, (n0, nsz) in enumerate(n_tiles):
                    for pi, (s, sz) in enumerate(i_parts):
                        first = k == 0 and pi == 0
                        nisa.nc_matmul(dst=y_ps[c][t * ROW:t * ROW + 1, 0:nsz], stationary=aT[pi][0:sz, 0:1],
                                       moving=wd_b[slot][pi][0:sz, n0:n0 + nsz], accumulate=not first,
                                       tile_position=(0, t * ROW), tile_size=(P, ROW))

        for t in range(T):
            row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
            for c, (n0, nsz) in enumerate(n_tiles):
                nisa.tensor_copy(dst=row[0:1, n0:n0 + nsz], src=y_ps[c][t * ROW:t * ROW + 1, 0:nsz])
            nisa.dma_copy(dst=out[t:t + 1, :], src=row)
        return out
    @nki.jit
    def inkling2_moe_decode_ws(x, idx, w, gate_up, down, gu_scale=None, dn_scale=None):
        """Weight-stationary variant of ``inkling2_moe_decode_hw`` (same inputs, same output).

        The expert weights are the matmuls' stationary tiles (a fast LoadStationary) and the token's hidden column /
        activation column is the 1-column moving tile, so the results land with the output channel on partitions.
        The intermediate dim is split in two halves of ``IH = I / 2`` (72): channel ``i = q * IH + p`` sits on
        partition ``p``, column ``q``::

            gu[p, s]  = sum_j W_gu[block j][:, s * IH + p]^T x^T[block j]   # 18 H blocks x 4 slices (gate q0/q1, up q0/q1)
            a [p, q]  = per-partition activation of gate [p, q] and up [p, 2 + q] (scales, routing weight per [p, q])
            y [h, t] += sum_q W_dn[q * IH:(q + 1) * IH, h-slice]^T a[:, q]   # 18 H slices x 2 halves, K = IH

        With that split the down codes of an expert are one DMA (``[IH, 2, H]``), and each scale tensor one DMA
        (``[IH, 4]`` / ``[IH, 2]``): 4 DMAs an expert. ``y`` accumulates over the token's k experts in one PSUM tile
        ``[128, T * H1]`` (``out[t, c * 128 + p]`` at ``[p, t * H1 + c]``), transposed once at the end. The program
        order is software-pipelined: the gate/up matmuls of slot n + 1 come before the activation and down matmuls
        of slot n, so the tensor engine is not left waiting on the activation chain."""
        T, H = x.shape
        TK = idx.shape[1]
        K = TK // T
        E, _, I2 = gate_up.shape
        I = I2 // 2
        IH = I // 2
        H1 = H // P
        out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
        fp8 = gu_scale is not None
        mm_dt = x.dtype
        # expert buffers in flight: WS_RING with fp8 codes (~10 KB a partition each), at most 4 with bf16 (~20 KB)
        RW = WS_RING if (fp8 and FP8_DIRECT) else min(WS_RING, 4)
        RP = 4                                   # gate/up PSUM tiles in flight (the pipeline holds 2)

        # x^T with hidden h = p * H1 + j on (partition p, block j): xT[:, j, t] is token t's block-j column
        x_raw = nl.ndarray((P, T, H1), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_raw, src=x.ap(pattern=[[H1, P], [H, T], [1, H1]], offset=0))
        xT = nl.ndarray((P, H1, T), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xT, src=x_raw.permute((0, 2, 1)))
        idx_sb = nl.ndarray((1, TK), dtype=idx.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx_sb, src=idx)
        # routing weights on every partition (the activation is per-partition now)
        w_bc = nl.ndarray((IH, TK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=w_bc, src=w[0:1, 0:TK].broadcast(0, IH))

        # same gate_up landing layout as inkling2_moe_decode_hw: partition p holds rows p*H1 .. p*H1+H1-1
        gu_view = gate_up.reshape((E, P, H1 * I2))
        wgu = [nl.ndarray((P, H1 * I2), dtype=gate_up.dtype, buffer=nl.sbuf) for _ in range(RW)]
        wd = [nl.ndarray((IH, 2, H), dtype=down.dtype, buffer=nl.sbuf) for _ in range(RW)]
        if fp8 and not FP8_DIRECT:
            wgu_b = [nl.ndarray((P, H1 * I2), dtype=mm_dt, buffer=nl.sbuf) for _ in range(RW)]
            wd_b = [nl.ndarray((IH, 2, H), dtype=mm_dt, buffer=nl.sbuf) for _ in range(RW)]
        else:
            wgu_b, wd_b = wgu, wd
        if fp8:
            gs_r = [nl.ndarray((IH, 4), dtype=gu_scale.dtype, buffer=nl.sbuf) for _ in range(RW)]
            ds_r = [nl.ndarray((IH, 2), dtype=dn_scale.dtype, buffer=nl.sbuf) for _ in range(RW)]
        gu_ps = [nl.ndarray((IH, 4), dtype=nl.float32, buffer=nl.psum) for _ in range(RP)]
        y_ps = nl.ndarray((P, T * H1), dtype=nl.float32, buffer=nl.psum)

        # a skipped (padding) expert computes on whatever its buffer holds: start them at zero (finite output)
        for r in range(RW):
            nisa.memset(dst=wgu[r], value=0.0)
            nisa.memset(dst=wd[r], value=0.0)
            if fp8:
                nisa.memset(dst=gs_r[r], value=0.0)
                nisa.memset(dst=ds_r[r], value=0.0)
            if fp8 and not FP8_DIRECT:
                nisa.memset(dst=wgu_b[r], value=0.0)
                nisa.memset(dst=wd_b[r], value=0.0)

        # program order: stage 0 = slot n's DMAs + gate/up matmuls, stage 1 = slot n's activation + down matmuls
        if MOE_WS_PIPE:
            order = [(0, 0)] + [st for n_ in range(1, TK) for st in ((0, n_), (1, n_ - 1))] + [(1, TK - 1)]
        else:
            order = [st for n_ in range(TK) for st in ((0, n_), (1, n_))]
        eng2 = nisa.engine.scalar if WS_DMA2 else nisa.engine.sync
        for (stage, n) in order:
            if stage == 0:
                # slot n: its expert's 4 DMAs, then its gate/up matmuls
                t = n // K
                slot = n % RW
                reg = nisa.register_alloc()
                nisa.register_load(reg, idx_sb[0:1, n:n + 1])
                nisa.dma_copy(dst=wgu[slot], src=gu_view.select(0, reg), dge_mode=nisa.dge_mode.hwdge,
                              oob_mode=nisa.oob_mode.skip)
                # down [I, H] -> [IH, 2, H]: row q * IH + p at (p, q)
                nisa.dma_copy(dst=wd[slot], src=down.ap(pattern=[[H, IH], [IH * H, 2], [1, H]], offset=0,
                                                        scalar_offset=reg, indirect_dim=0),
                              dge_mode=nisa.dge_mode.hwdge, oob_mode=nisa.oob_mode.skip, engine=eng2)
                if fp8:
                    # gate/up scale [1, 2I] -> [IH, 4] (channel s * IH + p at (p, s)); down scale [I, 1] -> [IH, 2]
                    nisa.dma_copy(dst=gs_r[slot], src=gu_scale.ap(pattern=[[1, IH], [IH, 4]], offset=0,
                                                                  scalar_offset=reg, indirect_dim=0),
                                  dge_mode=nisa.dge_mode.hwdge, oob_mode=nisa.oob_mode.skip)
                    nisa.dma_copy(dst=ds_r[slot], src=dn_scale.ap(pattern=[[1, IH], [IH, 2]], offset=0,
                                                                  scalar_offset=reg, indirect_dim=0),
                                  dge_mode=nisa.dge_mode.hwdge, oob_mode=nisa.oob_mode.skip, engine=eng2)
                    if not FP8_DIRECT:
                        nisa.tensor_copy(dst=wgu_b[slot], src=wgu[slot])
                        nisa.tensor_copy(dst=wd_b[slot], src=wd[slot])
                # gate / up: weight block [128, IH] stationary, token column x^T [128, 1] moving
                for j in range(H1):
                    for sl in range(4):
                        c0 = j * I2 + sl * IH
                        nisa.nc_matmul(dst=gu_ps[n % RP][:, sl:sl + 1], stationary=wgu_b[slot][:, c0:c0 + IH],
                                       moving=xT[:, j, t:t + 1], accumulate=(j > 0))
            else:
                # slot m: activation, then its down matmuls into the token's PSUM columns
                m_ = n
                t = m_ // K
                k = m_ % K
                slot = m_ % RW
                if fp8:
                    # per-channel scale, now per (partition, column): x @ (codes * s) == (x @ codes) * s
                    gsc = nl.ndarray((IH, 4), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=gsc, data1=gu_ps[m_ % RP], data2=gs_r[slot], op=nl.multiply)
                    src_ = gsc
                else:
                    src_ = gu_ps[m_ % RP]
                sig = nl.ndarray((IH, 2), dtype=nl.float32, buffer=nl.sbuf)
                tg = nl.ndarray((IH, 2), dtype=nl.float32, buffer=nl.sbuf)
                tu = nl.ndarray((IH, 2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=sig, op=nl.sigmoid, data=src_[:, 0:2])
                nisa.activation(dst=tg, op=nl.tanh, data=src_[:, 0:2], scale=1.0 / GATE_CAP)
                nisa.activation(dst=tu, op=nl.tanh, data=src_[:, 2:4], scale=1.0 / UP_CAP)
                # mg = (GATE_CAP * UP_CAP) * tanh(g / 4) * sigmoid(g)
                mg = nl.ndarray((IH, 2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=mg, data=tg, op0=nl.multiply, operand0=GATE_CAP * UP_CAP,
                                          op1=nl.multiply, operand1=sig)
                a = nl.ndarray((IH, 2), dtype=mm_dt, buffer=nl.sbuf)
                if fp8:
                    # routing weight and down's per-row scale: (a * s) @ codes == a @ (s * codes)
                    tuc = nl.ndarray((IH, 2), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=tuc, data=tu, op0=nl.multiply, operand0=w_bc[:, m_:m_ + 1],
                                              op1=nl.multiply, operand1=ds_r[slot])
                    nisa.tensor_tensor(dst=a, data1=tuc, data2=mg, op=nl.multiply)
                else:
                    nisa.scalar_tensor_tensor(dst=a, data=tu, op0=nl.multiply, operand0=w_bc[:, m_:m_ + 1],
                                              op1=nl.multiply, operand1=mg)
                # down: weight [IH, 128 H columns] stationary, activation column a [IH, 1] moving
                for c in range(H1):
                    col = t * H1 + c
                    for q in range(2):
                        nisa.nc_matmul(dst=y_ps[:, col:col + 1], stationary=wd_b[slot][:, q, c * P:(c + 1) * P],
                                       moving=a[:, q:q + 1], accumulate=not (k == 0 and q == 0))

        # [128, T * H1] -> out [T, H]: one PE transpose to [T * H1, 128] (row t * H1 + c is
        # out[t, c * 128:(c + 1) * 128]), then one contiguous store
        y_sb = nl.ndarray((P, T * H1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=y_sb, src=y_ps)
        y_tp = nl.ndarray((T * H1, P), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=y_tp, data=y_sb)
        y_o = nl.ndarray((T * H1, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=y_o, src=y_tp)
        nisa.dma_copy(dst=out.reshape((T * H1, P)), src=y_o)
        return out
except ImportError:  # pragma: no cover
    inkling2_moe_decode_hw = None
    inkling2_moe_decode_ws = None


def moe_decode_hw(wrap, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, gate_up: torch.Tensor,
                  down: torch.Tensor, valid: torch.Tensor | None = None, gu_scale: torch.Tensor | None = None,
                  dn_scale: torch.Tensor | None = None) -> torch.Tensor:
    """``x [T, H]`` bf16, ``idx [T, k]``, ``w [T, k]`` fp32, ``gate_up [E, H, 2 I_r]``, ``down [E, I_r, H]``;
    ``valid [T]`` (bool, optional) marks the real rows; ``wrap`` turns the kernel into a callable (the caller's ``wrap_nki(...)[lnc]``). Returns this rank's partial
    ``[T, H]`` fp32."""
    T, k = idx.shape
    if valid is not None:   # padding rows: no weight traffic, zero routing weight
        idx = torch.where(valid.view(T, 1), idx, torch.full_like(idx, gate_up.shape[0]))
        w = torch.where(valid.view(T, 1), w, torch.zeros_like(w))
    args = (x.contiguous(), idx.reshape(1, T * k).to(torch.int32), w.reshape(1, T * k).float(), gate_up, down)
    if gu_scale is not None:
        args = args + (gu_scale.contiguous(), dn_scale.contiguous())
    return wrap(inkling2_moe_decode_ws if MOE_WS else inkling2_moe_decode_hw)(*args)
