# SPDX-License-Identifier: Apache-2.0
"""``hc_cte_sel``: :func:`hc_fused.hc_cte` on rows chosen at run time (the hyper-connection token split).

See the comment above the kernel. Shapes, layouts and rounding are hc_fused's (its module docstring).

Modified from kernels/hc_fused_sel.py: the body ``_fs_body`` for steps of at most 128 rows (one token tile), the
FEATURE split over the programs (see the comment above it). The up projection runs with the TOKENS stationary and Wup
moving (N = 512 feature columns per matmul, token layout), and the read * normed product is done in token layout on the
up output. Same outputs as kernels/hc_fused_sel.hc_cte_sel; the rounding steps are the model kernel's (see the comment
at the up loop). The nki.jit entry is ``hc_feature_split.hc_cte_sel_fs``; it is used only for N <= 128 rows.
"""

from __future__ import annotations

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

from .hc_fused import _P, _ceil_div, _identity, _r_tiles

# ─────────────────────────────────────────────────────────────────────────────
# hc_cte on rows chosen at run time (the hyper-connection token split, layers.Qwen4ExpGatedResidual.forward)
# ─────────────────────────────────────────────────────────────────────────────
# With the token split each rank of the attention group computes the read for its own rows of the step. Selecting them
# in XLA (index_select of a [m, D] block by the rank tensor) lowers to a gather of hundreds of dynamic DMAs and
# thousands of GpSimd instructions per call. Thus the kernel reads them itself: the same tile loads as hc_cte, each
# 64-row granule from a row id held in SBUF (the dynamic-select DMA of moe_block_tkg_pf). Everything after the loads is
# hc_cte's code, line for line, so the outputs equal hc_cte's on the same rows bit for bit.
_SEL_G = 64
_UPC = 512  # feature columns per token-layout up matmul (one fp32 PSUM bank)
# Up-loop choices (all give the same bits):
#   up_mul  engine of read * normed: 0 Vector, 1 GpSimd
#   up_sum  mean over the streams: 0 fp32 adds on Vector (1/hc folded into normed), 1 PE accumulation with
#           diag(1/hc) (the model kernel's mix matmul, in token layout)
#   up_cp   engine of the PSUM -> bf16 copy of the up output: 0 compiler's choice, 1 Vector, 2 Scalar, 3 alternate
#   up_lag  (up_sum 1) PE program-order lag: the up matmuls of item i + lag are issued before the mix of item i
# _fs_body uses up_mul 0 / up_sum 1 and takes up_cp; UP_CP is the entry's choice (fastest on device).
UP_MUL, UP_SUM, UP_CP, UP_LAG = 0, 1, 1, 2
FS_LAG = 2  # a chunk's mix is issued after the up matmuls of the next FS_LAG items (PE program order)


# ─────────────────────────────────────────────────────────────────────────────
# Feature split (fsm = 1 and 2)
# ─────────────────────────────────────────────────────────────────────────────
# The row-split kernel splits the N = 64 * K rows over the programs (64 rows each at N = 128, LNC 2). Every
# program then streams all of Wd and Wup (13.1 MB) and runs the whole "up" phase (20 chunks of [64, 512]: up matmuls,
# PSUM copy, sigmoid, product, mix) on 64 of the 128 partitions.
# Here every program computes phase A, down | inject and h for ALL N rows (one token tile, N <= 128: the down matmul
# has the tokens stationary, so 128 rows cost the PE what 64 did), and the up phase only for its own 1/programs of the
# H features of every stream: [128, 512] chunks, half as many. Each program loads x for all rows (+1.3 MB) and only its
# slice of Wup (-3.3 MB). Program p writes mixed[:, p * H / programs ...] and the inject rows of its own granules (the
# row split), so no output element is written twice.
# Every instruction is the row-split kernel's instruction on the same elements: the elementwise ops are per element, the
# down / up matmuls contract over features / R (a row's result does not depend on the other rows), and every PE op that
# contracts over TOKENS (rstd broadcast, x^T and h^T identity transposes, the diag(1/hc) mix) is issued once per 64-row
# granule, over that granule's partitions only, as the row split issues it for its one granule per program. So the
# per-granule operand sets, and therefore the bits, are the row split's, including how a non-finite padding row of a
# granule spreads (it spreads within its granule only, as in the row split).
# fsm 2: as 1, but the per-granule identity transposes of x and h (160 + 6 PE matmuls of K = 64) are replaced by 80 + 3
# PE transposes in transpose mode (nisa.nc_transpose: a bit-accurate data move on trn2) of all N rows, and phase A runs
# in token layout: normed = bf16((x * (1 + w)) * rstd) for ALL features (the row split's nrm_tok, computed for its up
# product already), transposed to the feature layout for the down matmul. The x^T * w1 * rstd_b DVE pass (80
# instructions) and the rstd broadcast go. Same fp32 operations on the same values per element (the row split's nrm_tok
# and nrm are equal, bit-equal on the device), so the bits are the row split's for finite inputs (a signed zero of x may
# reach nrm as -0 instead of +0; it cannot change a down sum that has a nonzero term). A non-finite padding row no
# longer spreads through phase A; it still spreads within its granule through the per-granule mix.
def _fs_body(x, gid, wd_t, wup_t, w1, inj, eps, hc, up_cp, fsm, tsm):
    G, GR, D = x.shape
    K = gid.shape[1]
    N = K * _SEL_G
    R = wup_t.shape[0]
    H = D // hc
    S = H // _P
    _, n_prg, prg = get_verified_program_sharding_info("hc_cte_sel", (0, 1), 2)
    kernel_assert(N <= _P, "hc_cte_sel (feature split): N <= 128 rows (one token tile)")
    kernel_assert(_P % n_prg == 0 and K % n_prg == 0, "hc_cte_sel (feature split): programs split 128 and the granules")
    rts = _r_tiles(R)
    NRT = len(rts)
    RW = R + hc
    PP = _P // n_prg  # rows of the (p, j) feature grid of one program: features [PP * S * prg, PP * S * (prg + 1))
    F = PP * S  # features per stream per program
    f0 = prg * F
    nt = N
    grs = [gi * _SEL_G for gi in range(K)]  # granule row starts in the token tile
    G_ = _SEL_G
    n_per = N // n_prg  # inject rows written by this program (the row split)
    w_lo = prg * n_per

    mixed = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    w_out = nl.ndarray((N, hc), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    ident = nl.ndarray((_P, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
    _identity(ident, _P)
    quarter = nl.ndarray((_P, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=quarter, data=ident, op0=nl.multiply, operand0=1.0 / hc)
    eps_sb = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, eps)
    if fsm == 1:
        ident_f = nl.ndarray((_P, _P), dtype=nl.float32, buffer=nl.sbuf)
        _identity(ident_f, _P)
        ones = nl.ndarray((_P, _P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(ones, 1.0)
        w1_raw = nl.ndarray((_P, hc, S), dtype=w1.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=w1_raw, src=w1)
        w1_sb = nl.ndarray((_P, hc, S), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=w1_sb, data=w1_raw, op0=nl.add, operand0=1.0)  # 1 + w in fp32
    inj_sb = nl.ndarray((_P, hc, S, hc), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=inj_sb, src=inj)
    gid_sb = nl.ndarray((1, K), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gid_sb, src=gid)
    # the raw norm weight of this program's p rows on every token partition: w1_tv[n, pp, g, j] = w_norm[H g + S (PP prg
    # + pp) + j] (w1 is [p, g, j] contiguous, so the p rows of the slice are one contiguous run)
    PW = _P if fsm == 2 else PP  # fs 2: normed in token layout for all features
    pw0 = 0 if fsm == 2 else prg * PP
    w1_tok = nl.ndarray((_P, PW * D // _P), dtype=w1.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=w1_tok[0:nt, :], src=w1.ap(pattern=[[0, nt], [1, PW * hc * S]], offset=pw0 * hc * S))
    w1_tv = w1_tok.reshape((_P, PW, hc, S))

    # ---- phase A: all N rows, one token tile -------------------------------------------------------------------------
    nrm = nl.ndarray((_P, hc, S, _P), dtype=nl.bfloat16, buffer=nl.sbuf)  # normed^T (down's stationary)
    nrm_tok = nl.ndarray((_P, hc, PW * S), dtype=nl.bfloat16, buffer=nl.sbuf)  # normed, token layout (fs 1: own features)
    tf0 = f0 if fsm == 2 else 0  # this program's first feature in nrm_tok
    x_sb = nl.ndarray((_P, D), dtype=nl.bfloat16, buffer=nl.sbuf)
    for k in range(K):
        g_ap = gid_sb.ap(pattern=[[K, 1], [1, 1]], offset=k)
        nisa.dma_copy(dst=x_sb[k * G_ : (k + 1) * G_, :], src=x.select(dim=0, index=g_ap),
                      dge_mode=nisa.dge_mode.hwdge)
    ss = nl.ndarray((_P, hc), dtype=nl.float32, buffer=nl.sbuf)
    sq_junk = nl.ndarray((_P, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    for g in range(hc):
        nisa.activation_reduce(dst=sq_junk[0:nt, :], op=nl.square, data=x_sb[0:nt, g * H : (g + 1) * H],
                               reduce_op=nl.add, reduce_res=ss[0:nt, g : g + 1])
    rs = nl.ndarray((_P, hc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=rs[0:nt, :], op=nl.rsqrt, data=ss[0:nt, :], scale=1.0 / H, bias=eps_sb[0:nt, :])
    xv = x_sb.reshape((_P, hc, _P, S))  # [n, g, p, j]
    if fsm == 1:
        dg = nl.ndarray((_P, hc, _P), dtype=nl.float32, buffer=nl.sbuf)
        rb_ps = nl.ndarray((_P, hc, _P), dtype=nl.float32, buffer=nl.psum)
        for r0 in grs:  # per granule: ones^T @ diag(rs) over the granule's partitions (the row split's per-program matmul)
            nisa.tensor_tensor(dst=dg[r0 : r0 + G_, :, 0:G_],
                               data1=ident_f[r0 : r0 + G_, r0 : r0 + G_].expand_dim(1).broadcast(1, hc),
                               data2=rs[r0 : r0 + G_, :].expand_dim(2).broadcast(2, G_), op=nl.multiply)
            nisa.nc_matmul(dst=rb_ps[:, :, r0 : r0 + G_], stationary=ones[r0 : r0 + G_, :],
                           moving=dg[r0 : r0 + G_, :, 0:G_], accumulate=False)
        rstd_b = nl.ndarray((_P, hc, _P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=rstd_b[:, :, 0:nt], src=rb_ps[:, :, 0:nt])

        for g in range(hc):
            for j0 in range(0, S, 4):
                xT_ps = nl.ndarray((_P, 4, _P), dtype=nl.float32, buffer=nl.psum)
                for jj in range(4):
                    for r0 in grs:  # per granule: identity transpose over the granule's partitions
                        nisa.nc_matmul(dst=xT_ps[:, jj, r0 : r0 + G_], stationary=xv[r0 : r0 + G_, g, :, j0 + jj],
                                       moving=ident[r0 : r0 + G_, r0 : r0 + G_], accumulate=False)
                for jj in range(4):
                    nisa.scalar_tensor_tensor(
                        dst=nrm[:, g, j0 + jj, 0:nt], data=xT_ps[:, jj, 0:nt],
                        op0=nl.multiply, operand0=w1_sb[:, g, j0 + jj : j0 + jj + 1],
                        op1=nl.multiply, operand1=rstd_b[:, g, 0:nt])
    # normed in token layout (up_sum 1: no 1/hc here): fs 1 this program's features, fs 2 all features
    for g in range(hc):
        xw = nl.ndarray((_P, PW * S), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=xw.reshape((_P, PW, S))[0:nt], data=w1_tv[0:nt, :, g, :],
                                  op0=nl.add, operand0=1.0, op1=nl.multiply,
                                  operand1=xv[0:nt, g, pw0 : pw0 + PW, :])
        ts_eng = nisa.engine.vector if (tsm == 1 and g % 2 == 1) else nisa.engine.scalar
        nisa.tensor_scalar(dst=nrm_tok[0:nt, g, :], data=xw[0:nt, :], op0=nl.multiply,
                           operand0=rs[0:nt, g : g + 1], engine=ts_eng)
    if fsm == 2:  # normed^T = PE transpose-mode transposes of the token-layout normed (bf16 in, bf16 PSUM out)
        ntv = nrm_tok.reshape((_P, hc, _P, S))  # [n, g, p, j]
        for g in range(hc):
            for j0 in range(0, S, 4):
                nT_ps = nl.ndarray((_P, 4, _P), dtype=nl.bfloat16, buffer=nl.psum)
                for jj in range(4):
                    nisa.nc_transpose(dst=nT_ps[:, jj, 0:nt], data=ntv[0:nt, g, :, j0 + jj], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=nrm[:, g, j0 : j0 + 4, 0:nt], src=nT_ps[:, :, 0:nt])

    # ---- down | inject (token stationary, weights moving), all rows ------------------------------------------------
    d_ps = nl.ndarray((_P, RW), dtype=nl.float32, buffer=nl.psum)
    for g in range(hc):
        wd_sb = nl.ndarray((_P, S, RW), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wd_sb[:, :, 0:R], src=wd_t.ap(pattern=[[S * R, _P], [R, S], [1, R]], offset=g * H * R))
        nisa.tensor_copy(dst=wd_sb[:, :, R:RW], src=inj_sb[:, g])
        for j in range(S):
            s = g * S + j
            nisa.nc_matmul(dst=d_ps[0:nt, :], stationary=nrm[:, g, j, 0:nt], moving=wd_sb[:, j, :],
                           accumulate=(s > 0))

    # ---- h = silu(bf16(d) / hc) -> h^T; inject = 2 sigmoid(bf16(logit) / hc) -> HBM (own granules) ---------------
    hT = nl.ndarray((_P, NRT, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
    d_bf = nl.ndarray((_P, RW), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=d_bf[0:nt, :], src=d_ps[0:nt, :])
    h_tok = nl.ndarray((_P, R), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.activation(dst=h_tok[0:nt, :], op=nl.silu, data=d_bf[0:nt, 0:R], scale=1.0 / hc)
    wsig = nl.ndarray((_P, hc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=wsig[0:nt, :], op=nl.sigmoid, data=d_bf[0:nt, R:RW], scale=1.0 / hc)
    w_bf = nl.ndarray((_P, hc), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=w_bf[0:nt, :], data=wsig[0:nt, :], op0=nl.multiply, operand0=2.0)
    nisa.dma_copy(dst=w_out[w_lo : w_lo + n_per, :], src=w_bf[w_lo : w_lo + n_per, :])
    if fsm == 1:
        hT_ps = nl.ndarray((_P, NRT, _P), dtype=nl.float32, buffer=nl.psum)
        for rt, rows in rts:
            for r0 in grs:  # per granule
                nisa.nc_matmul(dst=hT_ps[0:rows, rt, r0 : r0 + G_],
                               stationary=h_tok[r0 : r0 + G_, rt * _P : rt * _P + rows],
                               moving=ident[r0 : r0 + G_, r0 : r0 + G_], accumulate=False)
    else:  # transpose mode, all rows
        hT_ps = nl.ndarray((_P, NRT, _P), dtype=nl.bfloat16, buffer=nl.psum)
        for rt, rows in rts:
            nisa.nc_transpose(dst=hT_ps[0:rows, rt, 0:nt], data=h_tok[0:nt, rt * _P : rt * _P + rows],
                              engine=nisa.engine.tensor)
    for rt, rows in rts:
        nisa.tensor_copy(dst=hT[0:rows, rt, 0:nt], src=hT_ps[0:rows, rt, 0:nt])

    # ---- up (tokens stationary, Wup moving), this program's features of every stream -> read -> mean_g -------------
    # up_sum 1 / up_mul 0: bf16 up output, bf16 sigmoid, bf16 product (Vector), PE mix with diag(1/hc)
    # accumulated over g = 0..hc-1 in PSUM, one bf16 rounding. The mix of a granule has its OWN PSUM tile (one
    # accumulation group per tile: on the device, several accumulate=False -> True groups at different offsets of one
    # PSUM tile lose the first matmul of every group but the last; the simulator does not show it). So the items run
    # chunk-major ((g, ci) for ci, for g) and a chunk's mix is issued once its hc products exist (FS_LAG items later).
    n_c = _ceil_div(F, _UPC)
    mixed_sb = nl.ndarray((_P, F), dtype=nl.bfloat16, buffer=nl.sbuf)
    wups = {}
    ups = {}
    qs = {}
    items = [(g, ci) for ci in range(n_c) for g in range(hc)]

    def issue_up(i):
        g, ci = items[i]
        if g not in wups:
            wup_sb = nl.ndarray((_P, NRT, F), dtype=nl.bfloat16, buffer=nl.sbuf)
            for rt, rows in rts:
                nisa.dma_copy(dst=wup_sb[0:rows, rt, :],
                              src=wup_t[rt * _P : rt * _P + rows, g * H + f0 : g * H + f0 + F])
            wups[g] = wup_sb
        c0 = ci * _UPC
        cw = min(_UPC, F - c0)
        up_ps = nl.ndarray((_P, _UPC), dtype=nl.float32, buffer=nl.psum)
        for rt, rows in rts:
            nisa.nc_matmul(dst=up_ps[0:nt, 0:cw], stationary=hT[0:rows, rt, 0:nt],
                           moving=wups[g][0:rows, rt, c0 : c0 + cw], accumulate=(rt > 0))
        ups[i] = up_ps

    def finish(i):
        g, ci = items[i]
        c0 = ci * _UPC
        cw = min(_UPC, F - c0)
        up_ps = ups.pop(i)
        rd = nl.ndarray((_P, _UPC), dtype=nl.bfloat16, buffer=nl.sbuf)
        if up_cp == 0:
            nisa.tensor_copy(dst=rd[0:nt, 0:cw], src=up_ps[0:nt, 0:cw])
        else:
            cp_eng = (nisa.engine.vector if up_cp == 1 else nisa.engine.scalar if up_cp == 2 else
                      (nisa.engine.scalar if i % 2 == 0 else nisa.engine.vector))
            nisa.tensor_copy(dst=rd[0:nt, 0:cw], src=up_ps[0:nt, 0:cw], engine=cp_eng)
        nisa.activation(dst=rd[0:nt, 0:cw], op=nl.sigmoid, data=rd[0:nt, 0:cw])
        q = nl.ndarray((_P, _UPC), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=q[0:nt, 0:cw], data1=rd[0:nt, 0:cw], data2=nrm_tok[0:nt, g, tf0 + c0 : tf0 + c0 + cw],
                           op=nl.multiply, engine=nisa.engine.vector)
        qs[(g, ci)] = q

    def mix(ci):
        c0 = ci * _UPC
        cw = min(_UPC, F - c0)
        for r0 in grs:  # per granule: diag(1/hc) over the granule's partitions, its own PSUM tile
            mix_ps = nl.ndarray((_P, _UPC), dtype=nl.float32, buffer=nl.psum)
            for g in range(hc):
                nisa.nc_matmul(dst=mix_ps[r0 : r0 + G_, 0:cw], stationary=quarter[r0 : r0 + G_, r0 : r0 + G_],
                               moving=qs[(g, ci)][r0 : r0 + G_, 0:cw], accumulate=(g > 0))
            nisa.tensor_copy(dst=mixed_sb[r0 : r0 + G_, c0 : c0 + cw], src=mix_ps[r0 : r0 + G_, 0:cw])
        for g in range(hc):
            qs.pop((g, ci))

    pend = []  # (index of the chunk's last item, chunk)
    for i in range(len(items)):
        issue_up(i)
        finish(i)
        g, ci = items[i]
        if g == hc - 1:
            pend.append((i, ci))
        while pend and pend[0][0] <= i - FS_LAG:
            mix(pend.pop(0)[1])
    for _, ci in pend:
        mix(ci)
    nisa.dma_copy(dst=mixed[0:N, f0 : f0 + F], src=mixed_sb[0:nt, :])
    return mixed, w_out
