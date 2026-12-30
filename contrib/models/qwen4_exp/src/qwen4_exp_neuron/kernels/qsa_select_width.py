# SPDX-License-Identifier: Apache-2.0
# Modified from kernels/qsa_select.py (qsa_select_v1): the used width of every row tile taken from the caller.
"""QSA indexer: per-row top-k SET mask by bit bisection, NKI 0.8 (trn2), per-tile width from ``complete``.

Inputs as ``qsa_select_v1`` plus ``complete`` [N, 1] int32: the caller's number of complete blocks of each row.

Contract (the caller's, by construction): ``scores[r, j]`` is -inf for every j >= complete[r]. In the caller
(layers._qsa_cheap_scores) ``scores = torch.where(j < complete, scores, -inf)``, so this holds for every input.

Output: for every row r, columns j < W(tile of r) (W >= max complete of the tile, see below) hold v1's mask bit for
bit; columns >= W are NOT written (undefined). The only consumer, qsa_select_width.select_blocks_width, keeps
column j of row r only where j < complete[r] (``(sel | j == c) & (j <= c)``: j == c is forced on, j > c off), and
complete[r] <= max complete of the tile <= W, so its result equals qsa_prefill_v2.select_blocks bit for bit.

Why columns < W are v1's: under the contract every column j >= max complete of the tile holds -inf in every row of the
tile; such a column adds nothing to any count of v1 (every bisection candidate is > +0.0) and v1 never selects it. So
running v1's passes on columns [0, W) only gives v1's mask on those columns.

Per tile (128 rows): complete -> fp32 -> PE transpose (a bit-accurate data move) -> max over the rows ``cmax`` ->
``nch`` = max(1, #{c : 128 c < cmax}) = max(1, ceil(cmax / 128)) compute chunks of CH = 128 columns and ``nd`` =
max(1, ceil(cmax / dch)) DMA chunks of dch columns (exact small-integer counts in fp32). The scores are loaded on
columns [0, nd * dch) only (a dynamic-count DMA: software DGE), v1's passes run on [0, nch * CH) (nd * dch >= nch * CH),
and the mask is stored on [0, nd * dch) (oc = 0; the columns [nch * CH, nd * dch) carry unwritten SBUF, >= cmax) or,
with oc = 1, the tile is zeroed first and stored on all nb columns (as qsa_select_v1). pf = 1 loads the next tile
(its width and its scores, second buffer) before the passes of the current one.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil

P_TILE = 128  # rows per tile = SBUF partitions
N_BITS = 31  # int32 bit patterns of values >= +0.0 use bits 30..0; the sign bit is 0
CH = 128  # compute chunk (columns)
DCH = 512  # default DMA chunk (columns): 2 KB fp32 descriptors per partition
PF = 1  # default: load the next tile first (faster on device than pf 0)


@nki.jit
def qsa_select_width(scores, complete, k=512, dch: int = DCH, oc: int = 0, pf: int = PF):
    """``qsa_select_v1`` with the width of every tile from ``complete`` (see the module docstring).

    Args:
        scores: HBM [N, nb] float32, -inf at j >= complete[row]. N % (128 * programs) == 0, nb % dch == 0.
        complete: HBM [N, 1] int32.
        k: compile-time int, 1 <= k <= nb.
        dch: DMA chunk (columns), a multiple of 128 dividing nb.
        oc: 0 = store [0, nd * dch) only (columns beyond undefined); 1 = zero the tile and store all nb columns.
        pf: 1 = load the next tile before the passes of the current one (two score buffers).

    Returns:
        mask: HBM [N, nb] uint8, 1 = selected, 0 = not selected (oc 0: defined on columns < W of each tile only).
    """
    n_rows, nb = scores.shape
    kernel_assert(scores.dtype == nl.float32, f"scores must be float32, got {scores.dtype}")
    kernel_assert(tuple(complete.shape) == (n_rows, 1) and complete.dtype == nl.int32,
                  f"complete must be int32 [N, 1], got {complete.dtype} {complete.shape}")
    kernel_assert(dch % CH == 0 and nb % dch == 0, f"nb={nb} must be a multiple of dch={dch} (a multiple of {CH})")
    kernel_assert(oc in (0, 1) and pf in (0, 1), "oc / pf choice")
    kernel_assert(isinstance(k, int) and 1 <= k <= nb, f"k must be an int in [1, nb={nb}], got {k}")
    kernel_assert(nb < 65536, f"nb must be < 65536 (uint16 cumsum), got {nb}")
    n_xb = 2 if pf else 1
    # x (fp32) per buffer + flag (uint8) + cumsum (uint16) + out (uint8)
    kernel_assert((4 * n_xb + 4) * nb <= nl.tile_size.sbuf_fmax_bytes, f"nb={nb} pf={pf} does not fit SBUF")

    n_programs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
    program = nl.program_id(axis=0) if nl.program_ndim() != 0 else 0
    n_tiles = div_ceil(n_rows, P_TILE)
    kernel_assert(n_rows % P_TILE == 0, f"N must be a multiple of {P_TILE}, got {n_rows}")
    kernel_assert(n_tiles % n_programs == 0,
                  f"N/{P_TILE}={n_tiles} row tiles must split evenly over {n_programs} programs")
    tiles_per_program = n_tiles // n_programs
    n_ch = nb // CH
    n_dc = nb // dch

    mask = nl.ndarray((n_rows, nb), dtype=nl.uint8, buffer=nl.shared_hbm)

    # chunk starts: 128 c (compute) and dch c (DMA), fp32 on one partition
    st_i = nl.ndarray((1, n_ch), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=st_i, pattern=[[CH, n_ch]], offset=0, channel_multiplier=0)
    st_c = nl.ndarray((1, n_ch), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=st_c, src=st_i)
    sd_i = nl.ndarray((1, n_dc), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=sd_i, pattern=[[dch, n_dc]], offset=0, channel_multiplier=0)
    st_d = nl.ndarray((1, n_dc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=st_d, src=sd_i)

    xbufs = [nl.ndarray((P_TILE, nb), dtype=nl.float32, buffer=nl.sbuf) for _ in range(n_xb)]

    def load(lt):
        """Width and scores of local tile lt -> (row0, x tile, nch, nd)."""
        row0 = (program * tiles_per_program + lt) * P_TILE
        c_i = nl.ndarray((P_TILE, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=c_i, src=complete[row0:row0 + P_TILE, 0:1])
        c_f = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=c_f, src=c_i)  # exact (complete < 2^24)
        cT_ps = nl.ndarray((1, P_TILE), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=cT_ps, data=c_f, engine=nisa.engine.tensor)
        cmax = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=cmax, op=nl.maximum, data=cT_ps, axis=1)
        counts = []
        for st, n in ((st_c, n_ch), (st_d, n_dc)):
            lt_sb = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.sbuf)
            cnt = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            # number of chunk starts < cmax = ceil(cmax / chunk) for cmax >= 0, at most n
            nisa.tensor_scalar_reduce(dst=lt_sb, data=st, op0=nl.less, operand0=cmax, reduce_op=nl.add, reduce_res=cnt)
            nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.maximum, operand0=1.0)  # at least one chunk
            cnt_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=cnt_i, src=cnt)  # an exact integer
            counts.append(nisa.scalar_load(cnt_i))
        nch, nd = counts
        x_sb = xbufs[lt % n_xb]
        nisa.dma_copy(dst=x_sb.ap(pattern=[[nb, P_TILE], [dch, nd], [1, dch]], offset=0),
                      src=scores.ap(pattern=[[nb, P_TILE], [dch, nd], [1, dch]], offset=row0 * nb))
        return row0, x_sb, nch, nd

    def passes(row0, x_sb, nch, nd):
        flag_sb = nl.ndarray((P_TILE, nb), dtype=nl.uint8, buffer=nl.sbuf)
        out_sb = nl.ndarray((P_TILE, nb), dtype=nl.uint8, buffer=nl.sbuf)
        if oc == 1:
            nisa.memset(dst=out_sb, value=0, engine=nisa.engine.gpsimd)

        def dyn(t):  # columns [0, nch * CH) of a [128, nb] SBUF tile; every operand from the same nch object
            return t.ap(pattern=[[nb, P_TILE], [CH, nch], [1, CH]], offset=0)

        x_d = dyn(x_sb)
        flag_d = dyn(flag_sb)

        count_sb = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        reject_bit_sb = nl.ndarray((P_TILE, 1), dtype=nl.int32, buffer=nl.sbuf)
        cand_a = nl.ndarray((P_TILE, 1), dtype=nl.int32, buffer=nl.sbuf)
        cand_b = nl.ndarray((P_TILE, 1), dtype=nl.int32, buffer=nl.sbuf)
        thr_sb = nl.ndarray((P_TILE, 1), dtype=nl.int32, buffer=nl.sbuf)

        # ---- 31-step bisection on the bit pattern (v1's instructions, columns [0, W)) ----
        nisa.memset(dst=cand_a, value=1 << (N_BITS - 1))
        cur, nxt = cand_a, cand_b
        for bit in range(N_BITS - 1, -1, -1):
            nisa.tensor_scalar_reduce(
                dst=flag_d, data=x_d, op0=nl.greater_equal, operand0=cur.view(nl.float32),
                reduce_op=nl.add, reduce_res=count_sb,
            )
            nisa.tensor_scalar(
                dst=reject_bit_sb, data=count_sb, op0=nl.less, operand0=float(k),
                op1=nl.multiply, operand1=float(1 << bit),
            )
            if bit > 0:
                nisa.scalar_tensor_tensor(
                    dst=nxt, data=reject_bit_sb, op0=nl.bitwise_or, operand0=1 << (bit - 1),
                    op1=nl.bitwise_xor, operand1=cur,
                )
                cur, nxt = nxt, cur
            else:
                nisa.tensor_tensor(dst=thr_sb, data1=cur, data2=reject_bit_sb, op=nl.bitwise_xor)
        thr_f = thr_sb.view(nl.float32)

        # ---- mask (v1's instructions, columns [0, W)) ----
        n_gt_sb = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(
            dst=flag_d, data=x_d, op0=nl.greater, operand0=thr_f, reduce_op=nl.add, reduce_res=n_gt_sb,
        )
        need_sb = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=need_sb, data=n_gt_sb, op0=nl.multiply, operand0=-1.0, op1=nl.add,
                           operand1=float(k))
        eq_rank_sb = nl.ndarray((P_TILE, nb), dtype=nl.uint16, buffer=nl.sbuf)
        eq_d = dyn(eq_rank_sb)
        nisa.tensor_scalar_cumulative(
            dst=eq_d, src=x_d, op0=nl.equal, op1=nl.add, imm0=thr_f,
            reduce_cmd=nisa.reduce_cmd.reset_reduce,
        )
        nisa.tensor_scalar(dst=eq_d, data=eq_d, op0=nl.less_equal, operand0=need_sb)
        nisa.scalar_tensor_tensor(
            dst=eq_d, data=x_d, op0=nl.equal, operand0=thr_f, op1=nl.multiply, operand1=eq_d,
        )
        nisa.tensor_tensor(dst=dyn(out_sb), data1=flag_d, data2=eq_d, op=nl.add)
        if oc == 1:
            nisa.dma_copy(dst=mask[row0:row0 + P_TILE, 0:nb], src=out_sb)
        else:
            nisa.dma_copy(dst=mask.ap(pattern=[[nb, P_TILE], [dch, nd], [1, dch]], offset=row0 * nb),
                          src=out_sb.ap(pattern=[[nb, P_TILE], [dch, nd], [1, dch]], offset=0))

    if pf:
        cur_t = load(0)
        for lt in range(tiles_per_program):
            nxt_t = load(lt + 1) if lt + 1 < tiles_per_program else None
            passes(*cur_t)
            cur_t = nxt_t
    else:
        for lt in range(tiles_per_program):
            passes(*load(lt))

    return mask
