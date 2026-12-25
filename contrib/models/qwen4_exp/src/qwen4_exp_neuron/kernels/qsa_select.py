# SPDX-License-Identifier: Apache-2.0
"""QSA indexer: exact per-row top-k SET mask by bit bisection, NKI 0.8 (trn2), v1.

Semantics are those of ``thr_select_ref`` in ../qsa_prefill_v2.py: for each row of an fp32 score matrix whose
entries are >= +0.0 or -inf, mark the k largest; ties at the k-th value are broken by the lowest column index; a row
with fewer than k finite entries selects every finite entry; -inf is never selected.

Each 128-row tile is read from HBM once and stays in SBUF for all 31 bisection passes and the final mask passes.
See the notes for the per-pass instruction sequence, SBUF budget and cost estimate.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil

P_TILE = 128  # rows per tile = SBUF partitions
N_BITS = 31  # int32 bit patterns of values >= +0.0 use bits 30..0; the sign bit is 0


@nki.jit
def qsa_select_v1(scores, k=512):
    """Per-row top-k set mask of an fp32 score matrix.

    Args:
        scores: HBM [N, nb] float32. Every value is >= +0.0 or -inf. N % (128 * programs) == 0, nb % 128 == 0.
        k: compile-time int, 1 <= k <= nb.

    Returns:
        mask: HBM [N, nb] uint8, 1 = selected, 0 = not selected (view it as torch.bool on the host side).

    Notes:
        Bisection: thr = 0; for b in 30..0: cand = thr | (1 << b); if count(x >= cand) >= k: thr = cand.
        Non-negative fp32 values order like their int32 bit patterns, so thr ends as the bit pattern of the k-th
        largest value (or 0 when fewer than k values are finite and >= 0, see README). The compare runs in fp32 on
        the SBUF tile against the per-partition candidate reinterpreted (bitcast) as fp32.
        Mask: (x > thr) | ((x == thr) & (inclusive cumsum of (x == thr) <= k - count(x > thr))).
        LNC: the row tiles are split evenly across the programs of axis 0 (whole number per program).
    """
    n_rows, nb = scores.shape
    kernel_assert(scores.dtype == nl.float32, f"scores must be float32, got {scores.dtype}")
    kernel_assert(nb % P_TILE == 0, f"nb must be a multiple of {P_TILE}, got {nb}")
    kernel_assert(isinstance(k, int) and 1 <= k <= nb, f"k must be an int in [1, nb={nb}], got {k}")
    kernel_assert(nb < 65536, f"nb must be < 65536 (uint16 cumsum), got {nb}")
    # x (fp32) + gt/junk (uint8) + cumsum (uint16) = 7 bytes per element per partition
    kernel_assert(7 * nb <= nl.tile_size.sbuf_fmax_bytes, f"nb={nb} does not fit SBUF (7 * nb bytes per partition)")

    n_programs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
    program = nl.program_id(axis=0) if nl.program_ndim() != 0 else 0
    n_tiles = div_ceil(n_rows, P_TILE)
    kernel_assert(n_rows % P_TILE == 0, f"N must be a multiple of {P_TILE}, got {n_rows}")
    kernel_assert(n_tiles % n_programs == 0,
                  f"N/{P_TILE}={n_tiles} row tiles must split evenly over {n_programs} programs")
    tiles_per_program = n_tiles // n_programs

    mask = nl.ndarray((n_rows, nb), dtype=nl.uint8, buffer=nl.shared_hbm)

    for local_tile in range(tiles_per_program):
        row0 = (program * tiles_per_program + local_tile) * P_TILE

        # ---- load the tile once ----
        x_sb = nl.ndarray((P_TILE, nb), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=scores[row0:row0 + P_TILE, 0:nb])

        # 0/1 compare results; the bisection passes only need their row sums, the final pass keeps (x > thr) here
        flag_sb = nl.ndarray((P_TILE, nb), dtype=nl.uint8, buffer=nl.sbuf)
        count_sb = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        reject_bit_sb = nl.ndarray((P_TILE, 1), dtype=nl.int32, buffer=nl.sbuf)
        # two candidate buffers, ping-pong (no in-place bitvec update)
        cand_a = nl.ndarray((P_TILE, 1), dtype=nl.int32, buffer=nl.sbuf)
        cand_b = nl.ndarray((P_TILE, 1), dtype=nl.int32, buffer=nl.sbuf)
        thr_sb = nl.ndarray((P_TILE, 1), dtype=nl.int32, buffer=nl.sbuf)

        # ---- 31-step bisection on the bit pattern ----
        nisa.memset(dst=cand_a, value=1 << (N_BITS - 1))  # cand for bit 30 = 0 | (1 << 30)
        cur, nxt = cand_a, cand_b
        for bit in range(N_BITS - 1, -1, -1):
            # count(x >= cand) per row, fp32 compare against the bitcast candidate (VectorE, the only big op)
            nisa.tensor_scalar_reduce(
                dst=flag_sb, data=x_sb, op0=nl.greater_equal, operand0=cur.view(nl.float32),
                reduce_op=nl.add, reduce_res=count_sb,
            )
            # reject_bit = (count < k) << bit, as an int32 (0 or 2**bit; exact through fp32 for bit <= 30)
            nisa.tensor_scalar(
                dst=reject_bit_sb, data=count_sb, op0=nl.less, operand0=float(k),
                op1=nl.multiply, operand1=float(1 << bit),
            )
            if bit > 0:
                # next cand = (cand ^ reject_bit) | (1 << (bit - 1)); the bits are disjoint, so xor == or here
                nisa.scalar_tensor_tensor(
                    dst=nxt, data=reject_bit_sb, op0=nl.bitwise_or, operand0=1 << (bit - 1),
                    op1=nl.bitwise_xor, operand1=cur,
                )
                cur, nxt = nxt, cur
            else:
                nisa.tensor_tensor(dst=thr_sb, data1=cur, data2=reject_bit_sb, op=nl.bitwise_xor)
        thr_f = thr_sb.view(nl.float32)

        # ---- mask ----
        # flag = (x > thr), n_gt = row sum
        n_gt_sb = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(
            dst=flag_sb, data=x_sb, op0=nl.greater, operand0=thr_f, reduce_op=nl.add, reduce_res=n_gt_sb,
        )
        # need = k - n_gt (how many entries equal to thr are taken, lowest index first)
        need_sb = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=need_sb, data=n_gt_sb, op0=nl.multiply, operand0=-1.0, op1=nl.add,
                           operand1=float(k))
        # eq_rank = inclusive cumsum of (x == thr) along the row (uint16: exact for nb < 65536)
        eq_rank_sb = nl.ndarray((P_TILE, nb), dtype=nl.uint16, buffer=nl.sbuf)
        nisa.tensor_scalar_cumulative(
            dst=eq_rank_sb, src=x_sb, op0=nl.equal, op1=nl.add, imm0=thr_f,
            reduce_cmd=nisa.reduce_cmd.reset_reduce,
        )
        # take = (eq_rank <= need), in place
        nisa.tensor_scalar(dst=eq_rank_sb, data=eq_rank_sb, op0=nl.less_equal, operand0=need_sb)
        # take = (x == thr) * take, in place
        nisa.scalar_tensor_tensor(
            dst=eq_rank_sb, data=x_sb, op0=nl.equal, operand0=thr_f, op1=nl.multiply, operand1=eq_rank_sb,
        )
        # mask = (x > thr) + take (disjoint 0/1 sets)
        nisa.tensor_tensor(dst=flag_sb, data1=flag_sb, data2=eq_rank_sb, op=nl.add)
        nisa.dma_copy(dst=mask[row0:row0 + P_TILE, 0:nb], src=flag_sb)

    return mask
