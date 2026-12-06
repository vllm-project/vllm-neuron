# SPDX-License-Identifier: Apache-2.0
"""Full-attention decode over the real context of each row: one item of 128 cache blocks at a time.

The attention_tkg kernel reads the padded shape (batch bucket x context bucket). This kernel reads the blocks
that hold cached tokens only. The caller (`vllm_neuron/functional/attention/attention_decode_ragged.py`) cuts the
context of each row into items of 128 blocks (8192 tokens at a block of 64), in the order of the rows. Item k goes
to program k % G of the grid. A program runs dynamic loops over its items (the loop counts are device values), so
the time follows the sum of the real context lengths, and a padded row (no cached token) costs nothing.

For each item, the program:

- reads the item record (the offset of its 128 block IDs in the table, the first q column of its row, the
  number of valid tokens of the item and its slot) and its 128 block IDs. Block position p of the item goes to
  partition p.
- reads the HQ q columns of the row and the K and V rows of the 128 blocks (an indirect DMA; a block ID of -1 is
  not read). Token t of block position p is token p * BL + t of the item. The q columns of a row are the q heads
  of each of its S new tokens (HQ = S * q heads, S = 1 in a decode step). All cached tokens of a row come before
  its new tokens, so all q columns of the row attend to the same cached tokens.
- transposes K on the Tensor Engine (head dimension on the partitions) and computes the scores of each token and
  q column (K stationary, q moving), with fp32 accumulation. The scores of TPP tokens go to one PSUM tile of at
  most 512 fp32 values.
- sets the scores of the tokens at or after the valid count to -inf, takes the maximum m of each q column over
  the item, P = exp(score - m) in bf16, the sum s of P (bf16 P, fp32 sum) and O = P @ V (fp32 accumulation).
- writes the partial result (O not normalized, m, s) of the item to the entry of its slot (row, item of the row)
  in one output tensor.

The caller merges the partial results of the items of each row with the new tokens of the row (flash attention
merge in fp32, with the causal mask among the new tokens) and divides by the sum. The new tokens are not read
from the cache.

Each item is independent of the others, so the loops carry no softmax state. Each iteration ends when all its
DMAs are done, so the DMA of an item overlaps the compute of the items before it in the same iteration only. The
main loop does U items in each iteration. Then a loop of U / 2 items, a loop of U / 4 items, ... and a loop of one
item run once or not at all, for the remaining items. There are three K buffers and two V buffers. The transpose of
K goes back to the K buffer of the item (K^T of token t takes the place of K of token t), so the program reads K of
item u + 3 when the scores of item u are done, and V of item u + 2 when P @ V of item u is done. The Tensor Engine
order is T0 QK0 T1 QK1 PV0 T2 QK2 PV1 ..., so the softmax of an item overlaps the transposes of the next item.
The compiler needs a write before the loop for a DMA that skips entries in the loop (NCC_IGCA103). The V buffers
are set to 0 before the loops, so a skipped V entry holds finite values (V of an earlier item, or 0), and its P is
0. The K buffers get a small write only: a skipped K entry can hold any value, and its score is -inf.

The persistent NKI cache key hashes the source of the kernel function only, so this file has no helper
functions outside the kernel. Change `revision` when the kernel changes.
"""

import nki
import nki.isa as nisa
import nki.language as nl

P_MAX = 128


@nki.jit
def attention_decode_ragged(
    q_t: nl.ndarray,  # (D, B * HQ) bf16 q, times the softmax scale. Column b * HQ + j is q column j of row b
    k_cache: nl.ndarray,  # (NBLK, 1, BL, D) bf16 key cache
    v_cache: nl.ndarray,  # (NBLK, 1, BL, D) bf16 value cache
    table: nl.ndarray,  # (R * 128, 1) int32 block IDs: 128 IDs for each slot (row, item of the row), -1 = do not read
    meta: nl.ndarray,  # (G, U * (NJ + 1), 4) int32 item records: [table offset, first q column, valid tokens, slot]
    trips: nl.ndarray,  # (1, NL) int32 iterations of each loop (the same for all programs)
    num_q_heads=3,  # HQ, the q columns of a row (q heads x new tokens of the row)
    items_per_iter=4,
    num_q_groups=1,  # QG: the softmax runs on QG groups of HQ / QG q columns, over one load and transpose of K
    revision=12,
):
    """Compute the partial attention result of each item.

    Records U * j to U * j + U - 1 of a program are the items of iteration j of the main loop (NJ rows of U
    records). The last U records hold the items of the other loops: U / 2 records for the loop of U / 2 items,
    then U / 4 records, ..., then one record for the loop of one item, then one unused record.

    Returns part (R, HQ, D + 2) f32, one entry for each slot. Slot r = b * NF + f is item f of row b. For each q
    column j, part[r, j, 0:D] is the output that is not normalized, part[r, j, D] is the maximum score m and
    part[r, j, D + 1] is the sum of exp(score - m). The program of the item writes the entry of its slot. The
    entries of the slots with no item are not written.

    With num_q_groups QG > 1, the scores, the softmax and P @ V of an item run for each group of HQ / QG
    consecutive q columns in turn, with the same K^T and V tiles. So HQ x BL can be more than the scores that one
    pass holds (for example 24 q columns at a block of 64: 4 new tokens x 6 q heads with DCP 2).
    """
    D = k_cache.shape[3]
    BL = k_cache.shape[2]
    NBLK = k_cache.shape[0]
    H = num_q_heads
    QG = num_q_groups
    HG = H // QG  # q columns of one softmax group
    BH = q_t.shape[1]
    G = meta.shape[0]
    U = items_per_iter
    NJ = meta.shape[1] // U - 1  # rows of the main loop
    ND = D // P_MAX
    R = table.shape[0] // P_MAX
    TH = (
        BL * HG
    )  # score columns of an item and group: token t, q column h of the group at column t * HG + h
    TPP = BL  # tokens in one score PSUM tile (at most 512 fp32 values)
    while TPP * HG > 512:
        TPP = TPP // 2
    NPS = BL // TPP  # score PSUM tiles of an item
    W = D + 2  # one entry of a slot and a q head: O, m, s
    TPG = 4  # K transposes for each PSUM tile
    NTP = 4  # PSUM tiles for the K transposes
    NQ = 4  # DMA chunks of K for each item
    TQ = BL // NQ  # tokens of each block in one chunk
    NL = trips.shape[1]
    assert k_cache.shape[1] == 1 and v_cache.shape[1] == 1, (
        "The ragged kernel needs one KV head"
    )
    assert ND * P_MAX == D and q_t.shape[0] == D, (
        "The ragged kernel needs a head dimension that is a multiple of 128"
    )
    assert H <= P_MAX and TPP * NPS == BL and D <= 512, (
        "The q columns and the output must fit one PSUM bank"
    )
    assert QG >= 1 and HG * QG == H, "num_q_groups must divide num_q_heads"
    assert TQ * NQ == BL and TQ % TPG == 0, (
        "The block length must be a multiple of NQ * TPG"
    )
    assert U >= 1 and (U & (U - 1)) == 0 and 2 ** (NL - 1) == U, (
        "items_per_iter must be a power of 2"
    )
    assert meta.shape[1] == U * (NJ + 1) and meta.shape[2] == 4, (
        "meta must have U * (NJ + 1) records"
    )
    assert nl.num_programs(axes=0) == G, (
        "The grid must have one program for each item list"
    )
    pid = nl.program_id(axis=0)

    # One output tensor: with three output tensors, a consumer in the same graph read the wrong tensor on the
    # device.
    part = nl.ndarray((R, H, W), dtype=nl.float32, buffer=nl.shared_hbm)
    kc = k_cache.reshape((NBLK, BL * D))
    vc = v_cache.reshape((NBLK, BL * D))

    # Constants. tok[p, t * HG + h] = p * BL + t, the token index of the score column in the item.
    tok = nl.ndarray((P_MAX, TH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=tok, pattern=[[1, BL], [0, HG]], offset=0, channel_multiplier=BL)
    ones = nl.ndarray((P_MAX, 1), dtype=q_t.dtype, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)

    # Three K buffers and two V buffers: block position p on partition p, (token, d) on the free axis. After the
    # transposes, K buffer column t * D + c * 128 + p' of partition d holds K[block p', token t, c * 128 + d].
    NKB, NVB = 3, 2
    kbuf, vbuf = [], []
    for x in nl.static_range(NKB):
        kbuf.append(nl.ndarray((P_MAX, BL * D), dtype=k_cache.dtype, buffer=nl.sbuf))
        nisa.memset(dst=kbuf[x][0:P_MAX, 0:1], value=0.0, engine=nisa.gpsimd_engine)
    for x in nl.static_range(NVB):
        vbuf.append(nl.ndarray((P_MAX, BL * D), dtype=v_cache.dtype, buffer=nl.sbuf))
        nisa.memset(dst=vbuf[x], value=0.0, engine=nisa.vector_engine)

    # The iteration count of each loop. All programs run the same counts: the loop of a program waits for the
    # other program in each iteration, so unequal counts do not end.
    trips_sb = nl.ndarray((1, NL), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=trips_sb, src=trips.ap(pattern=[[NL, 1], [1, NL]], offset=0))
    n_iter = []
    for li in nl.static_range(NL):
        n_iter.append(nisa.register_alloc())
        nisa.register_load(n_iter[li], trips_sb[0:1, li : li + 1])

    def iteration(n, view, base, j):
        # Do n items. Their records are at element `base` of `view` (shape (G, rows, n * 4)), row j.
        # The PSUM tiles of the K transposes: NTP tiles for each loop iteration, shared by the transposes of the
        # iteration (with one PSUM tile for each transpose, some copies read the wrong transpose on the device).
        # They are allocated in the loop body, not before the loop: neuronx-cc 2.29 rejects a PSUM tile that
        # lives across the loop (NCC_IBIR092, "Live-in/Live-out MemoryLocation ... not allocated to DRAM"). The
        # matmul tiles are also allocated in the loop body: the compiler sets their accumulate flags for each
        # iteration (the NKI simulator also needs a new tile).
        tp_ps = []
        for x in nl.static_range(NTP):
            tp_ps.append(
                nl.ndarray((P_MAX, TPG * P_MAX), dtype=k_cache.dtype, buffer=nl.psum)
            )
        recs = nl.ndarray((1, n * 4), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=recs,
            src=view.ap(
                pattern=[[n * 4, 1], [1, n * 4]],
                offset=base,
                scalar_offset=j,
                indirect_dim=1,
            ),
        )
        blk, nval, q_sb = [], [], []
        for u in nl.static_range(n):
            # The 128 block IDs, the valid token count (on all partitions) and the q heads of item u.
            blk.append(nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf))
            nisa.dma_copy(
                dst=blk[u],
                src=table.ap(
                    pattern=[[1, P_MAX], [1, 1]],
                    offset=0,
                    scalar_offset=recs[0:1, u * 4 : u * 4 + 1],
                    indirect_dim=0,
                ),
            )
            nval_i = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=nval_i,
                src=view.ap(
                    pattern=[[0, P_MAX], [1, 1]],
                    offset=base + u * 4 + 2,
                    scalar_offset=j,
                    indirect_dim=1,
                ),
            )
            nval.append(nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf))
            nisa.tensor_copy(dst=nval[u], src=nval_i, engine=nisa.vector_engine)
            q_sb.append(nl.ndarray((P_MAX, ND * H), dtype=q_t.dtype, buffer=nl.sbuf))
            for c in nl.static_range(ND):
                nisa.dma_copy(
                    dst=q_sb[u][0:P_MAX, c * H : (c + 1) * H],
                    src=q_t.ap(
                        pattern=[[BH, P_MAX], [1, H]],
                        offset=c * P_MAX * BH,
                        scalar_offset=recs[0:1, u * 4 + 1 : u * 4 + 2],
                        indirect_dim=1,
                    ),
                )

        def load_k(u):
            # K of the blocks of item u, in NQ chunks of TQ tokens, so the transposes start on the first chunk.
            for q in nl.static_range(NQ):
                nisa.dma_copy(
                    dst=kbuf[u % NKB][0:P_MAX, q * TQ * D : (q + 1) * TQ * D],
                    src=kc.ap(
                        pattern=[[BL * D, P_MAX], [1, TQ * D]],
                        offset=q * TQ * D,
                        vector_offset=blk[u],
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                )

        def load_v(u):
            nisa.dma_copy(
                dst=vbuf[u % NVB],
                src=vc.ap(
                    pattern=[[BL * D, P_MAX], [1, BL * D]],
                    offset=0,
                    vector_offset=blk[u],
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip,
            )

        def front(u):
            # K^T, the scores, the maximum m, P = exp(score - m) and the sum s of item u. TPG transposes go to one
            # PSUM tile, and one copy moves them back to the places of the K tiles that they come from. The copies
            # alternate between the Vector and the Scalar Engine.
            kb = kbuf[u % NKB]
            kb3 = kb.reshape_dim(1, [BL, D])
            for t0 in nl.static_range(0, BL, TPG):
                for c in nl.static_range(ND):
                    g = (t0 // TPG) * ND + c
                    tp = tp_ps[g % NTP]
                    for w in nl.static_range(TPG):
                        t = t0 + w
                        nisa.nc_transpose(
                            dst=tp[0:P_MAX, w * P_MAX : (w + 1) * P_MAX],
                            data=kb[
                                0:P_MAX, t * D + c * P_MAX : t * D + (c + 1) * P_MAX
                            ],
                        )
                    dst = kb3[0:P_MAX, t0 : t0 + TPG, c * P_MAX : (c + 1) * P_MAX]
                    src = tp.reshape_dim(1, [TPG, P_MAX])
                    if g % 2 == 0:
                        nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
                    else:
                        nisa.tensor_copy(dst=dst, src=src, engine=nisa.scalar_engine)

            sts = []
            for gq in nl.static_range(QG):
                sts.append(scores(u, kb, gq))
            return sts

        def scores(u, kb, gq):
            # The scores, the maximum m, P = exp(score - m) and the sum s of item u for the q columns of group gq.
            # Scores: qk[p, t * HG + h] = sum_d K[block p, token t, d] * q[gq * HG + h, d]. One accumulation group
            # for each token t, done before the next group starts. The compiler sets the accumulate flags: explicit flags
            # for several groups of one PSUM tile give wrong sums on the device. Token t goes to PSUM tile
            # t // TPP.
            qk_ps = []
            for i in nl.static_range(NPS):
                qk_ps.append(
                    nl.ndarray((P_MAX, TPP * HG), dtype=nl.float32, buffer=nl.psum)
                )
            for t in nl.static_range(BL):
                i, tt = t // TPP, t % TPP
                for c in nl.static_range(ND):
                    nisa.nc_matmul(
                        dst=qk_ps[i][0:P_MAX, tt * HG : (tt + 1) * HG],
                        stationary=kb[
                            0:P_MAX, t * D + c * P_MAX : t * D + (c + 1) * P_MAX
                        ],
                        moving=q_sb[u][
                            0:P_MAX, c * H + gq * HG : c * H + (gq + 1) * HG
                        ],
                    )
            # -inf for the tokens at or after the valid count.
            msk = nl.ndarray((P_MAX, TH), dtype=nl.uint8, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=msk,
                data=tok,
                op0=nl.less,
                operand0=nval[u][0:P_MAX, 0:1],
                engine=nisa.vector_engine,
            )
            qk = nl.ndarray((P_MAX, TH), dtype=nl.float32, buffer=nl.sbuf)
            if NPS == 1:
                nisa.select_reduce(
                    dst=qk, predicate=msk, on_true=qk_ps[0], on_false=float("-inf")
                )
            else:
                for i in nl.static_range(NPS):
                    c0, c1 = i * TPP * HG, (i + 1) * TPP * HG
                    nisa.select_reduce(
                        dst=qk[0:P_MAX, c0:c1],
                        predicate=msk[0:P_MAX, c0:c1],
                        on_true=qk_ps[i],
                        on_false=float("-inf"),
                    )

            # The maximum of each q column over the item: over the tokens of a partition, then over the partitions.
            pmax = nl.ndarray((P_MAX, HG), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(
                dst=pmax,
                op=nl.maximum,
                data=qk.reshape_dim(1, [BL, HG]).permute([0, 2, 1]),
                axis=[2],
                keepdims=False,
            )
            # A partition with masked tokens only has -inf. Use a finite value for the transpose.
            nisa.tensor_scalar(
                dst=pmax,
                data=pmax,
                op0=nl.maximum,
                operand0=-3.0e38,
                engine=nisa.vector_engine,
            )
            pmax_t = nl.ndarray((HG, P_MAX), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=pmax_t, data=pmax)
            m_sb = nl.ndarray((HG, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(
                dst=m_sb, op=nl.maximum, data=pmax_t, axis=[1], keepdims=True
            )
            m_bc = nl.ndarray((P_MAX, HG), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=m_bc, data=m_sb[0:HG, 0:1].broadcast(1, P_MAX))
            neg_m = nl.ndarray((P_MAX, HG), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=neg_m,
                data=m_bc,
                op0=nl.multiply,
                operand0=-1.0,
                engine=nisa.vector_engine,
            )

            # P = exp(score - m) in bf16 (0 for a masked token). For a few q columns, one exp for each column with
            # -m as the bias. For more q columns, one fp32 subtraction on the Vector Engine and one exp: each
            # instruction of the Scalar Engine has a large fixed time.
            p_bf = nl.ndarray((P_MAX, TH), dtype=q_t.dtype, buffer=nl.sbuf)
            p3 = p_bf.reshape_dim(1, [BL, HG])
            qk3 = qk.reshape_dim(1, [BL, HG])
            if HG <= 4:
                for h in nl.static_range(HG):
                    nisa.activation(
                        dst=p3.select(2, h),
                        op=nl.exp,
                        data=qk3.select(2, h),
                        bias=neg_m[0:P_MAX, h : h + 1],
                    )
            else:
                xm = nl.ndarray((P_MAX, TH), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(
                    dst=xm.reshape_dim(1, [BL, HG]),
                    data1=qk3,
                    data2=neg_m.expand_dim(1).broadcast(1, BL),
                    op=nl.add,
                )
                nisa.activation(dst=p_bf, op=nl.exp, data=xm)
            # The sum of P over the item: over the partitions (a matmul with ones), then over the tokens. With
            # NPS > 1, the matmuls of the NPS token groups accumulate in one PSUM tile.
            s_ps = nl.ndarray((1, TPP * HG), dtype=nl.float32, buffer=nl.psum)
            if NPS == 1:
                nisa.nc_matmul(dst=s_ps, stationary=ones, moving=p_bf)
            else:
                for i in nl.static_range(NPS):
                    nisa.nc_matmul(
                        dst=s_ps,
                        stationary=ones,
                        moving=p_bf[0:P_MAX, i * TPP * HG : (i + 1) * TPP * HG],
                    )
            s_sb = nl.ndarray((1, HG), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(
                dst=s_sb,
                op=nl.add,
                data=s_ps.reshape_dim(1, [TPP, HG]).permute([0, 2, 1]),
                axis=[2],
                keepdims=False,
            )
            return p_bf, m_sb, s_sb

        def back(u, sts):
            # O = P @ V of item u for each q column group (P of token t stationary, V of token t moving, accumulated
            # over the tokens), and the partial result of the item to the entry of its slot.
            vb = vbuf[u % NVB]
            for gq in nl.static_range(QG):
                p_bf, m_sb, s_sb = sts[gq]
                o_ps = nl.ndarray((HG, D), dtype=nl.float32, buffer=nl.psum)
                for t in nl.static_range(BL):
                    nisa.nc_matmul(
                        dst=o_ps,
                        stationary=p_bf[0:P_MAX, t * HG : (t + 1) * HG],
                        moving=vb[0:P_MAX, t * D : (t + 1) * D],
                    )
                s_t = nl.ndarray((HG, 1), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=s_t, data=s_sb)
                o_sb = nl.ndarray((HG, W), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(
                    dst=o_sb[0:HG, 0:D], src=o_ps, engine=nisa.scalar_engine
                )
                nisa.tensor_copy(
                    dst=o_sb[0:HG, D : D + 1], src=m_sb, engine=nisa.vector_engine
                )
                nisa.tensor_copy(
                    dst=o_sb[0:HG, D + 1 : W], src=s_t, engine=nisa.vector_engine
                )
                nisa.dma_copy(
                    dst=part.ap(
                        pattern=[[W, HG], [1, W]],
                        offset=gq * HG * W,
                        scalar_offset=recs[0:1, u * 4 + 3 : u * 4 + 4],
                        indirect_dim=0,
                    ),
                    src=o_sb,
                )

        # Program order (the DMA order): K0 K1 V0 K2 V1, then front(u), K of item u + 3, back(u - 1), V of item
        # u + 1. A DMA of K stays one item ahead of the DMA of V.
        load_k(0)
        if n > 1:
            load_k(1)
        load_v(0)
        if n > 2:
            load_k(2)
        if n > 1:
            load_v(1)
        st = []
        for u in nl.static_range(n):
            st.append(front(u))
            if u + NKB < n:
                load_k(u + NKB)
            if u >= 1:
                back(u - 1, st[u - 1])
                if u + 1 < n:
                    load_v(u + 1)
        back(n - 1, st[n - 1])

    # The main loop (U items in each iteration), then one loop for each smaller power of 2. The loop bodies run
    # in the fori_loop call, so the lambdas see the current values of the loop variables.
    main_view = meta.reshape((G, NJ + 1, U * 4))
    main_base = pid * (NJ + 1) * U * 4
    nl.fori_loop(0, n_iter[0], lambda j: iteration(U, main_view, main_base, j))
    off = NJ * U  # first record of the other loops
    for li in nl.static_range(1, NL):
        n = U >> li
        tail_view = meta.reshape((G, (NJ + 1) * U // n, n * 4))
        tail_base = (pid * (NJ + 1) * U + off) * 4
        nl.fori_loop(0, n_iter[li], lambda j: iteration(n, tail_view, tail_base, j))
        off = off + n
    return part
