# SPDX-License-Identifier: Apache-2.0
# The static slot loop with out-of-range-skipped expert DMAs follows the pattern of TrnRT (RunanywhereAI/trnrt,
# Apache-2.0) commit 0633bf3, trnrt/kernels/moe_dedupe.py (moe_tiles_pairs_v1) and trnrt/kernels/shell.py
# (dma_slot, kernel_rev); the code here is written for Gemma 4's BF16 GeGLU experts and is not copied.
"""Selective decode MoE for Gemma 4 26B-A4B: only the local experts that a valid token routed to are read.

Opt-in decode path of ``moe.py`` (``GEMMA4_MOE_DECODE=sel``), in place of ``NF.moe_tkg``. Unlike ``moe_tkg``, whose
selective mode stops below ``T * K / E = 1`` (16 tokens at top-8 of 128), it reads only the routed experts at every
``T`` up to 128: the experts that several tokens share are read once. Per rank (``E_L`` local experts, intermediate
``I`` per rank; with the I-sharded TP layout of ``moe.py`` every rank holds all experts: ``E_L = E``, rank 0):

    out[t] = sum_{e local, routed} a[t, e] * down_e(gelu_tanh(x[t] @ gate_e) * (x[t] @ up_e))    (POST_SCALE)

Inputs are those of the current call: ``x [T, H]`` bf16, ``gate_up_w [E_L, H, 2, I]`` bf16, ``down_w [E_L, I, H]``
bf16, the dense affinities of all experts ``aff [T, E]`` (bf16, 0 outside the top-k; rows of padding tokens must be
0), ``rank_id [1, 1]`` int32 (the expert-group index, a runtime tensor: 0 when ``E_L = E``). Output: this rank's un-reduced partial ``[T, H]`` bf16.

Kernel structure (all static code, no runtime control flow):
  1. Plan, on chip: the local affinities ``aT [E_L, T]`` (one DMA at the runtime rank offset), the routed flags,
     their exclusive prefix count and from it the slot matrix ``M [E_L, S]`` (``M[e, s] = 1`` iff ``e`` is the
     ``s``-th routed local expert). Slot ids ``sid[s]`` and slot affinities ``A[t, s] = a[t, sid[s]]`` are two small
     matmuls by ``M`` (each output is one bf16 value times 1.0: exact). Empty slots get ``sid = E_L``.
  2. ``S = n_slots(T)`` static slots, split by parity over the LNC programs. A slot's weights come by hardware DGE
     at the runtime offset ``sid[s]``; ``oob_mode=skip`` drops the transfer of an empty slot, so an empty slot
     costs no HBM traffic (its static compute still runs, on whatever its ring buffer holds, times ``A = 0``).
     NaN safety: every ring buffer is written with real weights before an empty slot can read it (the first slot
     of each program is always loaded: an empty first slot is pointed at a real expert with ``A = 0``; the gate/up
     ring is no deeper than one slot's chunks; the second down buffer is zeroed once).
  3. Per slot: gate/up ``[T, I]`` (x stationary, weights moving, fp32 PSUM), ``gelu_tanh(g) * u`` rounded to bf16
     once, PE transposes to ``[I, T]``, down ``[T, H]`` in fp32 PSUM, ``acc_parity += A[:, s] * y`` in fp32.
  4. ``out = bf16(acc_even + acc_odd)``; at LNC 2 each program owns one parity and the halves are exchanged with
     ``nki.lnc.sendrecv`` (fp32). The design intent is that grid 1 and grid 2 give the same bits.

``emulate()`` states this arithmetic in torch. It is not a bit-exact model of the compiled kernel: in
``nki.simulate`` the kernel differs from it on 0 - 0.24 % of output elements (T = 1 - 32, test inputs). Away from zero
each difference is at most one bf16 rounding step of the element (max abs about 1e-3 at |y| about 0.13); the few
larger relative differences (up to 9 elements per case) are on near-zero outputs (|y| <= 1.4e-3, under 2 % of the
output RMS), where the fp32 sums cancel. In absolute terms every difference is <= 1.8 bf16 steps of the output RMS and
||d|| / ||y|| <= 1.7e-4. ``test_nki_simulate_error_ratio`` bounds this. Error against an fp32 reference, as a ratio to the error of the torch BF16 experts (three-way ratio R):

- 26B-A4B at TP 4 (``moe.py``: E_L = 128, I = 176, H 3072 padded), ``nki.simulate``, T = 1 - 32: R 0.48 - 0.55, no
  NaN, padding rows and the padded H columns exactly 0.
- 26B-A4B at expert parallel 4 (E_L = 32, I = 704, H 2816), ``nki.simulate``, T = 1 - 32: R 0.52 - 0.58; on trn2 with
  real weights (LNC 2): R <= 0.772, padding rows exactly 0.

Padding rows: with all-zero affinities a row routes to no expert, so it costs no weight traffic. On the ``sel`` path
``moe.py`` zeroes the affinities of decode padding rows (``zero_padding_rows`` with ``token_valid_from_slots`` of the
layer's ``slot_mapping``); otherwise a padding row that carries top-k affinities would be routed like a real token
(its output is discarded, but it adds weight reads and raises the routed-expert count at large padded buckets).
"""

import zlib

import torch

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
except ImportError:  # CPU-only environments: emulate() and the helpers still work
    nki = None

P = 128
PSUM_F = 512  # fp32 elements per PSUM bank (NeuronCore-v3)
GU_CHUNK = 2  # H row-groups (of 128 partitions) per gate/up weight DMA: 2 x 2I bf16 = 5.5 KiB per partition
GU_RING = 8  # gate/up chunk buffers (<= chunks per slot, see the NaN-safety note)
MAX_TOKENS = 128


def n_slots(T: int, num_local_experts: int, top_k: int, npg: int = 2) -> int:
    """Static slot count: every routed local expert fits (at most min(E_L, T * top_k)), rounded up to npg."""
    s = min(num_local_experts, T * top_k)
    return max(npg, -(-s // npg) * npg)


def _ranges(n: int, step: int):
    return [(lo, min(step, n - lo)) for lo in range(0, n, step)]


SBUF_PARTITION_BYTES = 192 * 1024  # trn2: 24 MiB SBUF over 128 partitions
SBUF_BUDGET = SBUF_PARTITION_BYTES  # sbuf_bytes over-counts (not all tiles live at once), so no extra margin


def sbuf_bytes(T: int, H: int, I: int, E_L: int) -> int:
    """Upper bound of the kernel's SBUF use per partition: every tile is allocated on all 128 partitions, so a tile
    costs its free size times the dtype size; the sum assumes all tiles live at once and S = E_L (the largest slot
    count). At the 26B-A4B TP 4 shape (H 3072, I 176, E_L 128, T 128) this is about 89 KiB; the expert-parallel 4 shape (H 2816,
    I 704, E_L 32), which compiled and ran on trn2, about 158 KiB. It grows with I through
    the gate/up ring (GU_RING x GU_CHUNK x 2I bf16) and the two down buffers (2 x ceil(I / 128) x H bf16): at I = 2048,
    H = 3072 those two alone need 128 + 192 KiB, more than the 192 KiB partition, so such shapes fall back (``moe.py``
    then takes the moe_tkg or torch path) instead of failing in the compiler."""
    HJ, S, NIT, hw = H // P, E_L, -(-I // P), H // 2
    GR = min(GU_RING, max(1, HJ // GU_CHUNK))
    f32_cols = (
        hw + T + 1 + 1 + E_L + 1 + S + S + S + 1 + S + S + 2 * H + PSUM_F
    )  # rcv, plan, A, acc x 2, gl
    bf16_cols = (
        T
        + 1
        + E_L
        + S
        + 1
        + T * HJ
        + GR * GU_CHUNK * 2 * I
        + 2 * NIT * H
        + I
        + NIT * T
        + hw
        + H
    )
    i32_cols = 1 + E_L + S + 1 + S
    return 4 * f32_cols + 2 * bf16_cols + 4 * i32_cols


def supported(T: int, H: int, I: int, E_L: int) -> bool:
    return (
        1 <= T <= MAX_TOKENS
        and H % P == 0
        and (H // P) % GU_CHUNK == 0
        and I <= 4 * PSUM_F
        and E_L <= P
        and sbuf_bytes(T, H, I, E_L) <= SBUF_BUDGET
    )


if nki is not None:

    @nki.jit
    def moe_sel_decode_kernel(
        x, gate_up_w, down_w, aff, rank_id, n_slots: int, rev: int = 0, mutate: int = 0
    ):
        """See the module docstring. ``rev``: the kernel-source CRC (compile-cache key). ``mutate``: negative
        controls for the checking ladder (0 = served form; 1 = slot ids off by one; 2 = affinity ignored)."""
        T, H = x.shape
        E_L, _, _, I = gate_up_w.shape
        E_tot = aff.shape[1]
        EP = E_tot // E_L
        S = n_slots
        HJ = H // P  # h = p * HJ + j
        NGU = HJ // GU_CHUNK
        GR = min(GU_RING, NGU)
        NIT = -(-I // P)  # intermediate tiles of 128 (the last may be partial)
        I_LAST = I - (NIT - 1) * P
        bf16, f32, i32 = nl.bfloat16, nl.float32, nl.int32
        # Small SBUF tiles are allocated on all 128 partitions and used through a [0:rows] view: instructions with two
        # SBUF inputs need equal base partitions, and the allocator may place a few-partition tile at any base.
        if nl.program_ndim() != 0:
            npg, pid = nl.num_programs(axes=0), nl.program_id(axis=0)
        else:
            npg, pid = 1, 0
        NQ = S // npg  # slots of this program: s = pid + npg * q
        hw = H // 2
        T2 = T + (T % 2)

        out = nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm)
        if (
            npg == 2
        ):  # allocated before any program-id dependent code (same in both traces)
            rcv = nl.ndarray((P, hw), dtype=f32, buffer=nl.sbuf)[0:T]

        # ---- 1. plan --------------------------------------------------------------------------------------------
        rk = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[0:1]
        nisa.dma_copy(dst=rk, src=rank_id)
        aT = nl.ndarray((P, T), dtype=bf16, buffer=nl.sbuf)[
            0:E_L
        ]  # aT[e, t] = aff[t, rank * E_L + e]
        nisa.dma_copy(
            dst=aT,
            src=aff.reshape((T, EP, E_L)).ap(
                pattern=[[1, E_L], [E_tot, T]],
                offset=0,
                scalar_offset=rk,
                indirect_dim=1,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        nz = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)[0:E_L]
        nisa.tensor_scalar(dst=nz, data=aT, op0=nl.not_equal, operand0=0.0)
        cnt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[0:E_L]
        nisa.tensor_reduce(dst=cnt, op=nl.add, data=nz, axis=1)
        act_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[
            0:E_L
        ]  # 1.0 iff a token routed to local expert e
        nisa.tensor_scalar(dst=act_f, data=cnt, op0=nl.greater, operand0=0.0)
        act_b = nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf)[0:E_L]
        nisa.tensor_copy(dst=act_b, src=act_f)
        tri_i = nl.ndarray((P, E_L), dtype=i32, buffer=nl.sbuf)[0:E_L]  # c - p
        nisa.iota(dst=tri_i, pattern=[[1, E_L]], offset=0, channel_multiplier=-1)
        tri = nl.ndarray((P, E_L), dtype=bf16, buffer=nl.sbuf)[
            0:E_L
        ]  # tri[e', e] = [e' < e]
        nisa.tensor_scalar(dst=tri, data=tri_i, op0=nl.greater, operand0=0)
        pos_ps = nl.ndarray(
            (E_L, 1), dtype=f32, buffer=nl.psum
        )  # routed experts before e
        nisa.nc_matmul(dst=pos_ps, stationary=tri, moving=act_b, accumulate=False)
        pos = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[0:E_L]
        nisa.tensor_copy(dst=pos, src=pos_ps)
        s_i = nl.ndarray((P, S), dtype=i32, buffer=nl.sbuf)[0:E_L]
        nisa.iota(dst=s_i, pattern=[[1, S]], offset=0, channel_multiplier=0)
        s_f = nl.ndarray((P, S), dtype=f32, buffer=nl.sbuf)[0:E_L]
        nisa.tensor_copy(dst=s_f, src=s_i)
        sel = nl.ndarray((P, S), dtype=bf16, buffer=nl.sbuf)[
            0:E_L
        ]  # M[e, s] = act[e] * [pos[e] == s]
        nisa.tensor_scalar(
            dst=sel,
            data=s_f,
            op0=nl.equal,
            operand0=pos,
            op1=nl.multiply,
            operand1=act_f,
        )
        ecol_i = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[0:E_L]
        nisa.iota(dst=ecol_i, pattern=[[0, 1]], offset=-E_L, channel_multiplier=1)
        ecol = nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf)[0:E_L]  # e - E_L
        nisa.tensor_copy(dst=ecol, src=ecol_i)
        sid_ps = nl.ndarray((1, S), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=sid_ps, stationary=ecol, moving=sel, accumulate=False)
        sid_f = nl.ndarray((P, S), dtype=f32, buffer=nl.sbuf)[
            0:1
        ]  # E_L + sum_e (e - E_L) M[e, s]: E_L when empty
        nisa.tensor_scalar(dst=sid_f, data=sid_ps, op0=nl.add, operand0=float(E_L))
        if mutate == 1:  # negative control: every routed slot reads the next expert
            nisa.tensor_scalar(
                dst=sid_f,
                data=sid_f,
                op0=nl.add,
                operand0=1.0,
                op1=nl.minimum,
                operand1=float(E_L),
            )
        # the first slot of each program always loads (an empty one reads expert E_L - 1 with A = 0)
        nisa.tensor_scalar(
            dst=sid_f[:, 0:npg],
            data=sid_f[:, 0:npg],
            op0=nl.minimum,
            operand0=float(E_L - 1),
        )
        sid = nl.ndarray((P, S), dtype=i32, buffer=nl.sbuf)[0:1]
        nisa.tensor_copy(dst=sid, src=sid_f)
        a_ps = nl.ndarray(
            (T, S), dtype=f32, buffer=nl.psum
        )  # A[t, s] = a[t, sid[s]] (0 for empty slots)
        nisa.nc_matmul(dst=a_ps, stationary=aT, moving=sel, accumulate=False)
        A = nl.ndarray((P, S), dtype=f32, buffer=nl.sbuf)[0:T]
        if mutate == 2:  # negative control: affinity ignored (1.0 on every routed slot)
            nisa.tensor_scalar(dst=A, data=a_ps, op0=nl.not_equal, operand0=0.0)
        else:
            nisa.tensor_copy(dst=A, src=a_ps)

        # ---- inputs and buffers -----------------------------------------------------------------------------------
        xs = nl.ndarray(
            (P, T, HJ), dtype=bf16, buffer=nl.sbuf
        )  # xs[p, t, j] = x[t, p * HJ + j]
        nisa.dma_copy(
            dst=xs,
            src=x.ap(pattern=[[HJ, P], [H, T], [1, HJ]], offset=0),
            dge_mode=nisa.dge_mode.none,
        )
        gu_ring = [
            nl.ndarray((P, GU_CHUNK * 2 * I), dtype=bf16, buffer=nl.sbuf)
            for _ in range(GR)
        ]
        dn_ring = [
            nl.ndarray((P, NIT, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)
        ]
        if (
            NQ > 1
        ):  # the second down buffer is first written by slot q = 1, which may be empty: zero it once
            nisa.memset(dst=dn_ring[1], value=0.0, engine=nisa.engine.gpsimd)
        acc = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)[
            0:T
        ]  # this program's parity (npg 2) or the even slots
        acc2 = (
            nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)[0:T] if npg == 1 else None
        )  # odd slots at grid 1

        def slot_of(q):
            return pid + npg * q

        def sid_ap(s):
            return sid.ap(pattern=[[S, 1], [1, 1]], offset=s)

        def load_gu(g):
            q, c = divmod(g, NGU)
            nisa.dma_copy(
                dst=gu_ring[g % GR],
                src=gate_up_w.ap(
                    pattern=[[HJ * 2 * I, P], [1, GU_CHUNK * 2 * I]],
                    offset=c * GU_CHUNK * 2 * I,
                    scalar_offset=sid_ap(slot_of(q)),
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )

        def load_dn(q):
            buf, e = dn_ring[q % 2], sid_ap(slot_of(q))
            if NIT > 1:
                nisa.dma_copy(
                    dst=buf[:, 0 : NIT - 1, :],
                    src=down_w.ap(
                        pattern=[[H, P], [P * H, NIT - 1], [1, H]],
                        offset=0,
                        scalar_offset=e,
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                    dge_mode=nisa.dge_mode.hwdge,
                )
            nisa.dma_copy(
                dst=buf[0:I_LAST, NIT - 1, :],
                src=down_w.ap(
                    pattern=[[H, I_LAST], [1, H]],
                    offset=(NIT - 1) * P * H,
                    scalar_offset=e,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )

        n_gu = NQ * NGU
        load_dn(0)
        for g in range(GR - 1):
            load_gu(g)

        gate_r = _ranges(I, PSUM_F)
        out_r = _ranges(H, PSUM_F)
        for q in range(NQ):
            s = slot_of(q)
            if q + 1 < NQ:
                load_dn(q + 1)
            # ---- gate / up: [T, I] each, contraction over H in HJ row-groups --------------------------------------
            g_ps = [nl.ndarray((T, w), dtype=f32, buffer=nl.psum) for _, w in gate_r]
            u_ps = [nl.ndarray((T, w), dtype=f32, buffer=nl.psum) for _, w in gate_r]
            for c in range(NGU):
                g = q * NGU + c
                if g + GR - 1 < n_gu:
                    load_gu(g + GR - 1)
                buf = gu_ring[g % GR]
                for jj in range(GU_CHUNK):
                    j = c * GU_CHUNK + jj
                    base = jj * 2 * I
                    for k, (lo, w) in enumerate(gate_r):
                        nisa.nc_matmul(
                            dst=g_ps[k],
                            stationary=xs[:, :, j],
                            moving=buf[:, base + lo : base + lo + w],
                            accumulate=(j > 0),
                        )
                        nisa.nc_matmul(
                            dst=u_ps[k],
                            stationary=xs[:, :, j],
                            moving=buf[:, base + I + lo : base + I + lo + w],
                            accumulate=(j > 0),
                        )
            # ---- GeGLU, one bf16 rounding ---------------------------------------------------------------------------
            inter = nl.ndarray((P, I), dtype=bf16, buffer=nl.sbuf)[0:T]
            for k, (lo, w) in enumerate(gate_r):
                gl = nl.ndarray((P, w), dtype=f32, buffer=nl.sbuf)[0:T]
                nisa.activation(dst=gl, op=nl.gelu_apprx_tanh, data=g_ps[k])
                nisa.tensor_tensor(
                    dst=inter[:, lo : lo + w], data1=gl, data2=u_ps[k], op=nl.multiply
                )
            # ---- [T, I] -> [I, T] (PE transposes, bit-exact) ------------------------------------------------------
            # bf16 PSUM: each tile's T columns start on a 4-byte boundary (T rounded up to even)
            pt = nl.ndarray((P, NIT, T2), dtype=bf16, buffer=nl.psum)
            for c in range(NIT):
                rows = P if c < NIT - 1 else I_LAST
                nisa.nc_transpose(
                    dst=pt[0:rows, c, 0:T], data=inter[:, c * P : c * P + rows]
                )
            iT = nl.ndarray((P, NIT, T), dtype=bf16, buffer=nl.sbuf)
            if NIT > 1:
                nisa.tensor_copy(dst=iT[:, 0 : NIT - 1, :], src=pt[:, 0 : NIT - 1, 0:T])
            nisa.tensor_copy(
                dst=iT[0:I_LAST, NIT - 1, :], src=pt[0:I_LAST, NIT - 1, 0:T]
            )
            # ---- down [T, H] and the affinity-weighted accumulation (fp32) -----------------------------------------
            dbuf = dn_ring[q % 2]
            dst_acc = acc if (npg == 2 or s % 2 == 0) else acc2
            first = q < (1 if npg == 2 else 2)
            for lo, w in out_r:
                pd = nl.ndarray((T, w), dtype=f32, buffer=nl.psum)
                for c in range(NIT):
                    rows = P if c < NIT - 1 else I_LAST
                    nisa.nc_matmul(
                        dst=pd,
                        stationary=iT[0:rows, c, :],
                        moving=dbuf[0:rows, c, lo : lo + w],
                        accumulate=(c > 0),
                    )
                if first:
                    nisa.tensor_scalar(
                        dst=dst_acc[:, lo : lo + w],
                        data=pd,
                        op0=nl.multiply,
                        operand0=A[:, s : s + 1],
                    )
                else:
                    nisa.scalar_tensor_tensor(
                        dst=dst_acc[:, lo : lo + w],
                        data=pd,
                        op0=nl.multiply,
                        operand0=A[:, s : s + 1],
                        op1=nl.add,
                        operand1=dst_acc[:, lo : lo + w],
                    )

        # ---- 4. combine the two parities, round once ---------------------------------------------------------------
        if npg == 2:
            from nki import lnc

            oth = 1 - pid
            lnc.sendrecv(
                src=acc[:, oth * hw : (oth + 1) * hw],
                dst=rcv,
                send_to_rank=oth,
                recv_from_rank=oth,
            )
            o_h = nl.ndarray((P, hw), dtype=bf16, buffer=nl.sbuf)[0:T]
            if (
                pid == 0
            ):  # even + odd in both programs (fp32 add commutes: same bits as grid 1)
                nisa.tensor_tensor(dst=o_h, data1=acc[:, 0:hw], data2=rcv, op=nl.add)
            else:
                nisa.tensor_tensor(dst=o_h, data1=rcv, data2=acc[:, hw:H], op=nl.add)
            nisa.dma_copy(dst=out[:, pid * hw : (pid + 1) * hw], src=o_h)
            lnc.core_barrier(out, (0, 1))
        else:
            o_sb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[0:T]
            nisa.tensor_tensor(dst=o_sb, data1=acc, data2=acc2, op=nl.add)
            nisa.dma_copy(dst=out, src=o_sb)
        return out

else:
    moe_sel_decode_kernel = None


def kernel_rev() -> int:
    """CRC-32 of this module's source: passed as the kernel's static ``rev`` so that an edited kernel never reuses a
    stale NEFF (the compile-cache key hashes the graph, not the NKI source). 0 when the source file cannot be read."""
    path = globals().get("__file__")
    try:
        with open(path, "rb") as f:
            return zlib.crc32(f.read())
    except (
        TypeError,
        OSError,
    ):  # no readable source file (zip or frozen install): no source key
        return 0


# =============================================================================
# Torch side
# =============================================================================


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def emulate(
    x,
    gate_up_w,
    down_w,
    aff,
    rank: int,
    top_k: int,
    npg: int = 2,
    rounding: str = "kernel",
):
    """Torch statement of the kernel (CPU). x [T, H] bf16; gate_up_w [E_L, H, 2, I]; down_w [E_L, I, H];
    aff [T, E] bf16 (dense, 0 outside the top-k and on padding rows); rank: the expert-group index (int, 0 when E_L = E).

    rounding="kernel": the kernel's arithmetic (fp32 gate/up, gelu, one bf16 rounding of the GeGLU product, fp32 down,
    fp32 accumulation by slot parity, one final rounding). rounding="torch": the statements of
    ``torch_ops.geglu_experts_torch`` with the outputs of the experts the plan does not select replaced by 0 before
    the sum; it equals ``geglu_experts_torch`` (same affinities) bit for bit iff every skipped term is exactly 0 (the
    check that skipping unrouted experts drops nothing).
    rounding="fp32": the same selection in fp32 throughout (the three-way R reference)."""
    T, H = x.shape
    E_L, _, _, _I = gate_up_w.shape
    a = aff.reshape(T, -1, E_L)[:, rank].float()
    routed = [int(e) for e in torch.nonzero((a != 0).any(0)).flatten()]
    S = n_slots(T, E_L, top_k, npg)
    assert len(routed) <= S, (len(routed), S)
    if (
        rounding == "torch"
    ):  # geglu_experts_torch's statements; only the routed experts' outputs are kept
        gate = torch.einsum("th,ehi->eti", x, gate_up_w[:, :, 0, :])
        up = torch.einsum("th,ehi->eti", x, gate_up_w[:, :, 1, :])
        act = gelu_tanh(gate.float()).to(x.dtype) * up
        out = torch.einsum("eti,eih->eth", act, down_w)
        keep = torch.zeros(E_L, 1, 1, dtype=torch.bool)
        keep[routed] = True
        out = torch.where(keep, out, torch.zeros_like(out))
        return torch.einsum("eth,te->th", out.float(), a).to(x.dtype)
    accs = [
        torch.zeros(T, H, dtype=torch.float32),
        torch.zeros(T, H, dtype=torch.float32),
    ]
    if (
        rounding == "fp32"
    ):  # all-fp32 reference (same inputs, fp32 everywhere, fp32 result)
        x = x.float()
    xf = x.float()
    for s, e in enumerate(routed):
        g = xf @ gate_up_w[e, :, 0, :].float()
        u = xf @ gate_up_w[e, :, 1, :].float()
        inter = gelu_tanh(g) * u
        if rounding != "fp32":
            inter = inter.to(torch.bfloat16).float()
        y = inter @ down_w[e].float()
        accs[s % 2] += y * a[:, e : e + 1]
    return (accs[0] + accs[1]).to(torch.float32 if rounding == "fp32" else x.dtype)


def zero_padding_rows(aff: torch.Tensor, token_valid: torch.Tensor) -> torch.Tensor:
    """Zero the affinities of decode padding rows (``token_valid`` False), so they route to no expert and load no
    weights. Real rows are multiplied by 1 (unchanged bits)."""
    return aff * token_valid.reshape(-1, 1).to(aff.dtype)


def token_valid_from_slots(slot_mapping: torch.Tensor, block_size: int) -> torch.Tensor:
    """Decode rows that hold a real token. The runner pads a bucket's rows with slot NULL_BLOCK_ID (0, the null
    block; vllm_neuron worker ``neuron_input_build.NULL_BLOCK_ID``) or PAD_SLOT_ID (-1); a real token's slot lies in
    a block >= 1, so ``slot >= block_size``."""
    return slot_mapping >= block_size


def moe_sel_decode(x, gate_up_w, down_w, aff, rank_id, top_k: int, lnc: int):
    """The model's call: aff [T, E] dense float affinities (padding rows already zeroed) -> partial [T, H] bf16."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    T = x.shape[0]
    S = n_slots(T, gate_up_w.shape[0], top_k, lnc)
    return wrap_nki(moe_sel_decode_kernel)[lnc](
        x=x,
        gate_up_w=gate_up_w,
        down_w=down_w,
        aff=aff.to(x.dtype),
        rank_id=rank_id,
        n_slots=S,
        rev=_REV,
    )


_REV = kernel_rev()
