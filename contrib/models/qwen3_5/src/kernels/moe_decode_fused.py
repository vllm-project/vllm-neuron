# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 MoE decode block in one NKI kernel.

Per layer and rank, for T <= 16 decode tokens:
  post-attention RMSNorm (zero-centred weight, passed as ``1 + w``)
  -> router: logits over all experts, top-k, softmax renormalised over the top-k
  -> the rank's routed experts that any token selected (FP8 weights, one FP32 scale per
     output row, BF16 activations)
  -> + the rank's shard of the shared expert, times ``sigmoid(x . shared_expert_gate)``.
The output is the rank's partial ``[T, H]``; the caller all-reduces it.

Layouts. On the contraction side the hidden dimension is split ``h = p * H1 + k`` (p =
partition, H1 = H / 128), so every gate/up weight DMA is one long contiguous run per
partition (a partition owns H1 consecutive rows). The down output is ``h = j * 128 + p``
(contiguous 128x128 stationary blocks of the ``[I, H]`` down weight). Gate/up contract H with the activations as the
stationary operand (``[128, T]``) and the weights streaming; down contracts I with the
weights stationary, so its output ``[h, t]`` has h on partitions, where the per-row FP8
scale is a per-partition operand and the accumulation over experts is a 128-lane op.

Router. ``router_wT`` is ``[H, E_all]`` with this rank's experts in its first ``E_L``
columns (a per-rank column rotation done at load time), so the local affinities are a
static slice. Top-k is the k-th largest logit as a threshold (``max8`` twice for k > 8),
and the weights are ``exp(l - max)`` over the selected experts, normalised: the same as
softmax over every expert, top-k, divide by the top-k sum.

LNC = 2: each core computes half of the router logits and they exchange halves; each core
then runs its own half of the local experts (and half of the shared expert's width), and a
final exchange sums the two partial outputs; each core stores half of H.

Hit experts. Each core packs the local experts of its half that any token routed to
(prefix sums by matmul with a triangular matrix) and loops over them at runtime
(``nl.fori_loop``), two per iteration so one expert's weight DMAs overlap the other's
matmuls; each iteration handles slots 0 and 1 and shifts the expert list and the affinity
columns left by two, so all access patterns in the loop body are static. The two cores of
an LNC must run the same trip count (different counts hang the device), so both run the
larger one; the extra slots hold expert 0 with zero affinity.

With T <= 32 the x-stationary projections (router, gate/up, shared expert) run four
matmuls side by side in the PE array's column groups.
"""

import os

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
# Expert weights are addressed by a runtime index: hardware descriptor generation
# (QWEN3_5_FUSED_DGE=sw keeps the software path for comparison).
_DGE = {} if os.environ.get("QWEN3_5_FUSED_DGE", "hw") == "sw" else dict(dge_mode=nisa.dge_mode.hwdge)


def _iota(dst, rows, cols, channel_multiplier):
    """``dst[p, j] = j + channel_multiplier * p`` (fp32)."""
    nisa.iota(dst[0:rows, 0:cols], pattern=[[1, cols]], offset=0, channel_multiplier=channel_multiplier)


@nki.jit
def moe_decode_fused(
    hidden,
    gamma,
    router_wT,
    gate_up_w,
    down_w,
    gate_up_scale,
    down_scale,
    shared_gate_w,
    shared_up_w,
    shared_down_w,
    shared_gate_vec,
    top_k=10,
    eps=1e-6,
):
    """Args:
    hidden [T, H] bf16: residual before ``post_attention_layernorm``.
    gamma [1, H] fp32: ``1 + post_attention_layernorm.weight``.
    router_wT [H, E_all] bf16: router weight, this rank's experts first.
    gate_up_w [E_L, H, 2, I] fp8, down_w [E_L, I, H] fp8: the rank's experts.
    gate_up_scale [E_L, 2, I] fp32, down_scale [E_L, H] fp32: per-output-row scales.
    shared_gate_w, shared_up_w [H, S] bf16, shared_down_w [S, H] bf16: shared expert shard.
    shared_gate_vec [1, H] bf16: ``shared_expert_gate`` weight.
    Returns [T, H] bf16.
    """
    T, H = hidden.shape
    EA = router_wT.shape[1]
    E, _, _, I = gate_up_w.shape
    S = shared_gate_w.shape[1]
    H1 = H // P
    NI = I // P
    n_prg = nl.num_programs(axes=0)
    pid = nl.program_id(axis=0)
    other = 1 - pid
    EH = EA // n_prg  # router columns per core
    EC = E // n_prg  # local experts per core
    SC = S // n_prg  # shared expert width per core
    e0 = pid * EC
    s0 = pid * SC
    KB = 512 // T  # down output h-tiles per PSUM bank
    n_kb = (H1 + KB - 1) // KB
    assert T <= 16 and H % P == 0 and I % P == 0 and E % n_prg == 0 and S % n_prg == 0 and (E // n_prg) % 2 == 0
    assert 8 < top_k <= 16 or top_k <= 8

    out = nl.ndarray((T, H), dtype=hidden.dtype, buffer=nl.shared_hbm)
    # Trn2's FP8 matmul operand type; the checkpoint was requantised to +-240, where the
    # e4m3fn bytes coming from torch mean the same values.
    w_dt = nl.float8_e4m3 if "float8" in str(gate_up_w.dtype) else gate_up_w.dtype

    # ---- loads that do not depend on the input: router half, shared expert, gamma ----
    rw = nl.ndarray((P, H1, EH), dtype=router_wT.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=rw[0:P, 0:H1, 0:EH],
                  src=router_wT.ap(pattern=[[H1 * EA, P], [EA, H1], [1, EH]], offset=pid * EH))
    gm = nl.ndarray((P, H1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gm[0:P, 0:H1], src=gamma.ap(pattern=[[H1, P], [1, H1]], offset=0))
    # shared gate | up | gate vector side by side: one matmul per k
    S2 = 2 * S + 1
    shw = nl.ndarray((P, H1, S2), dtype=shared_gate_w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=shw[0:P, 0:H1, 0:S], src=shared_gate_w.ap(pattern=[[H1 * S, P], [S, H1], [1, S]], offset=0))
    nisa.dma_copy(dst=shw[0:P, 0:H1, S : 2 * S],
                  src=shared_up_w.ap(pattern=[[H1 * S, P], [S, H1], [1, S]], offset=0))
    nisa.dma_copy(dst=shw[0:P, 0:H1, 2 * S : S2], src=shared_gate_vec.ap(pattern=[[H1, P], [1, H1], [1, 1]], offset=0))
    shd = nl.ndarray((P, H), dtype=shared_down_w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=shd[0:SC, 0:H], src=shared_down_w.ap(pattern=[[H, SC], [1, H]], offset=s0 * H))

    # ---- constants ----
    ones = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones[0:P, 0:P], value=1.0)
    diff = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    _iota(diff, P, P, -1)  # j - p
    ident = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ident[0:P, 0:P], data=diff[0:P, 0:P], op0=nl.equal, operand0=0.0)
    upper = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)  # [e', e] = e' < e
    nisa.tensor_scalar(dst=upper[0:P, 0:P], data=diff[0:P, 0:P], op0=nl.greater, operand0=0.0)
    jrow = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    _iota(jrow, P, P, 0)  # j
    pcol = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(pcol[0:P, 0:1], pattern=[[0, 1]], offset=0, channel_multiplier=1)  # p

    # Projections of the normalised activations: stationary xk[:, k, :] ([128, T]),
    # K-accumulated over H1 tiles. With T <= 32 four matmuls run side by side in the
    # PE array's column groups (each into its own 32-partition PSUM group), summed after.
    CT = 4 if T <= 32 else 1

    def _proj(shape, moving_of_k, out_sb):
        ps = nl.ndarray((P,) + shape, dtype=nl.float32, buffer=nl.psum)
        free = tuple(slice(0, n) for n in shape)
        for k in range(H1):
            c = k % CT
            if CT > 1:
                nisa.nc_matmul(dst=ps[(slice(32 * c, 32 * c + T),) + free], stationary=xk[0:P, k, 0:T],
                               moving=moving_of_k(k), tile_position=(0, 32 * c), tile_size=(P, 32),
                               accumulate=(k >= CT))
            else:
                nisa.nc_matmul(dst=ps[(slice(0, T),) + free], stationary=xk[0:P, k, 0:T],
                               moving=moving_of_k(k), accumulate=(k > 0))
        dst = out_sb[(slice(0, T),) + free]
        nisa.tensor_copy(dst=dst, src=ps[(slice(0, T),) + free])
        for c in range(1, min(CT, H1)):
            nisa.tensor_tensor(dst=dst, data1=dst, data2=ps[(slice(32 * c, 32 * c + T),) + free], op=nl.add)

    # ---- input, transposed by the DMA: xt[p, t, k] = hidden[t, p * H1 + k] ----
    xt = nl.ndarray((P, T, H1), dtype=hidden.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xt[0:P, 0:T, 0:H1], src=hidden.ap(pattern=[[H1, P], [H, T], [1, H1]], offset=0))

    # ---- RMSNorm: fp32 math, bf16 result ----
    sq = nl.ndarray((P, T, H1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=sq[0:P, 0:T, 0:H1], op=nl.square, data=xt[0:P, 0:T, 0:H1])
    ssp = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ssp[0:P, 0:T], op=nl.add, data=sq[0:P, 0:T, 0:H1], axis=2)
    ss_ps = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ss_ps[0:P, 0:T], stationary=ones[0:P, 0:P], moving=ssp[0:P, 0:T])
    rr = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rr[0:P, 0:T], data=ss_ps[0:P, 0:T], op0=nl.multiply, operand0=1.0 / H,
                       op1=nl.add, operand1=eps)
    nisa.activation(dst=rr[0:P, 0:T], op=nl.rsqrt, data=rr[0:P, 0:T])
    xs = nl.ndarray((P, T, H1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xs[0:P, 0:T, 0:H1], data1=xt[0:P, 0:T, 0:H1],
                       data2=rr[0:P, 0:T].expand_dim(2).broadcast(2, H1), op=nl.multiply)
    xn = nl.ndarray((P, T, H1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xn[0:P, 0:T, 0:H1], data1=xs[0:P, 0:T, 0:H1],
                       data2=gm[0:P, 0:H1].expand_dim(1).broadcast(1, T), op=nl.multiply)
    # k-major copy, so every matmul's stationary [128, T] is contiguous
    xk = nl.ndarray((P, H1, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for t in range(T):
        nisa.tensor_copy(dst=xk[0:P, 0:H1, t], src=xn[0:P, t, 0:H1])

    # ---- router: this core's half of the logits, then exchange ----
    mine = nl.ndarray((P, EH), dtype=nl.float32, buffer=nl.sbuf)
    _proj((EH,), lambda k: rw[0:P, k, 0:EH], mine)
    lg = nl.ndarray((P, EA), dtype=nl.float32, buffer=nl.sbuf)
    if n_prg == 1:
        nisa.tensor_copy(dst=lg[0:T, 0:EA], src=mine[0:T, 0:EA])
    else:
        theirs = nl.ndarray((P, EH), dtype=nl.float32, buffer=nl.sbuf)
        nisa.sendrecv(src=mine[0:T, 0:EH], dst=theirs[0:T, 0:EH], send_to_rank=other, recv_from_rank=other,
                      pipe_id=0)
        nisa.tensor_copy(dst=lg[0:T, pid * EH : pid * EH + EH], src=mine[0:T, 0:EH])
        nisa.tensor_copy(dst=lg[0:T, other * EH : other * EH + EH], src=theirs[0:T, 0:EH])

    # ---- top-k threshold, renormalised softmax weights of this core's local experts ----
    m8 = nl.ndarray((P, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.max8(dst=m8[0:T, 0:8], src=lg[0:T, 0:EA])
    if top_k > 8:
        rest = nl.ndarray((P, EA), dtype=nl.float32, buffer=nl.sbuf)
        nisa.nc_match_replace8(dst=rest[0:T, 0:EA], data=lg[0:T, 0:EA], vals=m8[0:T, 0:8], imm=float("-inf"))
        m8b = nl.ndarray((P, 8), dtype=nl.float32, buffer=nl.sbuf)
        nisa.max8(dst=m8b[0:T, 0:8], src=rest[0:T, 0:EA])
        thr = m8b[0:T, top_k - 9 : top_k - 8]
    else:
        thr = m8[0:T, top_k - 1 : top_k]
    negmax = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=negmax[0:T, 0:1], data=m8[0:T, 0:1], op0=nl.multiply, operand0=-1.0)
    ex = nl.ndarray((P, EA), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=ex[0:T, 0:EA], op=nl.exp, data=lg[0:T, 0:EA], bias=negmax[0:T, 0:1])
    sel = nl.ndarray((P, EA), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sel[0:T, 0:EA], data=lg[0:T, 0:EA], op0=nl.greater_equal, operand0=thr)
    wsel = nl.ndarray((P, EA), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=wsel[0:T, 0:EA], data1=ex[0:T, 0:EA], data2=sel[0:T, 0:EA], op=nl.multiply)
    wsum = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=wsum[0:T, 0:1], op=nl.add, data=wsel[0:T, 0:EA], axis=1, keepdims=True)
    winv = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=winv[0:T, 0:1], data=wsum[0:T, 0:1])
    aff = nl.ndarray((P, EC), dtype=nl.float32, buffer=nl.sbuf)  # [t, local expert of this core]
    nisa.tensor_scalar(dst=aff[0:T, 0:EC], data=wsel[0:T, e0 : e0 + EC], op0=nl.multiply,
                       operand0=winv[0:T, 0:1])

    # ---- pack the hit experts of this core ----
    mask = nl.ndarray((P, EC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=mask[0:T, 0:EC], data=aff[0:T, 0:EC], op0=nl.greater, operand0=0.0)
    cnt_ps = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=cnt_ps[0:EC, 0:1], stationary=mask[0:T, 0:EC], moving=ones[0:T, 0:1])
    hit = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hit[0:EC, 0:1], data=cnt_ps[0:EC, 0:1], op0=nl.minimum, operand0=1.0)
    pos_ps = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=pos_ps[0:EC, 0:1], stationary=upper[0:EC, 0:EC], moving=hit[0:EC, 0:1])
    pos = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pos[0:EC, 0:1], src=pos_ps[0:EC, 0:1])
    perm = nl.ndarray((P, EC), dtype=nl.float32, buffer=nl.sbuf)  # [e, j] = hit[e] and pos[e] == j
    nisa.tensor_scalar(dst=perm[0:EC, 0:EC], data=jrow[0:EC, 0:EC], op0=nl.equal, operand0=pos[0:EC, 0:1],
                       op1=nl.multiply, operand1=hit[0:EC, 0:1])
    ids_ps = nl.ndarray((1, EC), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ids_ps[0:1, 0:EC], stationary=pcol[0:EC, 0:1], moving=perm[0:EC, 0:EC])
    ids = nl.ndarray((1, EC), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ids[0:1, 0:EC], src=ids_ps[0:1, 0:EC])
    # iterations = ceil(hits / 2) = the number of hits at even packed positions
    hp_ps = nl.ndarray((1, EC), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=hp_ps[0:1, 0:EC], stationary=ones[0:EC, 0:1], moving=perm[0:EC, 0:EC])
    hp = nl.ndarray((1, EC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hp[0:1, 0:EC], src=hp_ps[0:1, 0:EC])
    nh_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nh_f[0:1, 0:1], op=nl.add, data=hp[0:1, 0:EC:2], axis=1, keepdims=True)
    nh = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nh[0:1, 0:1], src=nh_f[0:1, 0:1])
    affT_ps = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=affT_ps[0:EC, 0:T], stationary=aff[0:T, 0:EC], moving=ident[0:T, 0:T])
    affT = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=affT[0:EC, 0:T], src=affT_ps[0:EC, 0:T])
    affp_ps = nl.ndarray((P, EC), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=affp_ps[0:T, 0:EC], stationary=affT[0:EC, 0:T], moving=perm[0:EC, 0:EC])
    affp = nl.ndarray((P, EC), dtype=nl.float32, buffer=nl.sbuf)  # [t, j]: affinity for the j-th hit
    nisa.tensor_copy(dst=affp[0:T, 0:EC], src=affp_ps[0:T, 0:EC])
    ids_sh = nl.ndarray((1, EC), dtype=nl.int32, buffer=nl.sbuf)
    affp_sh = nl.ndarray((P, EC), dtype=nl.float32, buffer=nl.sbuf)

    # ---- shared expert (this core's SC columns), which initialises the accumulator ----
    sh_ps = nl.ndarray((P, S2), dtype=nl.float32, buffer=nl.sbuf)
    _proj((S2,), lambda k: shw[0:P, k, 0:S2], sh_ps)
    sgate = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=sgate[0:T, 0:1], op=nl.sigmoid, data=sh_ps[0:T, 2 * S : S2])
    s_act = nl.ndarray((P, SC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=s_act[0:T, 0:SC], op=nl.silu, data=sh_ps[0:T, s0 : s0 + SC])
    s_int = nl.ndarray((P, SC), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=s_int[0:T, 0:SC], data=sh_ps[0:T, S + s0 : S + s0 + SC], op0=nl.multiply,
                              operand0=sgate[0:T, 0:1], op1=nl.multiply, operand1=s_act[0:T, 0:SC])
    sT_ps = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=sT_ps[0:SC, 0:T], data=s_int[0:T, 0:SC])
    sT = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sT[0:SC, 0:T], src=sT_ps[0:SC, 0:T])

    acc = nl.ndarray((P, H1, T), dtype=nl.float32, buffer=nl.sbuf)  # [p, j, t] = out[t, j * 128 + p]
    for b in range(n_kb):
        k0 = b * KB
        kn = min(KB, H1 - k0)
        sd_ps = nl.ndarray((P, KB, T), dtype=nl.float32, buffer=nl.psum)
        for kk in range(kn):
            nisa.nc_matmul(dst=sd_ps[0:P, kk, 0:T], stationary=shd[0:SC, (k0 + kk) * P : (k0 + kk + 1) * P],
                           moving=sT[0:SC, 0:T])
        nisa.tensor_copy(dst=acc[0:P, k0 : k0 + kn, 0:T], src=sd_ps[0:P, 0:kn, 0:T])

    # ---- routed experts: runtime loop over this core's hits ----
    # Both cores must run the same number of iterations (a different trip count on the
    # two cores of an LNC hangs the device), so both run the larger count; the slots past
    # a core's own hits hold expert 0 with zero affinity.
    if n_prg > 1:
        nh_o = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.sendrecv(src=nh[0:1, 0:1], dst=nh_o[0:1, 0:1], send_to_rank=other, recv_from_rank=other, pipe_id=2)
        nisa.tensor_tensor(dst=nh[0:1, 0:1], data1=nh[0:1, 0:1], data2=nh_o[0:1, 0:1], op=nl.maximum)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=nh[0:1, 0:1])
    gu_core = gate_up_w.slice(dim=0, start=e0, end=e0 + EC)
    dn_core = down_w.slice(dim=0, start=e0, end=e0 + EC)
    gus_core = gate_up_scale.slice(dim=0, start=e0, end=e0 + EC)
    dns_core = down_scale.slice(dim=0, start=e0, end=e0 + EC)

    def _one(j):
        """The expert in hit slot j, accumulated into acc."""
        slot = ids.ap(pattern=[[EC, 1], [1, 1]], offset=j)
        wgu = nl.ndarray((P, H1, 2, I), dtype=w_dt, buffer=nl.sbuf)
        nisa.dma_copy(dst=wgu[0:P, 0:H1, 0:2, 0:I],
                      src=gu_core.select(dim=0, index=slot).reshape_dim(dim=0, shape=(P, H1)), **_DGE)
        wdn = nl.ndarray((P, NI, H), dtype=w_dt, buffer=nl.sbuf)
        dn_e = dn_core.select(dim=0, index=slot)
        for ni in range(NI):
            nisa.dma_copy(dst=wdn[0:P, ni, 0:H], src=dn_e.slice(dim=0, start=ni * P, end=ni * P + P), **_DGE)
        gs = nl.ndarray((P, 2, I), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gs[0:T, 0:2, 0:I],
                      src=gus_core.select(dim=0, index=slot).expand_dim(0).broadcast(0, T), **_DGE)
        ds_raw = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ds_raw[0:H1, 0:P], src=dns_core.select(dim=0, index=slot).reshape_dim(dim=0, shape=(H1, P)),
                      **_DGE)
        ds_ps = nl.ndarray((P, H1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ds_ps[0:P, 0:H1], stationary=ds_raw[0:H1, 0:P], moving=ident[0:H1, 0:H1])
        ds = nl.ndarray((P, H1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ds[0:P, 0:H1], src=ds_ps[0:P, 0:H1])

        g = nl.ndarray((P, I), dtype=nl.float32, buffer=nl.sbuf)
        u = nl.ndarray((P, I), dtype=nl.float32, buffer=nl.sbuf)
        if 2 * I <= 512:
            gu_ps = nl.ndarray((P, 2, I), dtype=nl.float32, buffer=nl.sbuf)
            _proj((2, I), lambda k: wgu[0:P, k, 0:2, 0:I], gu_ps)
            nisa.tensor_tensor(dst=g[0:T, 0:I], data1=gu_ps[0:T, 0, 0:I], data2=gs[0:T, 0, 0:I], op=nl.multiply)
            nisa.scalar_tensor_tensor(dst=u[0:T, 0:I], data=gu_ps[0:T, 1, 0:I], op0=nl.multiply,
                                      operand0=affp[0:T, j : j + 1], op1=nl.multiply, operand1=gs[0:T, 1, 0:I])
        for c0 in range(0, I if 2 * I > 512 else 0, 512):  # one PSUM bank per 512 columns
            cn = min(512, I - c0)
            g_ps = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            u_ps = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            for k in range(H1):
                nisa.nc_matmul(dst=g_ps[0:T, 0:cn], stationary=xk[0:P, k, 0:T],
                               moving=wgu[0:P, k, 0, c0 : c0 + cn], accumulate=(k > 0))
                nisa.nc_matmul(dst=u_ps[0:T, 0:cn], stationary=xk[0:P, k, 0:T],
                               moving=wgu[0:P, k, 1, c0 : c0 + cn], accumulate=(k > 0))
            nisa.tensor_tensor(dst=g[0:T, c0 : c0 + cn], data1=g_ps[0:T, 0:cn], data2=gs[0:T, 0, c0 : c0 + cn],
                               op=nl.multiply)
            nisa.scalar_tensor_tensor(dst=u[0:T, c0 : c0 + cn], data=u_ps[0:T, 0:cn], op0=nl.multiply,
                                      operand0=affp[0:T, j : j + 1], op1=nl.multiply, operand1=gs[0:T, 1, c0 : c0 + cn])
        nisa.activation(dst=g[0:T, 0:I], op=nl.silu, data=g[0:T, 0:I])
        act = nl.ndarray((P, I), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=act[0:T, 0:I], data1=g[0:T, 0:I], data2=u[0:T, 0:I], op=nl.multiply)
        actT = nl.ndarray((P, NI, T), dtype=nl.bfloat16, buffer=nl.sbuf)
        for ni in range(NI):
            aT_ps = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=aT_ps[0:P, 0:T], data=act[0:T, ni * P : ni * P + P])
            nisa.tensor_copy(dst=actT[0:P, ni, 0:T], src=aT_ps[0:P, 0:T])

        for b in range(n_kb):
            k0 = b * KB
            kn = min(KB, H1 - k0)
            d_ps = nl.ndarray((P, KB, T), dtype=nl.float32, buffer=nl.psum)
            for kk in range(kn):
                for ni in range(NI):
                    nisa.nc_matmul(dst=d_ps[0:P, kk, 0:T], stationary=wdn[0:P, ni, (k0 + kk) * P : (k0 + kk + 1) * P],
                                   moving=actT[0:P, ni, 0:T], accumulate=(ni > 0))
            dsc = nl.ndarray((P, KB, T), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dsc[0:P, 0:kn, 0:T], data1=d_ps[0:P, 0:kn, 0:T],
                               data2=ds[0:P, k0 : k0 + kn].expand_dim(2).broadcast(2, T), op=nl.multiply)
            nisa.tensor_tensor(dst=acc[0:P, k0 : k0 + kn, 0:T], data1=acc[0:P, k0 : k0 + kn, 0:T],
                               data2=dsc[0:P, 0:kn, 0:T], op=nl.add)


    def _expert(_):
        # Two hits per iteration: the second one's weight DMAs overlap the first one's
        # matmuls, and the next iteration's first DMAs overlap the second one's.
        _one(0)
        _one(1)
        nisa.tensor_copy(dst=ids_sh[0:1, 0 : EC - 2], src=ids[0:1, 2:EC])
        nisa.tensor_copy(dst=ids[0:1, 0 : EC - 2], src=ids_sh[0:1, 0 : EC - 2])
        nisa.memset(dst=ids[0:1, EC - 2 : EC], value=0)
        nisa.tensor_copy(dst=affp_sh[0:T, 0 : EC - 2], src=affp[0:T, 2:EC])
        nisa.tensor_copy(dst=affp[0:T, 0 : EC - 2], src=affp_sh[0:T, 0 : EC - 2])
        nisa.memset(dst=affp[0:T, EC - 2 : EC], value=0.0)

    nl.fori_loop(0, n_reg, _expert)

    # ---- sum the two cores' partials; each stores half of H ----
    if n_prg > 1:
        recv = nl.ndarray((P, H1, T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.sendrecv(src=acc[0:P, 0:H1, 0:T], dst=recv[0:P, 0:H1, 0:T], send_to_rank=other,
                      recv_from_rank=other, pipe_id=1)
        nisa.tensor_tensor(dst=acc[0:P, 0:H1, 0:T], data1=acc[0:P, 0:H1, 0:T], data2=recv[0:P, 0:H1, 0:T],
                           op=nl.add)
    HB = H1 // n_prg  # 128-column blocks this core stores
    j0 = pid * HB
    acc_b = nl.ndarray((P, H1, T), dtype=hidden.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=acc_b[0:P, j0 : j0 + HB, 0:T], src=acc[0:P, j0 : j0 + HB, 0:T])
    o_sb = nl.ndarray((P, H), dtype=hidden.dtype, buffer=nl.sbuf)
    for jj in range(HB):
        o_ps = nl.ndarray((P, P), dtype=hidden.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=o_ps[0:T, 0:P], data=acc_b[0:P, j0 + jj, 0:T])
        nisa.tensor_copy(dst=o_sb[0:T, (j0 + jj) * P : (j0 + jj + 1) * P], src=o_ps[0:T, 0:P])
    nisa.dma_copy(dst=out.ap(pattern=[[H, T], [1, HB * P]], offset=j0 * P),
                  src=o_sb[0:T, j0 * P : (j0 + HB) * P])
    return out
