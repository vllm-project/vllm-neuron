# SPDX-License-Identifier: Apache-2.0
# source: new (inkling Task 017, 2026-12-25); borrows the expert DMA layout, hwdge loads and fp8 scale algebra of
# kernels/moe_decode_hw.py and the routing-table idea of kernels/moe_prefill_grouped.py
"""The decode MoE grouped by expert, as one NKI kernel: each active expert's weights are read once per call.

``moe_decode_hw`` loops over (row, slot) pairs, so an expert routed from several rows is read once per row and
every matmul has a 1-column stationary. Here the call's active experts are listed first (``act``, built in torch),
and per active expert ``e`` (a static loop over ``NA = min(E, T * K)`` slots)::

    gu   = x @ gate_up[e]                                # [T, 2 I_r]: 18 matmuls, stationary x^T [128, T]
    a    = c[:, s] * 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)
    y   += a @ down[e]                                   # one PSUM accumulation over all the call's experts

``c [T, NA]`` holds each row's routing weight for the slot's expert (0 for rows not routed to it), so every row
goes through every active expert, and the rows' sums over their experts come out of one PSUM accumulator with no
gather or scatter. A matmul's cost is set by its moving (weight) tile, so the T-column stationary costs about what
an n_e-column one would.

Inputs (HBM): ``x [T, H]`` bf16, ``act [1, NA]`` int32 (active expert ids first, then ``E`` = padding),
``cw [T, NA]`` fp32, ``gate_up [E, H, 2 I_r]``, ``down [E, I_r, H]`` (bf16, or e4m3 codes with ``gu_scale
[E, 1, 2 I_r]`` and ``dn_scale [E, I_r, 1]`` as in ``moe_decode_hw``: codes as the matmuls' moving tile, the
gate/up scale on the result, the down scale folded into the activation). Output ``[T, H]`` fp32 (this rank's
partial sum). ``H`` a multiple of 128, ``2 I_r <= 512``, ``T <= 128``. A padding slot skips its loads
(``oob_mode=skip``) and computes on the previous contents of its buffer with ``c = 0``.
"""

from __future__ import annotations

import os

import torch

GATE_CAP, UP_CAP = 4.0, 25.0
P = 128
N_TILE = 512          # PSUM bank: 512 fp32 a partition
# expert weight buffers in flight (SBUF a slot: 10 KB a partition with fp8 experts, 20 KB with bf16)
RING = int(os.environ.get("INKLING2_MOE_GROUPED_RING", "4"))

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def inkling2_moe_decode_grouped(x, act, cw, gate_up, down, gu_scale=None, dn_scale=None):
        T, H = x.shape
        NA = act.shape[1]
        E, _, I2 = gate_up.shape
        I = I2 // 2
        H1 = H // P
        fp8 = gu_scale is not None
        mm_dt = x.dtype
        out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)

        # x^T: hidden h = p * H1 + j on (partition p, block j), the rows in the free dim: xT[:, j, :] is [P, T]
        x_raw = nl.ndarray((P, T, H1), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_raw, src=x.ap(pattern=[[H1, P], [H, T], [1, H1]], offset=0))
        xT = nl.ndarray((P, H1, T), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xT, src=x_raw.permute((0, 2, 1)))
        act_sb = nl.ndarray((1, NA), dtype=act.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=act_sb, src=act)
        cw_sb = nl.ndarray((T, NA), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cw_sb, src=cw)

        gu_view = gate_up.reshape((E, P, H1 * I2))          # partition p: rows p * H1 .. p * H1 + H1 - 1
        n_tiles = [(c * N_TILE, min(N_TILE, H - c * N_TILE)) for c in range((H + N_TILE - 1) // N_TILE)]
        i_parts = [(s, min(P, I - s)) for s in range(0, I, P)]
        y_ps = [nl.ndarray((T, N_TILE), dtype=nl.float32, buffer=nl.psum) for _ in n_tiles]

        wgu = [nl.ndarray((P, H1 * I2), dtype=gate_up.dtype, buffer=nl.sbuf) for _ in range(RING)]
        wd = [[nl.ndarray((P, H), dtype=down.dtype, buffer=nl.sbuf) for _ in i_parts] for _ in range(RING)]
        if fp8:
            gs_r = [nl.ndarray((T, I2), dtype=gu_scale.dtype, buffer=nl.sbuf) for _ in range(RING)]
            ds_r = [[nl.ndarray((P, 1), dtype=dn_scale.dtype, buffer=nl.sbuf) for _ in i_parts] for _ in range(RING)]
        # a padding slot computes on whatever its buffer holds (with c = 0): start them at zero, so it is finite
        for r in range(RING):
            nisa.memset(dst=wgu[r], value=0.0)
            for t_ in wd[r]:
                nisa.memset(dst=t_, value=0.0)
            if fp8:
                nisa.memset(dst=gs_r[r], value=0.0)
                for t_ in ds_r[r]:
                    nisa.memset(dst=t_, value=0.0)

        for s_ in range(NA):
            slot = s_ % RING
            reg = nisa.register_alloc()
            nisa.register_load(reg, act_sb[0:1, s_:s_ + 1])
            nisa.dma_copy(dst=wgu[slot], src=gu_view.select(0, reg), dge_mode=nisa.dge_mode.hwdge,
                          oob_mode=nisa.oob_mode.skip)
            d_e = down.select(0, reg)                         # [I, H]
            for pi, (s, sz) in enumerate(i_parts):
                nisa.dma_copy(dst=wd[slot][pi][0:sz, :], src=d_e[s:s + sz, :], dge_mode=nisa.dge_mode.hwdge,
                              oob_mode=nisa.oob_mode.skip)
            if fp8:
                # the gate/up scale row, broadcast to the T row partitions
                nisa.dma_copy(dst=gs_r[slot], src=gu_scale.select(0, reg).broadcast(0, T),
                              dge_mode=nisa.dge_mode.hwdge, oob_mode=nisa.oob_mode.skip)
                ds_e = dn_scale.select(0, reg)                # [I, 1]
                for pi, (s, sz) in enumerate(i_parts):
                    nisa.dma_copy(dst=ds_r[slot][pi][0:sz, :], src=ds_e[s:s + sz, :],
                                  dge_mode=nisa.dge_mode.hwdge, oob_mode=nisa.oob_mode.skip)

            # gate / up of all T rows: [T, 2I] in PSUM, accumulated over the H1 hidden blocks
            gu_ps = nl.ndarray((T, I2), dtype=nl.float32, buffer=nl.psum)
            for j in range(H1):
                nisa.nc_matmul(dst=gu_ps, stationary=xT[:, j, :], moving=wgu[slot][:, j * I2:(j + 1) * I2],
                               accumulate=(j > 0))
            if fp8:
                # per-column scale: x @ (codes * s) == (x @ codes) * s
                gu_sb = nl.ndarray((T, I2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=gu_sb, data1=gu_ps, data2=gs_r[slot], op=nl.multiply)
                gu_src = gu_sb
            else:
                gu_src = gu_ps
            sig = nl.ndarray((T, I), dtype=nl.float32, buffer=nl.sbuf)
            g = nl.ndarray((T, I), dtype=nl.float32, buffer=nl.sbuf)
            u = nl.ndarray((T, I), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sig, op=nl.sigmoid, data=gu_src[:, 0:I])
            nisa.activation(dst=g, op=nl.tanh, data=gu_src[:, 0:I], scale=1.0 / GATE_CAP)
            nisa.tensor_tensor(dst=g, data1=g, data2=sig, op=nl.multiply)
            nisa.activation(dst=u, op=nl.tanh, data=gu_src[:, I:I2], scale=1.0 / UP_CAP)
            # u * (GATE_CAP * UP_CAP) * each row's routing weight for this expert (0: not routed)
            nisa.tensor_scalar(dst=u, data=u, op0=nl.multiply, operand0=GATE_CAP * UP_CAP,
                               op1=nl.multiply, operand1=cw_sb[:, s_:s_ + 1])
            a = nl.ndarray((T, I), dtype=mm_dt, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a, data1=g, data2=u, op=nl.multiply)

            # a^T on partitions (the down projection contracts over I)
            aT = []
            for pi, (s, sz) in enumerate(i_parts):
                tp = nl.ndarray((sz, T), dtype=mm_dt, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=a[:, s:s + sz])
                sb = nl.ndarray((sz, T), dtype=mm_dt, buffer=nl.sbuf)
                if fp8:
                    # down's per-row scale folds into a: (a * s) @ codes == a @ (s * codes)
                    nisa.tensor_tensor(dst=sb, data1=tp, data2=ds_r[slot][pi][0:sz, :].broadcast(1, T),
                                       op=nl.multiply)
                else:
                    nisa.tensor_copy(dst=sb, src=tp)
                aT.append(sb)

            for c, (n0, nsz) in enumerate(n_tiles):
                for pi, (s, sz) in enumerate(i_parts):
                    first = s_ == 0 and pi == 0
                    nisa.nc_matmul(dst=y_ps[c][:, 0:nsz], stationary=aT[pi][0:sz, :],
                                   moving=wd[slot][pi][0:sz, n0:n0 + nsz], accumulate=not first)

        y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
        for c, (n0, nsz) in enumerate(n_tiles):
            nisa.tensor_copy(dst=y[:, n0:n0 + nsz], src=y_ps[c][:, 0:nsz])
        nisa.dma_copy(dst=out, src=y)
        return out
except ImportError:  # pragma: no cover
    inkling2_moe_decode_grouped = None


def tables(idx: torch.Tensor, w: torch.Tensor, E: int, valid: torch.Tensor | None = None):
    """The kernel's routing tables from ``idx``, ``w [T, k]`` (``valid [T]`` marks the real rows): ``act [1, NA]``
    int32, the call's active experts in increasing order then ``E`` (padding), ``NA = min(E, T k)``; and
    ``cw [T, NA]`` fp32, row ``t``'s routing weight for slot ``s``'s expert (0 if not routed, or a padding row)."""
    T, k = idx.shape
    NA = min(E, T * k)
    idx = idx.long()
    w = w.float()
    if valid is not None:
        idx = torch.where(valid.view(T, 1), idx, torch.full_like(idx, E))
        w = torch.where(valid.view(T, 1), w, torch.zeros_like(w))
    combine = torch.zeros(T, E + 1, dtype=torch.float32, device=idx.device).scatter_add(1, idx, w)    # [T, E+1]
    hits = torch.zeros(T, E + 1, dtype=torch.float32, device=idx.device).scatter_add(
        1, idx, torch.ones_like(w)).sum(0)[:E]                                                         # [E]
    present = (hits > 0).float()
    rank = torch.cumsum(present, 0) - present                                                          # slot of e
    # slot s holds the expert e with present[e] and rank[e] == s (a one-hot selection, no scatter)
    slots = torch.arange(NA, dtype=torch.float32, device=idx.device)
    sel = (rank.view(E, 1) == slots.view(1, NA)).float() * present.view(E, 1)                         # [E, NA]
    ids = torch.arange(E, dtype=torch.float32, device=idx.device)
    act = ((ids.view(E, 1) * sel).sum(0, keepdim=True) + float(E) * (1.0 - sel.sum(0, keepdim=True))).to(torch.int32)
    cw = (combine[:, :E].unsqueeze(2) * sel.unsqueeze(0)).sum(1)                                        # [T, NA]
    return act.contiguous(), cw.contiguous()


def moe_decode_grouped(wrap, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, gate_up: torch.Tensor,
                       down: torch.Tensor, valid: torch.Tensor | None = None, gu_scale: torch.Tensor | None = None,
                       dn_scale: torch.Tensor | None = None) -> torch.Tensor:
    """``x [T, H]`` bf16, ``idx``, ``w [T, k]``, ``gate_up [E, H, 2 I_r]``, ``down [E, I_r, H]``; ``valid [T]``
    (optional) marks the real rows; ``wrap`` turns the kernel into a callable. Returns this rank's ``[T, H]`` fp32."""
    act, cw = tables(idx, w, gate_up.shape[0], valid)
    args = (x.contiguous(), act, cw, gate_up, down)
    if gu_scale is not None:
        args = args + (gu_scale.contiguous(), dn_scale.contiguous())
    return wrap(inkling2_moe_decode_grouped)(*args)
