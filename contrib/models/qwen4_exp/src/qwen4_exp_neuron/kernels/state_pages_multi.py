# SPDX-License-Identifier: Apache-2.0
"""Decode / verify state-page writes of several carrier bases in ONE kernel, the page DMAs interleaved over the bases
(``../state_pages_v2.py`` calls it).

Same page layout as ``state_pages.state_pages_write`` (same row split over the LNC programs, same hardware-DGE
``scalar_offset`` DMA per (state, request)). What changes:

- ``state_pages_write`` writes one base per kernel call. All its page DMAs write the same tensor at dynamic offsets, so
  the compiler orders each DMA after the completion of the previous one (write-after-write on an unknown range). In a
  verify step every page DMA then waits on the previous page DMA's semaphore, about 1.5 us of issue plus 1.4 us of DGE
  start-up and the transfer each, and the chains of all pools (13 for Qwen3.8-Flash-Next) run one after the other on
  one in-order Sync queue at the end of the step.
- Here one call takes the bases of every pool and issues the DMAs round-robin over the bases. A DMA then waits only on
  the previous DMA of ITS base, which was issued ``N - 1`` DMAs earlier, so up to ``N`` page DMAs are in flight.
- ``engines`` spreads the bases over the hardware-DGE queues (``sync``, ``scalar``): base ``b`` uses
  ``engines[b % len(engines)]``.

The bytes written are the same as ``state_pages_write`` (bit-equal in the NKI simulator).
"""

from __future__ import annotations

import nki.isa as nisa
import nki.language as nl


def kernel_assert(condition: bool, error_text: str) -> None:
    """Raise an NKI kernel validation error (NCC_INKI016) if ``condition`` is false."""
    if not condition:
        raise AssertionError(f"[NCC_INKI016] Kernel validation exception: {error_text}")


_ENGINES = {"sync": nisa.engine.sync, "scalar": nisa.engine.scalar}


def state_pages_write_multi(bases, firsts: nl.NkiTensor, srcs, plan, split_rows: bool = False, engines=("sync",),
                            order: str = "free"):
    """Write every state of every base in place, as ``state_pages_write`` does for one base; return ``tuple(bases)``.

    ``bases`` are N 1-D carrier bases. ``plan[b] = (width, rows_per_page, chunk_rows)`` for base ``b``
    (``rows_per_page`` and ``chunk_rows`` are tuples, one value per state of the base). ``srcs`` is the flat tuple of
    the sources, base by base and state by state, each ``[B, rows_per_page * width]`` in the base dtype. ``firsts`` is
    ``[1, F]`` int32 element offsets: for base ``b`` its ``S_b * B`` entries (state-major, request-minor), the bases
    one after the other (``F = sum(S_b) * B``).

    ``order="schedule"`` adds a compiler scheduling dependency (``nisa.dependency.schedule``: no semaphore wait) from
    each page DMA to the page DMA before it in the round-robin order, so the compiler keeps that issue order (without
    it, the scheduler may regroup the DMAs of one base when the sources become ready one after another).

    Example:
        >>> out = state_pages_write_multi((b0, b1), firsts, (r0, c0, r1, c1),
        ...                               plan=((512, (192, 10), (32, 2)), (512, (192, 10), (32, 2))))  # doctest: +SKIP
    """
    nb = len(bases)
    kernel_assert(nb >= 1 and len(plan) == nb, "Give one plan entry for each base.")
    kernel_assert(len(engines) >= 1, "Give at least one engine.")
    kernel_assert(order in ("free", "schedule"), "order must be free or schedule.")
    for e in engines:
        kernel_assert(e in _ENGINES, "An engine must be sync or scalar (the hardware-DGE queues).")
    one, total = firsts.shape
    kernel_assert(one == 1, "The first-row index must have the shape [1, F].")
    nstates = 0
    for b in range(nb):
        width, rpps, chunks = plan[b]
        kernel_assert(len(rpps) == len(chunks) and len(rpps) >= 1, "Give one chunk_rows value for each state.")
        kernel_assert(len(bases[b].shape) == 1, "Each base must be 1-D (the V2 carrier base). Pass the base itself.")
        numel = bases[b].shape[0]
        kernel_assert(numel % width == 0, "The row width must divide the base. Use the V2 row width of the group.")
        nstates += len(rpps)
    kernel_assert(len(srcs) == nstates, "Give one source for each state of each base.")
    kernel_assert(total % nstates == 0, "firsts must hold S * B entries.")
    batch = total // nstates
    k = 0
    for b in range(nb):
        width, rpps, chunks = plan[b]
        for s in range(len(rpps)):
            kernel_assert(tuple(srcs[k].shape) == (batch, rpps[s] * width), "Each source must be [B, rows_per_page * W].")
            kernel_assert(srcs[k].dtype == bases[b].dtype, "Each source must have the dtype of its base.")
            kernel_assert(chunks[s] >= 1 and rpps[s] % chunks[s] == 0, "chunk_rows must divide rows_per_page.")
            k += 1
    programs = nl.num_programs(0) if nl.program_ndim() != 0 else 1
    program = nl.program_id(0) if nl.program_ndim() != 0 else 0
    if split_rows:  # each program writes the requests that it produced (as the original kernel)
        per = (batch + programs - 1) // programs
        r0, r1 = min(batch, program * per), min(batch, program * per + per)
    else:
        if program == 1:
            return tuple(bases)  # LNC=2: the first program writes every row
        r0, r1 = 0, batch
    if r0 >= r1:
        return tuple(bases)
    idx = nl.ndarray((1, total), dtype=nl.int32, buffer=nl.sbuf, name="state_pages_multi_first")
    nisa.dma_copy(dst=idx, src=firsts.ap(pattern=[[total, 1], [1, total]], offset=0),
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    # The page DMAs of each base in the original order (state, then request), then round-robin over the bases.
    jobs = []
    k, off = 0, 0
    for b in range(nb):
        width, rpps, chunks = plan[b]
        mine = []
        for s in range(len(rpps)):
            for r in range(r0, r1):
                mine.append((b, k + s, off + s * batch + r, rpps[s], chunks[s], width, r))
        jobs.append(mine)
        k += len(rpps)
        off += len(rpps) * batch
    longest = 0
    for mine in jobs:
        longest = max(longest, len(mine))
    prev = None
    for i in range(longest):
        for b in range(nb):
            if i >= len(jobs[b]):
                continue
            _b, src_i, f_i, rpp, kk, width, r = jobs[b][i]
            span, count = kk * width, rpp // kk
            dst = bases[b].ap(pattern=[[span, count], [1, span]], offset=0,
                              scalar_offset=idx.ap(pattern=[[total, 1], [1, 1]], offset=f_i), indirect_dim=0)
            ins = nisa.dma_copy(dst=dst, src=srcs[src_i].ap(pattern=[[span, count], [1, span]], offset=r * rpp * width),
                                dge_mode=nisa.dge_mode.hwdge, engine=_ENGINES[engines[b % len(engines)]])
            if order == "schedule" and prev is not None:
                ins.depends_on(prev, kind=nisa.dependency.schedule)
            prev = ins
    return tuple(bases)


def state_pages_write_multi_torch_ref(bases, firsts, srcs, plan):
    """Torch reference of :func:`state_pages_write_multi` (writes the bases in place; ``firsts`` are element offsets)."""
    flat_f = firsts.reshape(-1)
    nstates = sum(len(p[1]) for p in plan)
    batch = flat_f.shape[0] // nstates
    k, off = 0, 0
    for b, (width, rpps, _chunks) in enumerate(plan):
        flat = bases[b].view(-1)
        for s, rpp in enumerate(rpps):
            n = rpp * width
            for r in range(batch):
                f = int(flat_f[off + s * batch + r])
                flat[f:f + n] = srcs[k + s][r].reshape(n)
        k += len(rpps)
        off += len(rpps) * batch
    return tuple(bases)
