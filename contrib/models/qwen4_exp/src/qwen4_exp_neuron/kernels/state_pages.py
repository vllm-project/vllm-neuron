# SPDX-License-Identifier: Apache-2.0
"""Read and write decode state pages with hardware-DGE DMAs on the Sync queue.

The V2 state read / write kernels of vllm-neuron move rows with an indirect ``vector_offset`` DMA. neuronx-cc generates
the descriptors of that DMA in software on GpSimd, and in a decode step the state reads and writes keep GpSimd busy for
a large part of the step. These kernels use one DMA for each row, a ``scalar_offset`` row offset, hardware DGE on the
Sync engine, and no GpSimd instruction.

The carrier base is a ``[R, W]`` row view. A state page is ``rows_per_page`` contiguous rows. ``first[r]`` is the first
row of the page of request ``r``. The kernel copies the page to ``out[r]`` (a byte copy). The caller sends an invalid or a
cold request to the null page 0, which V2 never writes (the pool is zero at allocation), so that request reads zeros, as
the V2 read gives.
"""

from __future__ import annotations

import nki.isa as nisa
import nki.language as nl


def kernel_assert(condition: bool, error_text: str) -> None:
    """Raise an NKI kernel validation error (NCC_INKI016) if ``condition`` is false."""
    if not condition:
        raise AssertionError(f"[NCC_INKI016] Kernel validation exception: {error_text}")


def state_pages_read(base_rows: nl.NkiTensor, first: nl.NkiTensor, rows_per_page: int,
                     chunk_rows: int = 1) -> nl.NkiTensor:
    """Copy ``base_rows[first[r] : first[r] + rows_per_page]`` to ``out[r]`` for each request ``r``.

    ``base_rows`` is ``[R, W]`` in HBM. ``first`` is ``[B, 1]`` int32. The result is ``[B, rows_per_page * W]``.
    ``chunk_rows`` rows go in one DMA descriptor row (the page is contiguous). The DMA engine writes one descriptor for
    each row of the access pattern, and 2 KB rows make the read descriptor-bound on the Sync queue, so the caller asks
    for rows of up to 64 KB.

    Example:
        >>> pages = state_pages_read(base_rows, first, rows_per_page=32)  # doctest: +SKIP
    """
    num_rows, width = base_rows.shape
    batch, one = first.shape
    kernel_assert(one == 1, "The first-row index must have one column. Use the shape [B, 1].")
    kernel_assert(rows_per_page >= 1 and rows_per_page <= num_rows, "The page must have 1 to R rows. Check rows_per_page.")
    kernel_assert(chunk_rows >= 1 and rows_per_page % chunk_rows == 0, "chunk_rows must divide rows_per_page.")
    span, count = chunk_rows * width, rows_per_page // chunk_rows
    out = nl.ndarray((batch, rows_per_page * width), dtype=base_rows.dtype, buffer=nl.shared_hbm,
                     name="state_pages_out")
    programs = nl.num_programs(0) if nl.program_ndim() != 0 else 1
    program = nl.program_id(0) if nl.program_ndim() != 0 else 0
    per = (batch + programs - 1) // programs
    r0 = min(batch, program * per)
    r1 = min(batch, r0 + per)
    if r0 >= r1:
        return out  # no request for this program (for example B=1 with LNC=2)
    idx = nl.ndarray((1, batch), dtype=nl.int32, buffer=nl.sbuf, name="state_pages_first")
    nisa.dma_copy(dst=idx, src=first.ap(pattern=[[batch, 1], [1, batch]], offset=0),
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    for r in range(r0, r1):
        src = base_rows.ap(pattern=[[span, count], [1, span]], offset=0,
                           scalar_offset=idx.ap(pattern=[[batch, 1], [1, 1]], offset=r), indirect_dim=0)
        nisa.dma_copy(dst=out.ap(pattern=[[span, count], [1, span]], offset=r * rows_per_page * width), src=src,
                      dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    return out


def state_pages_read_torch_ref(base_rows, first, rows_per_page: int):
    """Torch reference of :func:`state_pages_read` (the CPU path)."""
    import torch

    idx = first.reshape(-1, 1).long() + torch.arange(rows_per_page, device=base_rows.device).reshape(1, -1)
    return base_rows[idx.reshape(-1)].reshape(first.shape[0], rows_per_page * base_rows.shape[1])


def state_pages_write(base: nl.NkiTensor, firsts: nl.NkiTensor, srcs, rows_per_page, width: int, chunk_rows=None,
                      split_rows: bool = False) -> nl.NkiTensor:
    """Write ``srcs[s][r]`` to ``rows_per_page[s] * W`` elements of ``base`` from element ``firsts[0, s * B + r]`` (in place).

    ``base`` is the 1-D carrier base (``W = width`` must divide its size). ``firsts`` is ``[1, S * B]`` int32 ELEMENT offsets
    (state ``s``, request ``r``). ``srcs[s]`` is ``[B, rows_per_page[s] * W]`` in the base dtype. One kernel call writes every state
    of one base: several in-place calls on one base make the compiler copy the base between the calls. Each row
    write is one hardware-DGE DMA on the Sync queue. The caller sends an invalid request to the null page 0: only padding
    rows read page 0 in decode, and their results are not used.

    Example:
        >>> base = state_pages_write(base, firsts, (rec, conv), rows_per_page=(32, 2), width=2048)  # doctest: +SKIP
    """
    numel = 1
    for size in base.shape:
        numel *= size
    kernel_assert(numel % width == 0, "The row width must divide the base. Use the V2 row width of the group.")
    # The base is addressed as given (1-D), and firsts are ELEMENT offsets. Do not reshape the base to [R, W] in the
    # kernel: the scalar offset scale then comes from the 1-D stride, and the writes go to wrong rows on the device.
    kernel_assert(len(base.shape) == 1, "The base must be 1-D (the V2 carrier base). Pass the base itself, not a view.")
    states = len(srcs)
    kernel_assert(states == len(rows_per_page) and states >= 1, "Give one rows_per_page value for each source.")
    one, sb = firsts.shape
    kernel_assert(one == 1 and sb % states == 0, "The first-row index must have the shape [1, S * B].")
    batch = sb // states
    for s in range(states):
        kernel_assert(tuple(srcs[s].shape) == (batch, rows_per_page[s] * width),
                      "Each source must have the shape [B, rows_per_page * W].")
        kernel_assert(srcs[s].dtype == base.dtype, "Each source must have the dtype of the base.")
    programs = nl.num_programs(0) if nl.program_ndim() != 0 else 1
    program = nl.program_id(0) if nl.program_ndim() != 0 else 0
    if split_rows:  # each program writes the requests that it produced (as the read and gdn_tkg_act split them)
        per = (batch + programs - 1) // programs
        r0, r1 = min(batch, program * per), min(batch, program * per + per)
    else:
        if program == 1:
            return base  # LNC=2: the first program writes every row
        r0, r1 = 0, batch
    if r0 >= r1:
        return base
    idx = nl.ndarray((1, sb), dtype=nl.int32, buffer=nl.sbuf, name="state_pages_write_first")
    nisa.dma_copy(dst=idx, src=firsts.ap(pattern=[[sb, 1], [1, sb]], offset=0),
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    for s in range(states):
        rpp = rows_per_page[s]
        k = chunk_rows[s] if chunk_rows is not None else 1
        kernel_assert(k >= 1 and rpp % k == 0, "chunk_rows must divide rows_per_page.")
        span, count = k * width, rpp // k
        for r in range(r0, r1):
            dst = base.ap(pattern=[[span, count], [1, span]], offset=0,
                          scalar_offset=idx.ap(pattern=[[sb, 1], [1, 1]], offset=s * batch + r), indirect_dim=0)
            nisa.dma_copy(dst=dst, src=srcs[s].ap(pattern=[[span, count], [1, span]], offset=r * rpp * width),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    return base


def state_pages_write_torch_ref(base, firsts, srcs, rows_per_page, width: int):
    """Torch reference of :func:`state_pages_write` (writes ``base`` in place; ``firsts`` are element offsets)."""
    flat = base.view(-1)
    batch = firsts.shape[1] // len(srcs)
    for s, src in enumerate(srcs):
        n = rows_per_page[s] * width
        for r in range(batch):
            f = int(firsts.reshape(-1)[s * batch + r])
            flat[f:f + n] = src[r].reshape(n)
    return base
