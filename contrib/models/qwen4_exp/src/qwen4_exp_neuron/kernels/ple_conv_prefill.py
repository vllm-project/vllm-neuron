# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Prefill causal dilated depthwise conv + silu of the PLE layer as one NKI kernel (no LNC=2 halo).

In plain torch (the sum of shifted slices of ``layers._ple_conv1d``), neuronx-cc can split the TOKEN axis of the conv
across the two LNC programs. The rows just after T / 2 read
the halo (the last ``state_len`` columns of the first half) before the other core writes it: wrong values at rows
T / 2 .. T / 2 + state_len, different in each run. In this kernel, ONE program reads and writes the FULL token axis of
each of its channels. The programs split the channels (and the batch), never the tokens, so there is no halo between
cores. This is the same idea as ``gdn_conv_decode.py``. The model uses this kernel in the MTP verify step
(``layers._ple_verify``).

Semantics (the same casts as ``F.silu(_ple_conv1d(conv, x))`` in layers.py)::

    S = (K - 1) * dilation;  T = x.shape[-1] - S                      # x = cat(conv_state, gated_normed^T): [B, C, S + T]
    acc = w[:, 0] * x[..., 0:T].float()                               # fp32, w = weight.float(): [C, K]
    acc = acc + w[:, j] * x[..., j * dilation: j * dilation + T]      # j = 1, ..., K-1 in this order, fp32
    out = silu(acc.to(x.dtype))                                       # [B, C, T]

The model rounds the fp32 sum to bf16 BEFORE the silu (``_ple_conv1d`` returns ``acc.to(x.dtype)``, then ``F.silu``),
and the kernel keeps that cast.

Layout: work item ``(b, i)`` is the 128 channels ``c = i * 128 + p`` (``p`` is the partition) of request ``b``. Its input
is one ``[128, S + T]`` DMA (each partition reads one contiguous row of ``S + T`` elements). The ``K`` taps are views of
that row at the free offsets ``j * dilation``, so each tap is an exact slice; no data leaves the partition. Program ``q``
of ``P`` takes the items ``[q * ceil(N / P), (q + 1) * ceil(N / P))`` of the ``N = B * C / 128`` items in the order
``b * (C / 128) + i``. For B = 1, C = 10240 and LNC = 2: 40 channel tiles for each program.
"""

from __future__ import annotations

import nki.isa as nisa
import nki.language as nl


def kernel_assert(condition: bool, error_text: str) -> None:
    """Raise an NKI kernel validation error (NCC_INKI016) if ``condition`` is false."""
    if not condition:
        raise AssertionError(f"[NCC_INKI016] Kernel validation exception: {error_text}")


def div_ceil(n: int, d: int) -> int:
    """Return ``ceil(n / d)`` for positive integers."""
    return (n + d - 1) // d


def ple_conv_prefill(x: nl.NkiTensor, weight: nl.NkiTensor, dilation: int = 3):
    """Causal dilated depthwise conv along the token axis, then silu, for prefill.

    Args:
        x: ``[B, C, S + T]`` the conv input ``cat(conv_state.to(dtype), gated_normed.transpose(1, 2))`` in the model
            dtype (bf16). ``S = (K - 1) * dilation`` is the state length.
        weight: ``[C, K]`` the depthwise weight (``conv1d.weight.squeeze(1)``; bf16 or fp32). The products are fp32.
        dilation: the dilation of the conv (``config.ngram_size``, 3).

    Returns:
        ``out``: ``[B, C, T]`` in the dtype of ``x``. The caller does ``out.transpose(1, 2)`` to get ``[B, T, C]``, as the
        model does after ``F.silu(_ple_conv1d(...))``.

    Notes:
        ``C`` must be a multiple of 128. The fp32 sum is ``((p0 + p1) + p2) + p3`` (for K = 4), as in ``_ple_conv1d``.
        Each product is rounded to fp32 before the add (the Vector engine computes in fp32), as in torch.
        The kernel does not compute the new conv state (the model keeps ``window_after`` in torch).

    Example:
        >>> out = ple_conv_prefill(x, weight)  # doctest: +SKIP
    """
    kernel_assert(len(x.shape) == 3, "x must be [B, C, S + T].")
    batch, channels, width = x.shape
    kernel_assert(len(weight.shape) == 2 and weight.shape[0] == channels, "weight must be [C, K] with the C of x.")
    taps = weight.shape[1]
    kernel_assert(taps >= 2, "K must be 2 or more.")
    kernel_assert(dilation >= 1, "dilation must be 1 or more.")
    state_len = (taps - 1) * dilation
    tokens = width - state_len
    kernel_assert(tokens >= 1, "x must have more than (K - 1) * dilation columns.")
    parts = nl.tile_size.pmax
    kernel_assert(channels % parts == 0, "C must be a multiple of 128.")
    n_tiles = channels // parts  # channel tiles of one request

    out = nl.ndarray((batch, channels, tokens), dtype=x.dtype, buffer=nl.shared_hbm, name="ple_conv_out")

    programs = nl.num_programs(0) if nl.program_ndim() != 0 else 1
    program = nl.program_id(0) if nl.program_ndim() != 0 else 0
    n_items = batch * n_tiles
    per = div_ceil(n_items, programs)
    i0 = min(n_items, program * per)
    i1 = min(n_items, i0 + per)
    if i0 >= i1:
        return out  # no work item for this program
    n_mine = i1 - i0

    # Rotating buffers: the load of the next item, the compute of this item and the store of the last item can overlap.
    n_buf = min(3, n_mine)
    x_bytes = 2 if x.dtype == nl.bfloat16 else 4
    sbuf_use = n_buf * (width * x_bytes + tokens * 4 + 2 * tokens * x_bytes) + n_tiles * taps * 8
    kernel_assert(sbuf_use <= nl.tile_size.sbuf_fmax_bytes, "S + T is too large for SBUF. Reduce T.")

    # The weight of all channel tiles: w_sb[p, i, j] = weight[i * 128 + p, j]. One DMA.
    w_sb = nl.ndarray((parts, n_tiles, taps), dtype=weight.dtype, buffer=nl.sbuf, name="ple_conv_w")
    nisa.dma_copy(dst=w_sb, src=weight.ap(pattern=[[taps, parts], [parts * taps, n_tiles], [1, taps]], offset=0))
    if weight.dtype == nl.float32:
        w32 = w_sb
    else:  # the scalar operand of the Vector engine must be fp32; a bf16 -> fp32 copy is exact
        w32 = nl.ndarray((parts, n_tiles, taps), dtype=nl.float32, buffer=nl.sbuf, name="ple_conv_w32")
        nisa.tensor_copy(dst=w32, src=w_sb, engine=nisa.engine.vector)

    x_sb = nl.ndarray((parts, n_buf, width), dtype=x.dtype, buffer=nl.sbuf, name="ple_conv_x")
    acc = nl.ndarray((parts, n_buf, tokens), dtype=nl.float32, buffer=nl.sbuf, name="ple_conv_acc")
    pre = nl.ndarray((parts, n_buf, tokens), dtype=x.dtype, buffer=nl.sbuf, name="ple_conv_pre")
    res = nl.ndarray((parts, n_buf, tokens), dtype=x.dtype, buffer=nl.sbuf, name="ple_conv_res")

    for item in range(i0, i1):
        b = item // n_tiles
        i = item % n_tiles
        s = (item - i0) % n_buf
        row0 = b * channels + i * parts  # the first (b, c) row of this item

        # Load: 128 rows of S + T contiguous elements.
        nisa.dma_copy(dst=x_sb[0:parts, s, 0:width],
                      src=x.ap(pattern=[[width, parts], [1, width]], offset=row0 * width))

        def tap(j):
            """Tap ``j`` of this item: ``x[b, c, j * dilation: j * dilation + T]`` as a ``[128, T]`` view."""
            return x_sb[0:parts, s, j * dilation:j * dilation + tokens]

        def w_col(j):
            """The fp32 weight of tap ``j`` for the 128 channels of this item, ``[128, 1]``."""
            return w32[0:parts, i, j:j + 1]

        # acc = w0 * x0; acc = (xj * wj) + acc for j = 1, ..., K-1. Each step is fp32 math with one fp32 result.
        last = taps - 1
        nisa.tensor_scalar(dst=acc[0:parts, s, 0:tokens], data=tap(0), op0=nl.multiply, operand0=w_col(0),
                           engine=nisa.engine.vector)
        for j in range(1, taps):
            # The last add writes x.dtype: the fp32 -> bf16 cast of acc.to(x.dtype).
            if j == last:
                dst = pre[0:parts, s, 0:tokens]
            else:
                dst = acc[0:parts, s, 0:tokens]
            nisa.scalar_tensor_tensor(dst=dst, data=tap(j), op0=nl.multiply, operand0=w_col(j), op1=nl.add,
                                      operand1=acc[0:parts, s, 0:tokens])

        # silu on the Scalar engine (fp32 math), then the cast to x.dtype.
        nisa.activation(dst=res[0:parts, s, 0:tokens], op=nl.silu, data=pre[0:parts, s, 0:tokens])

        # Store: 128 rows of T contiguous elements.
        nisa.dma_copy(dst=out.ap(pattern=[[tokens, parts], [1, tokens]], offset=row0 * tokens),
                      src=res[0:parts, s, 0:tokens])
    return out
