# SPDX-License-Identifier: Apache-2.0
"""The MTP-verify PLE conv windows as one NKI kernel (a layout boundary).

The torch path of ``layers._ple_verify`` builds the PLE conv window that ends at each verify token with torch slices of
the conv input ``x = cat(conv_state, gated_normed^T)``: ``torch.stack([x[..., j + 1 : j + 1 + S] for j in range(T)],
dim=1)``. The conv-state chains of the PLE layer make the tensorizer split every later hyper-connection matmul on its
output columns (see kernels/conv_state_copy). The verify windows are the verify-only conv-state chain of that layer. A
kernel call is a boundary for that layout analysis. ``layers._ple_verify`` uses this kernel when ple_conv_verify
cannot run.

Semantics (bit-exact copy, no arithmetic)::

    x: [B, C, S + T]  ->  wins[b, t, c, :] = x[b, c, t + 1 : t + 1 + S]      # wins: [B, T, C, S]

Work item ``(b, i)`` is the 128 channels ``i * 128 .. i * 128 + 127`` of request ``b``. For each token ``t`` the item is
one HBM-to-HBM DMA of 128 rows x S elements (source row stride S + T, destination row stride S). Program ``q`` of ``P``
takes the items ``[q * ceil(N / P), (q + 1) * ceil(N / P))`` of the ``N = B * C / 128`` items, as ple_conv_prefill does.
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


def ple_windows_verify(x: nl.NkiTensor, state_len: int) -> nl.NkiTensor:
    """Return ``wins`` ``[B, T, C, S]`` with ``wins[b, t, c] = x[b, c, t + 1 : t + 1 + S]`` (``S = state_len``).

    Example:
        >>> wins = ple_windows_verify(x, state_len=9)  # doctest: +SKIP
    """
    kernel_assert(len(x.shape) == 3, "x must be [B, C, S + T].")
    batch, channels, width = x.shape
    tokens = width - state_len
    kernel_assert(state_len >= 1 and tokens >= 1, "x must have more than state_len columns.")
    parts = nl.tile_size.pmax
    kernel_assert(channels % parts == 0, "C must be a multiple of 128.")
    n_tiles = channels // parts
    wins = nl.ndarray((batch, tokens, channels, state_len), dtype=x.dtype, buffer=nl.shared_hbm, name="ple_windows")

    programs = nl.num_programs(0) if nl.program_ndim() != 0 else 1
    program = nl.program_id(0) if nl.program_ndim() != 0 else 0
    n_items = batch * n_tiles
    per = div_ceil(n_items, programs)
    i0 = min(n_items, program * per)
    i1 = min(n_items, i0 + per)
    if i0 >= i1:
        return wins  # no work item for this program
    for item in range(i0, i1):
        b = item // n_tiles
        i = item % n_tiles
        row0 = b * channels + i * parts  # the first (b, c) row of x of this item
        for t in range(tokens):
            dst0 = ((b * tokens + t) * channels + i * parts) * state_len
            nisa.dma_copy(dst=wins.ap(pattern=[[state_len, parts], [1, state_len]], offset=dst0),
                          src=x.ap(pattern=[[width, parts], [1, state_len]], offset=row0 * width + t + 1))
    return wins
