# SPDX-License-Identifier: Apache-2.0
"""Give a decode conv state its model shape and dtype in one DMA.

The V2 state read returns a conv state as fp32 rows of the state pool. In the graph, a reshape of those rows to
``[B, C, K]`` before the model makes the tensorizer split every hyper-connection matmul after layer 0 on its output
columns. A kernel call is a boundary for that analysis. This kernel copies ``[B, C * K]`` (any dtype) to ``[B, C, K]`` in ``out_dtype`` with one HBM-to-HBM DMA; the
DMA does the cast. The bytes keep their order, so the values are those of ``x.reshape(B, C, K).to(out_dtype)``.
"""

from __future__ import annotations

import nki.isa as nisa
import nki.language as nl


def kernel_assert(condition: bool, error_text: str) -> None:
    """Raise an NKI kernel validation error (NCC_INKI016) if ``condition`` is false."""
    if not condition:
        raise AssertionError(f"[NCC_INKI016] Kernel validation exception: {error_text}")


def conv_state_copy(rows: nl.NkiTensor, channels: int, taps: int, out_dtype) -> nl.NkiTensor:
    """Copy ``rows`` ``[B, channels * taps]`` to a new ``[B, channels, taps]`` tensor of ``out_dtype``.

    Example:
        >>> state = conv_state_copy(rows, channels=1280, taps=4, out_dtype=nl.bfloat16)  # doctest: +SKIP
    """
    batch, width = rows.shape
    kernel_assert(width == channels * taps, "The row width must be channels * taps. Check the conv-state shape.")
    out = nl.ndarray((batch, channels, taps), dtype=out_dtype, buffer=nl.shared_hbm, name="conv_state_out")
    if nl.program_ndim() != 0 and nl.program_id(axis=0) == 1:
        return out  # LNC=2: the first program does the copy
    nisa.dma_copy(dst=out.reshape((batch, width)), src=rows)
    return out


def conv_state_copy_torch_ref(rows, channels: int, taps: int, out_dtype):
    """Torch reference of :func:`conv_state_copy` (``out_dtype`` is a torch dtype)."""
    return rows.reshape(rows.shape[0], channels, taps).to(out_dtype)
