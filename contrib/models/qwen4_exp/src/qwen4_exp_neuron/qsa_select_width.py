# SPDX-License-Identifier: Apache-2.0
"""QSA prefill block selection with each 128-row tile's passes cut to the tile's used width
(kernels/qsa_select_width.py: the width comes from the rows' ``complete``; only that width is loaded, searched and
stored).

On by default; ``QWEN4_EXP_QSA_SELECT_WIDTH=0`` turns it off (read at import). It needs the QSA prefill lever
(qsa_prefill_v2): with that off, nothing is patched and ``install()`` returns False. ``install()`` rebinds ONE module
attribute, ``qsa_prefill_v2.select_blocks`` -> :func:`select_blocks_width`; its only caller is
qsa_prefill_v2.paged_prefill_qsa_v2 (QSA prefill chunks, never a decode / verify / draft step), which looks it up at
call time.

The mask equals select_blocks' bit for bit: columns j < complete[r] of the kernel output are qsa_select_v1's (they lie
below the tile's width), column j == complete[r] is forced on and columns j > complete[r] off by the same two lines as
in select_blocks, so the undefined kernel columns (>= the tile's width >= complete[r]) never reach the result. This
needs the caller's scores to be -inf at j >= complete (layers._qsa_cheap_scores: torch.where(valid, scores, -inf)).
:func:`width_fits` (trace time, from nb) keeps select_blocks where the kernel's shape limits do not hold.
"""

from __future__ import annotations

import os

import torch

from . import layers as L
from . import levers
from . import qsa_prefill_v2 as _P
from .kernels.qsa_select_width import DCH, qsa_select_width

ENABLED = os.environ.get("QWEN4_EXP_QSA_SELECT_WIDTH", "1") != "0"

# trn2 usable SBUF bytes per partition (nki.language.tile_size.sbuf_fmax_bytes, gen3); the kernel needs
# (4 * 2 + 4) * nb bytes per partition with its default double buffering (pf 1).
_SBUF_FMAX_BYTES = 212984

_ORIG: dict = {}


def width_fits(nb: int) -> bool:
    """Trace-time gate on the block count ``nb``: whole DMA chunks and the SBUF limit of the kernel (its asserts; the
    row-count asserts are qsa_select_v1's, which select_blocks already meets)."""
    return nb > 0 and nb % DCH == 0 and nb < 65536 and 12 * nb <= _SBUF_FMAX_BYTES


def select_blocks_width(scores: torch.Tensor, complete: torch.Tensor, k: int) -> torch.Tensor:
    """``[B, T, nb]`` bool: the selected complete blocks or the open block (``j == complete``), ``j <= complete``."""
    b, t, nb = scores.shape
    if scores.device.type == "cpu" or not width_fits(nb):
        return _ORIG["select_blocks"](scores, complete, k)
    j = torch.arange(nb, device=scores.device).view(1, 1, nb)
    c = complete.unsqueeze(-1)
    sel = L._nki(qsa_select_width)(scores=scores.reshape(b * t, nb).contiguous(),
                                   complete=complete.reshape(b * t, 1).to(torch.int32), k=k)
    sel = sel.view(b, t, nb).to(torch.bool)
    return (sel | (j == c)) & (j <= c)


def install() -> bool:
    """Rebind ``qsa_prefill_v2.select_blocks`` when this switch and the QSA prefill lever are on (idempotent)."""
    if not (ENABLED and levers.enabled("qsa_prefill_v2") and _P.ENABLED):
        return False
    _ORIG.setdefault("select_blocks", _P.select_blocks)
    _P.select_blocks = select_blocks_width
    return True
