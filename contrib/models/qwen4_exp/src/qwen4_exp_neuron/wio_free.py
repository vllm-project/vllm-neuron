# SPDX-License-Identifier: Apache-2.0
"""Free the [out, in] weight originals that no served step reads once prefill_wio is on.

On by default; ``QWEN4_EXP_WIO_FREE=0`` turns it off (read at import). Needs prefill_wio (``install()`` returns False
without it). The ``layers.wio_wrap`` Linears (GDN in_proj_* / out_proj, shared experts, shared_expert_gate, PLE key /
value, HC linears, lm_head) and the MoE router (``layers._wio_buffer(gate)``) hold their weight twice: ``weight``
[out, in] and the non-persistent ``_wio_t`` [in, out]. With ``layers._WEIGHTS_IN_OUT_MAX_T = 1 << 20`` their forwards
read ``weight`` only for more than 1 << 20 rows (or 0 rows), and every other reader (``_wio_fill``, ``_hc_fill`` /
``_hca_fill``, ``_moe_block_fill``) is a load_state_dict post-hook. ``install()`` wraps ``Qwen4ExpForCausalLM`` and
``Qwen4ExpMTP.load_weights``: after the original returns, each such ``weight`` becomes an empty Parameter of the same
dtype, so it never goes to the device. A traced step that still read one would fail at trace time (F.linear on a [0]
weight), not silently. Measured on Qwen3.8-Flash-Next at TP 8: 2.10 GiB per rank (the HC linears are replicated), which
is what lets MTP load at max-model-len 49152. Traced code is unchanged: an unused weight is not a graph input.
"""

from __future__ import annotations

import functools
import logging
import os

import torch
from torch import nn

from . import layers as L

ENABLED = os.environ.get("QWEN4_EXP_WIO_FREE", "1") != "0"
_log = logging.getLogger(__name__)


def free_originals(model: nn.Module) -> tuple[int, int]:
    """Replace the [out, in] weight of every module with a filled [in, out] copy by an empty Parameter.
    Returns (tensors, bytes). Raises if the copies are not the only reader or a weight is shared."""
    if L._WEIGHTS_IN_OUT_MAX_T < (1 << 20):
        raise RuntimeError(f"wio_free needs prefill_wio (layers._WEIGHTS_IN_OUT_MAX_T = {L._WEIGHTS_IN_OUT_MAX_T})")
    n = nbytes = 0
    seen: dict[int, str] = {}
    for name, mod in model.named_modules():
        w = mod._parameters.get("weight")
        if w is None or not getattr(mod, "_wio_ready", False):
            continue
        wt = mod._buffers.get("_wio_t")
        if w.is_meta or w.numel() == 0 or wt is None or tuple(wt.shape) != (w.shape[1], w.shape[0]):
            continue
        if wt.data_ptr() == w.data_ptr():
            raise RuntimeError(f"{name}: _wio_t shares the weight storage")
        if w.data_ptr() in seen:
            raise RuntimeError(f"{name}: weight shared with {seen[w.data_ptr()]} (tied); not freed")
        seen[w.data_ptr()] = name
        nbytes += w.nbytes
        n += 1
        mod._parameters["weight"] = nn.Parameter(torch.empty(0, dtype=w.dtype, device=w.device), requires_grad=False)
    return n, nbytes


def _wrap(cls) -> None:
    orig = cls.load_weights
    if getattr(orig, "_wio_free", False):
        return

    @functools.wraps(orig)
    def load_weights(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        n, nbytes = free_originals(self)
        _log.info("wio_free: %s freed %d [out, in] weights, %.3f GiB", type(self).__name__, n, nbytes / 2**30)
        return out

    load_weights._wio_free = True
    cls.load_weights = load_weights


def install() -> bool:
    if not ENABLED or L._WEIGHTS_IN_OUT_MAX_T < (1 << 20):
        return False
    from .model_bf16 import Qwen4ExpForCausalLM
    from .mtp import Qwen4ExpMTP

    _wrap(Qwen4ExpForCausalLM)
    _wrap(Qwen4ExpMTP)
    return True
