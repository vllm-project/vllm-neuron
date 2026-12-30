# SPDX-License-Identifier: Apache-2.0
"""Prefill projections read the [in, out] weight copies.

On by default; ``QWEN4_EXP_PREFILL_WIO=0`` turns it off (read at import). ``install()`` sets the module global
``layers._WEIGHTS_IN_OUT_MAX_T`` from 32 to 1 << 20. Its readers look it up at call time:

  layers._wio_forward_rows               (every wio_wrap Linear: GDN in_proj_qkv / z / b / a, out_proj, shared expert
                                         gate / up / down, shared_expert_gate, PLE key / value, HC linears, lm_head)
  layers.Qwen4ExpSparseMoe._routed_kernels and gdn_ckpt.routed_kernels_local (router weights)

Rows <= 32 take the same branch as before, so a graph whose projections all have <= 32 rows (decode / verify /
draft-decode graphs; decode-shaped steps above 32 rows that are not a multiple of 128 are cut into 32-row chunks by
_drc_linear before the check) is unchanged. Graphs with > 32 rows (target prefill, MTP draft prefill) run
torch.matmul(x, W_t) on the [in, out] copy instead of F.linear(x, W), which removes neuronx-cc's per-call PE transposes
of the [out, in] weights. No Python frame is added to any traced path; no new buffer (the copies already exist).
"""

from __future__ import annotations

import os

from . import layers as L

ENABLED = os.environ.get("QWEN4_EXP_PREFILL_WIO", "1") != "0"
NEW_MAX_T = 1 << 20

_ORIG: dict = {}


def install() -> bool:
    """Raise ``layers._WEIGHTS_IN_OUT_MAX_T`` when the switch is on (idempotent)."""
    if not ENABLED:
        return False
    cur = L._WEIGHTS_IN_OUT_MAX_T
    if "max_t" not in _ORIG:
        if type(cur) is not int or cur != 32:
            raise RuntimeError(f"layers._WEIGHTS_IN_OUT_MAX_T = {cur!r}, expected 32")
        _ORIG["max_t"] = cur
    L._WEIGHTS_IN_OUT_MAX_T = NEW_MAX_T
    return True
