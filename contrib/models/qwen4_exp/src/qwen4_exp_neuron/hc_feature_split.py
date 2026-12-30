# SPDX-License-Identifier: Apache-2.0
"""Prefill hyper-connection read of the token split with the FEATURE split over the LNC programs, for steps whose
rows per rank fit one token tile (kernels/hc_fused_sel_fs.py: every program computes phase A and the down projection
for all rows and the up phase for its share of the features, instead of every program streaming all of Wd / Wup for
half of the rows).

On by default; ``QWEN4_EXP_HC_FEATURE_SPLIT=0`` turns it off (read at import). ``install()`` rebinds ONE class
attribute, ``layers.Qwen4ExpGatedResidual._split_local`` -> :func:`split_local_fs`, which is reached only by token-split
steps (at least layers._HCS_MIN_T rows, a multiple of 128: prefill chunks; decode / MTP verify / MTP draft decode
steps never reach it). The choice is made at trace time from the rows per rank ``m`` (static), by
:func:`fs_fits`: ``m <= 128`` (one token tile, the kernel's limit) and the granules split over the programs -> the
feature-split kernel; otherwise (e.g. 2048-token chunks at TP 8: m = 256) the original method, i.e. the model's
row-split hc_cte_sel. prefill_sp's local-row reads choose the same way (:func:`sel_kernel`). No Python state is
written in traced code.
"""

from __future__ import annotations

import os

import nki
import torch

from . import layers as L
from .kernels import hc_fused_sel as _M
from .kernels.hc_fused_sel_fs import _P, _SEL_G, UP_CP, _fs_body

ENABLED = os.environ.get("QWEN4_EXP_HC_FEATURE_SPLIT", "1") != "0"

_ORIG: dict = {}


@nki.jit
def hc_cte_sel_fs(x, gid, wd_t, wup_t, w1, inj, eps: float = 1e-6, hc: int = 4, blk: int = 512):
    """hc_cte_sel (same signature and outputs) with the feature split, phase A in token layout and the rstd multiply
    split Scalar / Vector (fsm 2, tsm 1). N = 64 * K <= 128 rows."""
    return _fs_body(x, gid, wd_t, wup_t, w1, inj, eps, hc, UP_CP, 2, 1)


def fs_fits(m: int, n_programs: int) -> bool:
    """Trace-time gate: can hc_cte_sel_fs compute ``m`` rows per rank on ``n_programs`` LNC programs? One token tile
    (m <= 128), whole 64-row granules, and the programs split 128 and the granules (the kernel's asserts)."""
    if m <= 0 or m % _SEL_G or m > _P:
        return False
    return _P % n_programs == 0 and (m // _SEL_G) % n_programs == 0


def sel_kernel(m: int, n_programs: int):
    """The split-read kernel for ``m`` rows per rank: hc_cte_sel_fs when this lever is installed and :func:`fs_fits`,
    else the model's hc_cte_sel (looked up at call time). Also used by prefill_sp for its local-row reads."""
    return hc_cte_sel_fs if (_ORIG and fs_fits(m, n_programs)) else _M.hc_cte_sel


def split_local_fs(self, x2: torch.Tensor, n: int, m: int, tp):
    """``Qwen4ExpGatedResidual._split_local`` with hc_cte_sel_fs where :func:`fs_fits`, else the original (which
    also keeps the CPU / non-bf16 path). The same granule ids as the original's kernel path."""
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    if not (self._hcf_ready and x2.dtype == torch.bfloat16 and L._kernels_available(x2)
            and fs_fits(m, get_logical_nc_config())):
        return _ORIG["split_local"](self, x2, n, m, tp)
    d = x2.shape[-1]
    rank = L.rank_tensor(tp, x2.device)
    k = m // _SEL_G
    gid = (rank * k + torch.arange(k, dtype=torch.int32, device=x2.device)).clamp(max=n // _SEL_G - 1)
    mixed, w = L._nki(hc_cte_sel_fs)(x=x2.reshape(n // _SEL_G, _SEL_G, d), gid=gid.view(1, k), wd_t=self._hcf_wd_t,
                                     wup_t=self._hcf_wup_t, w1=self._hcf_w1_cte, inj=self._hcf_inj_cte,
                                     eps=self.hc_norm.eps, hc=self.hc)
    return mixed, (w if self.block_inject_weight is not None else None)


def install() -> bool:
    """Rebind ``Qwen4ExpGatedResidual._split_local`` when the switch is on (idempotent)."""
    if not ENABLED:
        return False
    if _SEL_G != _M._SEL_G:
        raise RuntimeError(f"hc_fused_sel_fs._SEL_G {_SEL_G} != hc_fused_sel._SEL_G {_M._SEL_G}")
    _ORIG.setdefault("split_local", L.Qwen4ExpGatedResidual._split_local)
    L.Qwen4ExpGatedResidual._split_local = split_local_fs
    return True
