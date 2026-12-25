# SPDX-License-Identifier: Apache-2.0
"""Segmented global-layer prefill through nkilib ``attention_segmented_cte`` (``prefill_attention_segmented``) on the NKI
CPU simulator, against dense causal attention over [prior; chunk]. The gathered sequence holds the chunk's own rows after
the prior (as in the model, which gathers after its cache write); everything past prior + chunk is poisoned.
Run with ``NKI_SIMULATOR=1``."""

import importlib.util
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1"
    or importlib.util.find_spec("nki") is None
    or importlib.util.find_spec("nkilib") is None,
    reason="needs NKI_SIMULATOR=1 and nki/nkilib",
)
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")


def _mods():
    from test_prefill_attention_sim import _mods as m, _np, _torch

    return m()[0], _np, _torch


@pytest.mark.parametrize(
    "nq, nkv, T, used, width, lnc",
    [
        (8, 1, 512, 0, 2048, 2),  # first chunk (TP4: 8 q heads / 1 kv head)
        (8, 1, 512, 1024, 2048, 2),  # partial prior segment
        (8, 1, 512, 2048, 4096, 2),  # one full 2048 segment
        (8, 1, 512, 2560, 4096, 1),  # full + partial, LNC1
        (2, 1, 4096, 0, 8192, 2),  # chunk longer than the 2048 segment: sliced (unsliced kernel call is wrong here)
        (1, 1, 3072, 2048, 8192, 2),  # sliced, uneven last slice, one q head
        (1, 1, 512, 2560, 4096, 2),  # TP32: one q head (LNC2 sequence split)
    ],
)
def test_segmented_matches_dense(nq, nkv, T, used, width, lnc):
    import nki
    import torch

    m, _np, _torch = _mods()
    d = 512
    g = torch.Generator().manual_seed(nq * 7 + used + T)
    q = torch.randn(nq, T, d, generator=g).to(torch.bfloat16)
    k_all = torch.randn(nkv, width, d, generator=g).to(torch.bfloat16)
    v_all = torch.randn(nkv, width, d, generator=g).to(torch.bfloat16)
    k_all[:, used + T :] = 1e4  # poison: must never be read
    # finite poison: the kernel reads (and masks) whole segments past the used length, so a NaN there would reach the
    # PV matmul as 0 * NaN; in the model those rows are real (finite) cache data (prior_block_ids points unallocated
    # columns at a live block).
    v_all[:, used + T :] = 1e4
    scale = d**-0.5

    def launch(**kw):
        args = {k: (_np(v) if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}
        return _torch(nki.simulate(m.attention_segmented_cte_kernel)[lnc](**args))

    used_t = torch.tensor([used], dtype=torch.int32)
    out = m.prefill_attention_segmented(launch, q, k_all, v_all, used_t, scale).float()
    kk = k_all[:, : used + T].float()
    vv = v_all[:, : used + T].float()
    grp = nq // nkv
    s = torch.einsum("hqd,hkd->hqk", q.float().reshape(nkv, grp * T, d).reshape(nkv * grp, T, d), kk.repeat_interleave(grp, 0)) * scale
    pos = used + torch.arange(T)
    mask = torch.arange(used + T).view(1, -1) <= pos.view(-1, 1)
    s = s.masked_fill(~mask, float("-inf"))
    ref = torch.softmax(s, -1) @ vv.repeat_interleave(grp, 0)
    err = (out - ref).abs().max().item()
    assert torch.isfinite(out).all()
    assert err < 0.02, err
