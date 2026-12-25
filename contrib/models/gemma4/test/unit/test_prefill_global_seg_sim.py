# SPDX-License-Identifier: Apache-2.0
"""Segmented global-layer prefill through nkilib ``attention_segmented_cte`` (``prefill_attention_segmented``) on the NKI
CPU simulator, against dense causal attention over [prior; chunk]. The gathered sequence holds the chunk's own rows after
the prior (as in the model, which gathers after its cache write); everything past prior + chunk is poisoned.
Default kernel = the vendored fixed copy (``nkilib_segcte/``), one call per chunk; the stock-kernel arm slices queries.
Negative control: the installed nkilib 2.34 kernel called single-shot on a chunk longer than one flash section is wrong.
Run with ``NKI_SIMULATOR=1``."""

import importlib.util
import os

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


_CASES = [
    (8, 1, 512, 0, 2048, 2),  # first chunk (TP4: 8 q heads / 1 kv head)
    (8, 1, 512, 1024, 2048, 2),  # partial prior segment
    (8, 1, 512, 2048, 4096, 2),  # one full 2048 segment
    (8, 1, 512, 2560, 4096, 1),  # full + partial, LNC1
    (
        2,
        1,
        4096,
        0,
        8192,
        2,
    ),  # chunk longer than the 2048 segment: sliced (unsliced kernel call is wrong here)
    (1, 1, 3072, 2048, 8192, 2),  # sliced, uneven last slice, one q head
    (1, 1, 512, 2560, 4096, 2),  # TP32: one q head (LNC2 sequence split)
    (
        8,
        1,
        4096,
        4096,
        12288,
        2,
    ),  # TP4 chunk 4096 with a 4096 prior (two flash sections per active span)
    (1, 1, 8192, 24576, 34816, 2),  # TP32 chunk 8192 with 24K cached (four sections)
]


def _run(nq, nkv, T, used, width, lnc, kernel, slice_queries):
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
        args = {
            k: (_np(v) if isinstance(v, torch.Tensor) else v) for k, v in kw.items()
        }
        return _torch(nki.simulate(getattr(m, kernel))[lnc](**args))

    used_t = torch.tensor([used], dtype=torch.int32)
    out = m.prefill_attention_segmented(
        launch, q, k_all, v_all, used_t, scale, slice_queries=slice_queries
    ).float()
    kk = k_all[:, : used + T].float()
    vv = v_all[:, : used + T].float()
    grp = nq // nkv
    s = (
        torch.einsum(
            "hqd,hkd->hqk",
            q.float().reshape(nkv, grp * T, d).reshape(nkv * grp, T, d),
            kk.repeat_interleave(grp, 0),
        )
        * scale
    )
    pos = used + torch.arange(T)
    mask = torch.arange(used + T).view(1, -1) <= pos.view(-1, 1)
    s = s.masked_fill(~mask, float("-inf"))
    ref = torch.softmax(s, -1) @ vv.repeat_interleave(grp, 0)
    assert torch.isfinite(out).all()
    return (out - ref).abs().max().item()


@pytest.mark.parametrize("nq, nkv, T, used, width, lnc", _CASES)
def test_segmented_matches_dense(nq, nkv, T, used, width, lnc):
    """Vendored fixed kernel, one call per chunk (the default)."""
    err = _run(
        nq, nkv, T, used, width, lnc, "attention_segmented_cte_fixed_kernel", False
    )
    assert err < 0.02, err


@pytest.mark.parametrize(
    "nq, nkv, T, used, width, lnc", [c for c in _CASES if c[2] > 2048]
)
def test_stock_sliced_matches_dense(nq, nkv, T, used, width, lnc):
    """Installed 2.34 kernel per 2048-query slice (GEMMA4_PREFILL_SEG_KERNEL=stock)."""
    err = _run(
        nq, nkv, T, used, width, lnc, "attention_segmented_cte_stock_kernel", True
    )
    assert err < 0.02, err


@pytest.mark.parametrize(
    "nq, nkv, T, used, width, lnc", [(2, 1, 4096, 0, 8192, 2), (2, 1, 3072, 0, 4096, 2)]
)
def test_stock_single_shot_is_wrong(nq, nkv, T, used, width, lnc):
    """Negative control: the installed 2.34 kernel single-shot on a chunk over 2560 tokens at d 512 drops keys."""
    err = _run(
        nq, nkv, T, used, width, lnc, "attention_segmented_cte_stock_kernel", False
    )
    assert err > 0.05, err


def test_installed_kernel_still_needs_the_copy():
    """Fails once the installed nkilib runs every flash section (then delete nkilib_segcte/ and the slicing)."""
    import inspect

    from nkilib.core.attention import fused_segmented_attention as f

    assert "_run_later_sections" not in inspect.getsource(f)
