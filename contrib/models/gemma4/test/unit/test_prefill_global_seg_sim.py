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
        launch, q, k_all, v_all, used_t, scale, slice_queries=slice_queries, lnc=lnc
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


@pytest.mark.parametrize(
    "nq, nkv, T, used, width, lnc",
    [
        (
            2,
            1,
            8192,
            2048,
            12288,
            2,
        ),  # TP16 long-tier chunk: over the SBUF limit single-shot -> 2 x 4096
        (
            1,
            1,
            8192,
            2048,
            12288,
            2,
        ),  # TP32: one folded head, LNC2 sequence split, one call
    ],
)
def test_fixed_default_slicing_matches_dense(nq, nkv, T, used, width, lnc):
    """Vendored kernel with the default slicing (``segmented_query_step``), as the model calls it."""
    err = _run(
        nq, nkv, T, used, width, lnc, "attention_segmented_cte_fixed_kernel", None
    )
    assert err < 0.02, err


def test_segmented_query_step():
    m, _, _ = _mods()
    step = m.segmented_query_step
    assert step(8192, 512, 2, 2, fixed=True) == 4096  # TP16 (2 q heads per rank)
    assert step(8192, 512, 1, 2, fixed=True) == 8192  # TP32 (LNC2 sequence split)
    assert step(4096, 512, 8, 2, fixed=True) == 4096  # TP4
    assert step(6144, 512, 2, 2, fixed=True) == 6144
    assert step(16384, 512, 2, 2, fixed=True) == 5504  # 3 equal slices, multiple of 128
    assert step(8192, 512, 1, 1, fixed=True) == 4096  # LNC1: no sequence split
    assert step(8192, 256, 2, 2, fixed=True) == 8192
    assert step(8192, 512, 2, 2, fixed=False) == 2048  # stock kernel


@pytest.mark.parametrize(
    "nq, T, lnc, fits",
    [
        (2, 6144, 2, True),
        (8, 6144, 2, True),
        (2, 8192, 2, False),
        (4, 8192, 2, False),
        (1, 8192, 2, True),
        (1, 8192, 1, False),
    ],
)
def test_fixed_kernel_sbuf_limit(nq, T, lnc, fits):
    """The SBUF limit behind ``segmented_query_step`` (head_dim 512): one call of the vendored kernel fits up to 6144
    queries, 8192 for one folded head at LNC2; above that the allocator runs past the 212,984 bytes per partition (on
    trn2 the TP16 8192-query chunk fails to compile, NCC_INLA001). Pins the table if the kernel's buffers change."""
    import nki
    import numpy as np
    import ml_dtypes

    m, _, _ = _mods()
    d, bs = 512, 128
    nb = (2048 + T + 2048) // bs
    bf = ml_dtypes.bfloat16
    rng = np.random.default_rng(1)
    kw = dict(
        q=(rng.standard_normal((nq, T, d)) * 0.05).astype(bf),
        k_cache=rng.standard_normal((nb, 1, bs, d)).astype(bf),
        v_cache=rng.standard_normal((nb, 1, bs, d)).astype(bf),
        block_tables=np.arange(nb, dtype=np.int32).reshape(1, nb),
        prior_tokens=np.array([[2048]], np.int32),
        block_size=bs,
        prior_seg_size=2048,
        scale=1.0,
        tp_q=True,
        tp_out=False,
        sliding_window=None,
        num_q_heads=nq,
    )
    assert (m.segmented_query_step(T, d, nq, lnc, fixed=True) == T) == fits
    if fits:
        return  # the fitting shapes run end to end in the tests above
    with pytest.raises(Exception, match="bytes per partition"):
        nki.simulate(m.attention_segmented_cte_fixed_kernel)[lnc](**kw)


def test_installed_kernel_still_needs_the_copy():
    """Fails once the installed nkilib runs every flash section (then delete nkilib_segcte/ and the slicing)."""
    import inspect

    from nkilib.core.attention import fused_segmented_attention as f

    assert "_run_later_sections" not in inspect.getsource(f)
