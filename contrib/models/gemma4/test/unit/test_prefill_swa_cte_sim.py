# SPDX-License-Identifier: Apache-2.0
"""Vendored sliding-window ``attention_cte`` (``src/kernels/nkilib_swa_cte/``) against the installed nkilib 2.34 kernel and an
fp32 reference, on the NKI CPU simulator.

Run with ``NKI_SIMULATOR=1`` (skipped otherwise): ``NKI_SIMULATOR=1 pytest --noconftest test/unit/test_prefill_swa_cte_sim.py``.

Shapes are the Gemma 4 31B sliding layers (head_dim 256, window 1024) at one rank of TP4 / TP16 / TP32 (8/4, 2/1, 1/1 heads)
and the window-512 sliding layers of Gemma 4 E2B / E4B and Gemma 3 1B (2/1, 1/1 heads at TP4) with the model's 544-token
trailing-window prior (a regression test for a chunk whose first PV tile mixes prior and active keys),
called as ``prefill_attention.py`` calls them: scale folded into Q, K as ``[heads, d, S]``, fp32 softmax. Covered: one and
several flash-attention sections (a K length above 5120 at head_dim 256), LNC1 and LNC2 (LNC2 with one head shards the
sequence), a ragged length, and a segmented chunk with a windowed prior at several ``prior_used_len`` values (prior rows past it
poisoned). The copy differs from the installed kernel only by rounding (it stops the causal-diagonal tile at the last visible
key), so it is held to the same fp32-reference tolerance as the installed kernel and to a few bf16 ulps of it.

Simulator result only; hardware validation is still required.
"""

import importlib.util
import os
import pathlib

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1"
    or importlib.util.find_spec("nki") is None
    or importlib.util.find_spec("nkilib") is None,
    reason="needs NKI_SIMULATOR=1 and nki/nkilib",
)

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

_VEND = (
    pathlib.Path(__file__).resolve().parents[2]
    / "src"
    / "kernels"
    / "nkilib_swa_cte"
    / "attention_cte.py"
)
W = 1024
D = 256


def _vendored():
    spec = importlib.util.spec_from_file_location("_g4_swa_cte_test", _VEND)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.attention_cte


def _bf(t):
    import ml_dtypes

    return (
        t.contiguous().view(__import__("torch").int16).numpy().view(ml_dtypes.bfloat16)
    )


def _ref(q, k, v, kp, vp, used, w=W):
    import torch

    nh, t, _ = q.shape
    g = nh // k.shape[0]
    kk = torch.cat([kp[:, :used], k], 1) if kp is not None else k
    vv = torch.cat([vp[:, :used], v], 1) if vp is not None else v
    qpos = torch.arange(t)[:, None] + used
    kpos = torch.arange(kk.shape[1])[None]
    ok = (kpos <= qpos) & ((qpos - kpos) < w)
    out = []
    for h in range(nh):
        s = (q[h].float() @ kk[h // g].float().T).masked_fill(~ok, float("-inf"))
        out.append(s.softmax(-1) @ vv[h // g].float())
    return torch.stack(out)


def _run(fn, lnc, q, k, v, kp, vp, used, w=W):
    import nki
    import nki.language as nl
    import torch

    kw = dict(
        q=_bf(q),
        k=_bf(k.transpose(1, 2)),
        v=_bf(v),
        scale=1.0,
        causal_mask=True,
        sliding_window=w,
        tp_q=True,
        tp_k=False,
        tp_out=False,
        cache_softmax=False,
        softmax_dtype=nl.float32,
    )
    if kp is not None:
        kw.update(
            k_prior=_bf(kp.transpose(1, 2)),
            v_prior=_bf(vp),
            prior_used_len=np.array([used], np.int32),
        )
    out = np.asarray(nki.simulate(nki.jit()(fn))[lnc](**kw))
    return torch.from_numpy(out.view(np.int16).copy()).view(torch.bfloat16).float()


CASES = [
    # (nh, nkv, T, P, used, lnc)
    (1, 1, 6144, 0, 0, 2),  # TP32, LNC2 sequence split, 2 sections
    (2, 1, 6144, 0, 0, 2),  # TP16, 2 sections
    (4, 2, 8192, 0, 0, 2),  # GQA, 2 sections
    (2, 1, 4096, 0, 0, 2),  # one section
    (2, 1, 1000, 0, 0, 1),  # ragged
    (2, 1, 8192, 1056, 1024, 2),  # chunk + full window prior
    (2, 1, 8192, 1056, 512, 2),
    (2, 1, 4096, 1056, 0, 2),  # prior present but empty
    (4, 2, 2048, 1056, 800, 1),
]
# Window 512 (Gemma 4 E2B / E4B, Gemma 3 1B: 2/1 and 1/1 heads per TP4 rank), prior = the model's trailing window
# (ceil(512 / 32) + 1 = 17 blocks = 544 tokens, or 18 blocks of 32 = 576) with (nh, nkv, T, P, used, lnc, window).
CASES_W512 = [
    (2, 1, 2048, 544, 512, 2, 512),
    (2, 1, 2048, 544, 300, 1, 512),
    (1, 1, 1024, 544, 512, 2, 512),
    (1, 1, 4096, 576, 552, 2, 512),
    (2, 1, 8192, 544, 0, 2, 512),
    (2, 1, 512, 544, 512, 1, 512),
    (2, 1, 6144, 0, 0, 2, 512),
    (2, 1, 2048, 16384, 9000, 2, 512),
    # Window 1024 with a prior narrower than 512 (not the model's trailing prior, which is >= 1040): the same condition.
    (2, 1, 2048, 480, 480, 2, 1024),
]


@pytest.mark.parametrize(
    "nh,nkv,T,P,used,lnc,w",
    [c + (W,) for c in CASES] + CASES_W512,
)
def test_vendored_matches_stock_and_reference(nh, nkv, T, P, used, lnc, w):
    import torch
    from nkilib.core.attention.attention_cte import attention_cte as stock

    g = torch.Generator().manual_seed(70)
    q = (torch.randn(nh, T, D, generator=g) * D**-0.5 * 2).bfloat16()
    k = torch.randn(nkv, T, D, generator=g).bfloat16()
    v = torch.randn(nkv, T, D, generator=g).bfloat16()
    kp = vp = None
    if P:
        kp = torch.randn(nkv, P, D, generator=g).bfloat16()
        vp = torch.randn(nkv, P, D, generator=g).bfloat16()
        kp[:, used:] = 30.0  # read past prior_used_len would show
        vp[:, used:] = 1e4
    ref = _ref(q, k, v, kp, vp, used, w)
    o_stock = _run(stock, lnc, q, k, v, kp, vp, used, w)
    o_vend = _run(_vendored(), lnc, q, k, v, kp, vp, used, w)
    assert not o_vend.isnan().any()
    e_stock = (o_stock - ref).abs().max().item()
    e_vend = (o_vend - ref).abs().max().item()
    assert e_vend < 2e-2, e_vend
    assert e_vend <= e_stock * 1.25 + 1e-3, (e_vend, e_stock)
    assert (o_vend - o_stock).abs().max().item() < 4e-3


def test_window512_chunk_with_trailing_prior_regression():
    """Task 078: window 512, a 2048-token chunk after 512 cached tokens, the model's 544-token trailing prior.

    The prior is padded to 1024 keys, so the first 2048-key PV tile holds the prior AND active keys 0..1023. The copy
    used to drop that tile for Q groups that see no prior key (queries >= 511), so with the PV sum accumulated in PSUM
    nobody evicted their output: rows 512..1023 came back wrong (max error ~5). Every row must match the reference.
    """
    import torch

    g = torch.Generator().manual_seed(78)
    nh, nkv, T, P, used, w = 2, 1, 2048, 544, 512, 512
    q = (torch.randn(nh, T, D, generator=g) * D**-0.5 * 2).bfloat16()
    k = torch.randn(nkv, T, D, generator=g).bfloat16()
    v = torch.randn(nkv, T, D, generator=g).bfloat16()
    kp = torch.randn(nkv, P, D, generator=g).bfloat16()
    vp = torch.randn(nkv, P, D, generator=g).bfloat16()
    kp[:, used:] = 30.0
    vp[:, used:] = 1e4
    ref = _ref(q, k, v, kp, vp, used, w)
    for lnc in (1, 2):
        err = (
            (_run(_vendored(), lnc, q, k, v, kp, vp, used, w) - ref)
            .abs()
            .amax(dim=(0, 2))
        )
        assert err[512:1024].max().item() < 2e-2, (lnc, err[512:1024].max().item())
        assert err.max().item() < 2e-2, (lnc, err.max().item())


def test_switches_off_is_bit_identical_to_stock(monkeypatch):
    """Every gemma4 switch off -> the copy emits the stock 2.34 instruction stream (same output bit for bit)."""
    import torch
    from nkilib.core.attention.attention_cte import attention_cte as stock

    for k_, v_ in dict(
        G4_SWA_CTE_SKIP="0",
        G4_SWA_CTE_RSEL="0",
        G4_SWA_CTE_DGE="default",
        G4_SWA_CTE_CAP="0",
    ).items():
        monkeypatch.setenv(k_, v_)
    vend = _vendored()
    g = torch.Generator().manual_seed(7)
    q = (torch.randn(2, 6144, D, generator=g) * D**-0.5 * 2).bfloat16()
    k = torch.randn(1, 6144, D, generator=g).bfloat16()
    v = torch.randn(1, 6144, D, generator=g).bfloat16()
    assert torch.equal(
        _run(stock, 2, q, k, v, None, None, 0), _run(vend, 2, q, k, v, None, None, 0)
    )


def test_no_cap_is_bit_identical_to_stock(monkeypatch):
    """Section / prior skipping, range_select and the DMA mode alone change no value (only the diagonal cap rounds)."""
    import torch
    from nkilib.core.attention.attention_cte import attention_cte as stock

    monkeypatch.setenv("G4_SWA_CTE_CAP", "0")
    vend = _vendored()
    g = torch.Generator().manual_seed(8)
    q = (torch.randn(2, 8192, D, generator=g) * D**-0.5 * 2).bfloat16()
    k = torch.randn(1, 8192, D, generator=g).bfloat16()
    v = torch.randn(1, 8192, D, generator=g).bfloat16()
    kp = torch.randn(1, 1056, D, generator=g).bfloat16()
    vp = torch.randn(1, 1056, D, generator=g).bfloat16()
    used = 1024
    assert torch.equal(
        _run(stock, 2, q, k, v, kp, vp, used), _run(vend, 2, q, k, v, kp, vp, used)
    )


def test_default_dispatch_is_vendored_for_sliding_layers():
    """``GEMMA4_SWA_PREFILL_KERNEL`` default: sliding-window layers call the copy, full-attention layers the installed kernel."""
    from test_prefill_attention_sim import _mods

    m = _mods()[0]
    if os.environ.get("GEMMA4_SWA_PREFILL_KERNEL", "vendored") != "vendored":
        pytest.skip("GEMMA4_SWA_PREFILL_KERNEL overridden")
    assert m.prefill_kernel_for(1024) is m.attention_cte_swa_kernel
    assert m.prefill_kernel_for(None) is m.attention_cte_kernel
    assert m.prefill_kernel_for(0) is m.attention_cte_kernel
