# SPDX-License-Identifier: Apache-2.0
"""Opt-in selective decode MoE kernel (``src/kernels/moe_sel_decode.py``, ``GEMMA4_MOE_DECODE=sel``) at the Gemma 4
26B-A4B TP=4 rank shape: 128 experts on every rank, top-8, I 176 per rank, H 3072 (2816 padded), bf16, POST_SCALE.

CPU (torch only, no vLLM / nki):

- the selection drops nothing: ``emulate(rounding="torch")`` equals ``torch_ops.geglu_experts_torch`` bit for bit, and
  a control that skips one routed expert does not;
- the kernel's arithmetic (``emulate()``) is within 1.2x of the torch BF16 experts' error against an fp32 reference
  (three-way ratio R), padding rows (all-zero affinities) are exactly 0;
- the static slot count covers the worst-case routing; ``supported()`` rejects shapes over the SBUF budget;
- decode padding rows that still carry top-k affinities are zeroed by ``zero_padding_rows`` (as ``moe.py`` does on the
  ``sel`` path), so they route to no expert, and the real rows' output is unchanged bit for bit;
- ``kernel_rev()`` falls back to 0 without a readable source file.

Simulator (``NKI_SIMULATOR=1``, needs ``nki``): ``nki.simulate`` of the kernel meets the same R bound, with no NaN and
exact zeros on padding rows and on the padded H columns. The simulator is not bit-equal to ``emulate()``; the test
bounds the difference per element (one bf16 step of the element plus 4 bf16 steps of the output RMS, for near-zero
outputs) and to 1e-3 of the output norm. Simulator results only;
hardware validation is separate.

    pytest --noconftest contrib/models/gemma4/test/unit/test_moe_sel_decode.py -v
    NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_moe_sel_decode.py -v
"""

import importlib.util
import os
import pathlib
import sys

import pytest
import torch

_SRC = pathlib.Path(__file__).resolve().parents[2] / "src"


def _load(name: str, rel: str):
    key = f"_gemma4_test_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, _SRC / rel)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


K = _load("moe_sel_decode", "kernels/moe_sel_decode.py")
TO = _load("torch_ops", "torch_ops.py")

E, TOPK, H, HP, I_R = 128, 8, 2816, 3072, 176
CASES = [(1, 0), (2, 0), (4, 0), (4, 1), (8, 1), (16, 2), (32, 2)]


def _inputs(T: int, seed: int, pad_rows: int = 0):
    g = torch.Generator().manual_seed(seed)
    gu = torch.zeros(E, HP, 2, I_R)
    gu[:, :H] = torch.randn(E, H, 2, I_R, generator=g) * 0.02
    dn = torch.zeros(E, I_R, HP)
    dn[:, :, :H] = torch.randn(E, I_R, H, generator=g) * 0.02
    x = torch.zeros(T, HP)
    x[:, :H] = torch.randn(T, H, generator=g)
    aff = torch.zeros(T, E)
    for t in range(T):
        idx = torch.randperm(E, generator=g)[:TOPK]
        if t < 2:  # two tokens share one expert
            idx[0] = 3
        v = torch.rand(TOPK, generator=g) + 0.1
        aff[t, idx] = v / v.sum()
    if pad_rows:
        aff[T - pad_rows :] = 0
    # The kernel takes the affinities in bf16 (moe.py casts them); use the same values for every reference.
    return x.bfloat16(), gu.bfloat16(), dn.bfloat16(), aff.bfloat16()


def _ratio(out, x, gu, dn, aff):
    ref_bf16 = TO.geglu_experts_torch(x, gu, dn, aff)
    ref_fp32 = K.emulate(x, gu, dn, aff, 0, TOPK, rounding="fp32")
    return (
        (out.float() - ref_fp32).norm() / (ref_bf16.float() - ref_fp32).norm()
    ).item()


@pytest.mark.parametrize("T, pad", CASES)
def test_selection_drops_nothing(T: int, pad: int) -> None:
    x, gu, dn, aff = _inputs(T, seed=100 + T + pad, pad_rows=pad)
    ref = TO.geglu_experts_torch(x, gu, dn, aff)
    assert torch.equal(K.emulate(x, gu, dn, aff, 0, TOPK, rounding="torch"), ref)

    routed = torch.nonzero((aff != 0).any(0)).flatten()
    drop = aff.clone()
    drop[:, int(routed[0])] = 0
    assert not torch.equal(K.emulate(x, gu, dn, drop, 0, TOPK, rounding="torch"), ref)


@pytest.mark.parametrize("T, pad", CASES)
def test_kernel_arithmetic_error_ratio(T: int, pad: int) -> None:
    x, gu, dn, aff = _inputs(T, seed=200 + T + pad, pad_rows=pad)
    out = K.emulate(x, gu, dn, aff, 0, TOPK)
    assert out.dtype == torch.bfloat16 and out.shape == (T, HP)
    r = _ratio(out, x, gu, dn, aff)
    assert r <= 1.2, f"three-way R = {r:.3f} > 1.2"
    if pad:
        assert torch.count_nonzero(out[T - pad :]) == 0


@pytest.mark.parametrize("T", [1, 2, 4, 16, 32, 128])
def test_slot_count_covers_worst_case_routing(T: int) -> None:
    for npg in (1, 2):
        s = K.n_slots(T, E, TOPK, npg)
        assert s >= min(E, T * TOPK) and s % npg == 0
    assert K.supported(T, HP, I_R, E)
    assert not K.supported(K.MAX_TOKENS + 1, HP, I_R, E)


BLOCK = 32


def _pad_slots(T: int, pad: int) -> torch.Tensor:
    """Decode slot_mapping: real rows in blocks >= 1, padding rows on the null block (0) or PAD_SLOT_ID (-1)."""
    slots = torch.arange(T) + 5 * BLOCK
    for i, t in enumerate(range(T - pad, T)):
        slots[t] = -1 if i % 2 else 0
    return slots


@pytest.mark.parametrize("T, pad", [(4, 1), (8, 3), (32, 7)])
def test_padding_rows_with_affinities_route_nowhere(T: int, pad: int) -> None:
    x, gu, dn, aff = _inputs(
        T, seed=400 + T + pad
    )  # every row, padding included, carries top-k affinities
    valid = K.token_valid_from_slots(_pad_slots(T, pad), BLOCK)
    assert valid.tolist() == [True] * (T - pad) + [False] * pad
    masked = K.zero_padding_rows(aff, valid)
    assert torch.count_nonzero(masked[T - pad :]) == 0
    assert torch.equal(masked[: T - pad], aff[: T - pad])

    # Unmasked, the padding rows route like real tokens (output nonzero, more routed experts).
    def routed(a):
        return int((a != 0).any(0).sum())

    assert routed(masked) <= routed(aff)
    assert torch.count_nonzero(K.emulate(x, gu, dn, aff, 0, TOPK)[T - pad :]) > 0
    out = K.emulate(x, gu, dn, masked, 0, TOPK)
    assert torch.count_nonzero(out[T - pad :]) == 0
    ref = K.emulate(x[: T - pad], gu, dn, aff[: T - pad], 0, TOPK)
    assert torch.equal(out[: T - pad], ref)


def test_supported_respects_sbuf_budget() -> None:
    for T in (1, 32, 128):
        assert K.supported(T, HP, I_R, E)  # 26B-A4B TP 4
    assert K.supported(128, 2816, 704, 32)  # expert parallel 4, ran on trn2
    assert K.sbuf_bytes(128, HP, 2048, E) > K.SBUF_BUDGET
    assert not K.supported(
        1, HP, 2048, E
    )  # I = 2048 (4 * PSUM_F) exceeds SBUF: falls back


def test_kernel_rev_without_source(monkeypatch) -> None:
    assert K.kernel_rev() != 0
    monkeypatch.setitem(K.__dict__, "__file__", None)
    assert K.kernel_rev() == 0
    monkeypatch.setitem(K.__dict__, "__file__", "/nonexistent/moe_sel_decode.py")
    assert K.kernel_rev() == 0


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1" or K.nki is None,
    reason="needs NKI_SIMULATOR=1 and nki",
)
@pytest.mark.parametrize("T, pad", CASES)
def test_nki_simulate_error_ratio(T: int, pad: int) -> None:
    x, gu, dn, aff = _inputs(T, seed=300 + T + pad, pad_rows=pad)
    rank = torch.zeros((1, 1), dtype=torch.int32)
    s = K.n_slots(T, E, TOPK, 2)
    y = torch.as_tensor(
        K.nki.simulate(K.moe_sel_decode_kernel)(
            x, gu, dn, aff, rank, n_slots=s, rev=0, mutate=0
        )
    )
    assert y.dtype == torch.bfloat16 and y.shape == (T, HP)
    assert not torch.isnan(y).any()
    r = _ratio(y, x, gu, dn, aff)
    assert r <= 1.2, f"three-way R = {r:.3f} > 1.2"
    assert torch.count_nonzero(y[:, H:]) == 0
    if pad:
        assert torch.count_nonzero(y[T - pad :]) == 0
    # Difference to emulate(): one bf16 step of the element, plus 4 bf16 steps of the output RMS for near-zero
    # outputs where the fp32 sums cancel (measured: <= 1.8), and small against the output norm.
    em = K.emulate(x, gu, dn, aff, 0, TOPK).float()
    yf = y.float()
    d = (yf - em).abs()
    eps = torch.finfo(torch.bfloat16).eps
    step = eps * torch.maximum(yf.abs(), em.abs()) + 4 * eps * em.pow(2).mean().sqrt()
    assert (d <= step).all(), (
        f"max |sim - emulate| / bound = {(d / step).max().item():.2f} > 1"
    )
    rel = (d.norm() / em.norm()).item()
    assert rel <= 1e-3, f"||sim - emulate|| / ||emulate|| = {rel:.2e} > 1e-3"
