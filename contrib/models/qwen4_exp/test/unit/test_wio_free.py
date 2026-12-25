# SPDX-License-Identifier: Apache-2.0
"""CPU checks of wio_free.free_originals (no device). Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0."""

import copy

import pytest
import torch
from torch import nn

from qwen4_exp_neuron import layers as L
from qwen4_exp_neuron import wio_free as WF


def _model():
    torch.manual_seed(0)
    m = nn.Module()
    m.a = L.wio_wrap(nn.Linear(256, 384, bias=False))
    m.b = L.wio_wrap(nn.Linear(384, 128, bias=False))
    m.gate = nn.Linear(128, 64, bias=False)
    L._wio_buffer(m.gate)
    m.plain = nn.Linear(128, 32, bias=False)  # no copy: must stay
    sd = {k: torch.randn_like(v).to(torch.bfloat16) for k, v in m.state_dict().items()}
    m = m.to(torch.bfloat16)
    m.load_state_dict(sd, strict=False, assign=True)
    return m


@pytest.fixture
def max_t(monkeypatch):
    monkeypatch.setattr(L, "_WEIGHTS_IN_OUT_MAX_T", 1 << 20)


def test_frees_copied_weights_only(max_t):
    ref = _model()
    m = copy.deepcopy(ref)
    n, nbytes = WF.free_originals(m)
    assert n == 3 and nbytes == sum(x.weight.nbytes for x in (ref.a, ref.b, ref.gate))
    assert all(x.weight.numel() == 0 for x in (m.a, m.b, m.gate))
    assert torch.equal(m.plain.weight, ref.plain.weight)
    assert torch.equal(m.gate._wio_t, ref.gate.weight.t())


@pytest.mark.parametrize("rows", [1, 8, 32, 1024])
def test_outputs_bit_equal(max_t, rows):
    ref = _model()
    m = copy.deepcopy(ref)
    WF.free_originals(m)
    x = torch.randn(rows, 256, dtype=torch.bfloat16)
    assert torch.equal(ref.b(ref.a(x)), m.b(m.a(x)))


def test_zero_rows_fail_loudly(max_t):
    m = _model()
    WF.free_originals(m)
    with pytest.raises(RuntimeError):
        m.a(torch.randn(0, 256, dtype=torch.bfloat16))


def test_tied_weight_raises(max_t):
    m = _model()
    m.c = L.wio_wrap(nn.Linear(256, 384, bias=False))
    m.c.weight = m.a.weight
    L._wio_fill(m.c)
    with pytest.raises(RuntimeError, match="tied"):
        WF.free_originals(m)


def test_needs_prefill_wio(monkeypatch):
    monkeypatch.setattr(L, "_WEIGHTS_IN_OUT_MAX_T", 32)
    with pytest.raises(RuntimeError, match="prefill_wio"):
        WF.free_originals(_model())
    assert WF.install() is False
