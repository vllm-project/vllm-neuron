# SPDX-License-Identifier: Apache-2.0
"""CPU checks of guard_filter (no device): a toy model with a graph break, compiled with the eager backend. Run with
TORCH_DEVICE_BACKEND_AUTOLOAD=0."""

import gc
import logging
import os
import weakref

import pytest
import torch
import torch._dynamo
from torch import nn

from qwen4_exp_neuron import guard_filter as G
from qwen4_exp_neuron import ple_device, ple_host
from qwen4_exp_neuron.config import Qwen4ExpConfig
from vllm_neuron import envs


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(16, 16) for _ in range(20))
        self.register_buffer("scale", torch.ones(16))

    def forward(self, x, md):
        x = x * md["a"]
        x = _brk(x)  # graph break: the rest runs in a resume frame
        for layer in self.layers:
            x = layer(x)
        return x * self.scale + (1 if md["flag"] else 0)


@torch._dynamo.disable
def _brk(x):
    return x + 1


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(G.VLLM_ENV, raising=False)
    torch._dynamo.reset()
    G._MODELS.clear()
    G._STATE["frames"] = 0
    yield
    G.uninstall()
    G._MODELS.clear()
    torch._dynamo.reset()


def _toy(monkeypatch, host=True):
    torch.manual_seed(0)
    m = Toy().eval()
    ref = weakref.ref(m)
    G._MODELS.append(ref)
    monkeypatch.setattr(ple_host, "is_host", lambda model: host and model is ref())
    return m


CASES = [((2, 16), True), ((4, 16), True), ((2, 16), False), ((4, 16), False)]


def _run(m, filter_fn):
    """Compile ``m`` with ``filter_fn`` and run 2 shapes x metadata flag. Returns (outputs equal, per-frame drops)."""
    drops = []

    def recording(entries):
        keep = filter_fn(entries)
        drops.append(len(keep) - sum(keep))
        return keep

    cm = torch.compile(m, backend="eager", options={"guard_filter_fn": recording})
    ok = []
    for shape, flag in CASES:
        x = torch.randn(*shape)
        md = {"a": torch.full((1,), 2.0), "flag": flag}
        with torch.no_grad():
            ok.append(torch.equal(cm(x, md), m(x, md)))
    return ok, drops


def test_outputs_equal_and_model_guards_dropped(monkeypatch):
    m = _toy(monkeypatch)
    ok, drops = _run(m, G.guard_filter)
    assert all(ok), ok
    assert len(drops) >= 4 and max(drops) > 0  # the resume frame drops its model-state guards
    assert G._STATE["frames"] == len(drops)


def test_model_dict_guards_dropped_inputs_kept(monkeypatch):
    m = _toy(monkeypatch)
    ids = G._model_ids([m])
    seen = []

    def recording(entries):
        keep = G.guard_filter(entries)
        seen.extend((g.name, g.has_value and id(g.value) in ids, k) for g, k in zip(entries, keep))
        return keep

    _run(m, recording)
    on_dicts = [(n, k) for n, v, k in seen if "._modules[" in n]
    assert on_dicts and not any(k for _, k in on_dicts)
    assert any(not v for n, v, _ in seen if "._modules[" in n)  # some are dropped by their source name only
    kept = [n for n, _, k in seen if k]
    assert any("['flag']" in n for n in kept) and any("['a']" in n for n in kept)
    assert not any(mk in n for n in kept for mk in G._MARKS)


def test_outputs_equal_without_filter(monkeypatch):
    m = _toy(monkeypatch)
    ok, drops = _run(m, lambda entries: [True] * len(entries))
    assert all(ok) and max(drops) == 0


def test_drop_all_filter_is_caught():
    """Fail direction: a filter that drops every guard reuses a stale entry for the flipped metadata flag."""
    m = Toy().eval()
    ok, _ = _run(m, lambda entries: [False] * len(entries))
    assert not all(ok)


def test_no_host_model_keeps_every_guard(monkeypatch):
    m = _toy(monkeypatch, host=False)
    ok, drops = _run(m, G.guard_filter)
    assert all(ok) and drops and max(drops) == 0 and G._STATE["frames"] == 0


def test_install_and_getter(monkeypatch):
    orig = envs.get_precompile_guard_filter_fn
    assert G.install("1") is True
    assert envs.get_precompile_guard_filter_fn is G.get_precompile_guard_filter_fn
    assert envs.get_precompile_guard_filter_fn() is orig()  # no model loaded: the original's result (None here)
    m = _toy(monkeypatch)
    assert envs.get_precompile_guard_filter_fn() is G.guard_filter
    del m
    gc.collect()
    assert envs.get_precompile_guard_filter_fn() is orig()  # the model is gone (weak reference)
    G.uninstall()
    assert envs.get_precompile_guard_filter_fn is orig


def test_load_weights_records_the_model():
    class M(nn.Module):
        def load_weights(self, path):
            return {path}

    G._record(M)
    G._record(M)  # idempotent
    assert M.load_weights._guard_filter and not getattr(M.load_weights.__wrapped__, "_guard_filter", False)
    a, b = M(), M()
    assert a.load_weights("p") == {"p"}
    a.load_weights("p")
    b.load_weights("q")
    assert G.loaded_models() == [a, b]


def test_switch_off_leaves_envs_untouched():
    orig = envs.get_precompile_guard_filter_fn
    assert G.install("0") is False
    assert envs.get_precompile_guard_filter_fn is orig


@pytest.mark.parametrize("theirs", ["portable", "skip_all", "PORTABLE "])
def test_explicit_vllm_filter_wins(monkeypatch, caplog, theirs):
    monkeypatch.setenv(G.VLLM_ENV, theirs)
    orig = envs.get_precompile_guard_filter_fn
    with caplog.at_level(logging.WARNING, logger=G.__name__):
        assert G.install("1") is False
    assert envs.get_precompile_guard_filter_fn is orig
    assert [r.getMessage() for r in caplog.records if "not installed" in r.getMessage()]


@pytest.mark.parametrize("theirs", ["", "off", "OFF"])
def test_vllm_filter_off_does_not_block(monkeypatch, theirs):
    monkeypatch.setenv(G.VLLM_ENV, theirs)
    assert G.install("1") is True


@pytest.mark.parametrize("bad", ["2", "model", "census", "on", "true"])
def test_bad_switch_raises(bad):
    orig = envs.get_precompile_guard_filter_fn
    with pytest.raises(ValueError, match=G.ENV):
        G.install(bad)
    assert envs.get_precompile_guard_filter_fn is orig


FIX = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.mark.parametrize("name,host", [("Qwen4-35B-A3B-FP8", False), ("Qwen3.8-Flash-Next-FP8", True)])
def test_ple_device_placement_decides(monkeypatch, name, host):
    """With ple_device (auto, TP 8) the filter is active only for the model whose table goes to the host: Qwen4 keeps
    the original getter's result and every guard; Qwen3.8 gets the filter."""
    cfg = Qwen4ExpConfig.from_configs(os.path.join(FIX, f"{name}.config.json"), None)
    enabled = []

    def fake_enable(model):  # the real enable needs the checkpoint; record the model as host-placed
        enabled.append(model)
        ple_host._STATE[model] = object()

    monkeypatch.setattr(ple_host, "enable", fake_enable)
    orig = envs.get_precompile_guard_filter_fn
    assert G.install("1") is True
    torch.manual_seed(0)
    m = Toy().eval()
    try:
        ple_device.place(m, cfg, 8, "auto")
        G._MODELS.append(weakref.ref(m))
        assert (enabled == [m]) is host and ple_host.is_host(m) is host and G.active() is host
        got = envs.get_precompile_guard_filter_fn()
        assert got is (G.guard_filter if host else orig())
        ok, drops = _run(m, G.guard_filter)
        assert all(ok) and drops and (max(drops) > 0) is host
    finally:
        ple_host._STATE.pop(m, None)
