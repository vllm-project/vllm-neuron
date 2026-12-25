# SPDX-License-Identifier: Apache-2.0
"""CPU checks of ple_device (no device): the table size per rank from the two checkpoints' config.json (copies in
fixtures/), the placement for each switch value, and the TP 32 path. Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0."""

import ast
import dataclasses
import inspect
import logging
import os
import textwrap

import pytest
import torch

from qwen4_exp_neuron import model_bf16 as MB
from qwen4_exp_neuron import ple_device as PD
from qwen4_exp_neuron import ple_host
from qwen4_exp_neuron.config import Qwen4ExpConfig

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
GIB = 2**30


def _cfg(name):
    return Qwen4ExpConfig.from_configs(os.path.join(FIX, f"{name}.config.json"), None)


Q38, Q4 = "Qwen3.8-Flash-Next-FP8", "Qwen4-35B-A3B-FP8"
# bytes per rank of the FP8 checkpoints' tables (padded rows // tp x row width x 1 byte)
BYTES = {(Q38, 8): 6400030720, (Q38, 16): 3200015360, (Q38, 32): 1600007680,
         (Q4, 8): 2560057344, (Q4, 16): 1280028672, (Q4, 32): 640014336}


@pytest.fixture(scope="module")
def cfgs():
    return {n: _cfg(n) for n in (Q38, Q4)}


@pytest.mark.parametrize("name,tp", sorted(BYTES))
def test_bytes_per_rank(cfgs, name, tp):
    assert PD.table_bytes_per_rank(cfgs[name], tp) == BYTES[(name, tp)]


def test_sizes_in_gib(cfgs):
    assert round(PD.table_bytes_per_rank(cfgs[Q4], 8) / GIB, 2) == 2.38
    assert round(PD.table_bytes_per_rank(cfgs[Q38], 8) / GIB, 2) == 5.96
    assert PD.DEVICE_MAX_BYTES == int(2.5 * GIB)


def test_bf16_checkpoint_counts_two_bytes(cfgs):
    bf16 = dataclasses.replace(cfgs[Q4], fp8_block_size=None, torch_dtype=torch.bfloat16)
    assert PD.table_bytes_per_rank(bf16, 8) == 2 * BYTES[(Q4, 8)]
    assert PD.decide(bf16, 8)[0] == "host"  # 4.77 GiB per rank


@pytest.mark.parametrize("value", [None, "auto", "", " auto "])
@pytest.mark.parametrize("name,tp,want", [(Q4, 8, "device"), (Q4, 16, "device"), (Q38, 8, "host"),
                                          (Q38, 16, "host"), (Q4, 32, "device"), (Q38, 32, "device")])
def test_auto(cfgs, monkeypatch, value, name, tp, want):
    monkeypatch.setattr(PD, "VALUE", "auto")
    where, nbytes, m = PD.decide(cfgs[name], tp, value)
    assert (where, nbytes, m) == (want, BYTES[(name, tp)], "auto")


@pytest.mark.parametrize("name", [Q38, Q4])
def test_forced(cfgs, name):
    for tp in (8, 16):
        assert PD.decide(cfgs[name], tp, "1")[0] == "device"
        assert PD.decide(cfgs[name], tp, "0")[0] == "host"
    assert PD.decide(cfgs[name], 32, "0")[0] == "device"  # TP 32 is not affected


@pytest.mark.parametrize("bad", ["2", "yes", "on", "device", "host", "true", "-1"])
def test_bad_values_raise(cfgs, monkeypatch, bad):
    with pytest.raises(ValueError, match=PD.ENV):
        PD.mode(bad)
    with pytest.raises(ValueError, match=PD.ENV):
        PD.decide(cfgs[Q4], 8, bad)
    monkeypatch.setattr(PD, "VALUE", bad)
    with pytest.raises(ValueError, match=PD.ENV):
        PD.install()


def test_install(monkeypatch):
    for v, on in (("auto", True), ("1", True), ("0", False)):
        monkeypatch.setattr(PD, "VALUE", v)
        assert PD.install() is on


@pytest.mark.parametrize("name,value,want", [(Q4, "auto", "device"), (Q38, "auto", "host"), (Q38, "1", "device"),
                                             (Q4, "0", "host")])
def test_place_calls_host_enable_only_for_host(cfgs, monkeypatch, caplog, name, value, want):
    calls = []
    monkeypatch.setattr(ple_host, "enable", lambda model: calls.append(model))
    model = object()
    with caplog.at_level(logging.WARNING, logger=PD.__name__):
        assert PD.place(model, cfgs[name], 8, value) == want
    assert calls == ([model] if want == "host" else [])
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 1 and msgs[0].startswith(f"ple_device: PLE n-gram table on the {want}")
    assert f"{BYTES[(name, 8)] / GIB:.2f} GiB per rank at TP 8" in msgs[0]


def test_model_calls_place_below_tp32_only():
    """Qwen4ExpForCausalLM.__init__: ``ple_device.place`` under ``if tp < 32``, and no direct ple_host.enable."""
    src = textwrap.dedent(inspect.getsource(MB.Qwen4ExpForCausalLM.__init__))
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert not [c for c in calls if c.func.attr == "enable"]
    ifs = [n for n in ast.walk(tree) if isinstance(n, ast.If)
           and any(isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "place" for c in ast.walk(n))]
    assert len(ifs) == 1 and ast.unparse(ifs[0].test) == "tp < 32"
    place = [c for c in ast.walk(ifs[0]) if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "place"][0]
    assert ast.unparse(place) == "ple_device.place(self, config, tp)"
