# SPDX-License-Identifier: Apache-2.0
"""KV-cache row write / block gather kernels on the NKI CPU simulator at LNC=1 and LNC=2 (numpy references).

With ``split`` at LNC=2 each core takes every other 128-row tile (every row moved exactly once); without it both cores
move every row (the TP < 16 default). Runs without vLLM: the
kernels are loaded from ``src/kv_write.py`` with the plugin imports stubbed. ``NKI_SIMULATOR=1`` required.
"""

import importlib.util
import os
import pathlib
import sys
import types

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1" or importlib.util.find_spec("nki") is None,
    reason="needs NKI_SIMULATOR=1 and nki",
)

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
_SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "kv_write.py"


def _mod():
    name = "_gemma4_kv_write_sim"
    if name in sys.modules:
        return sys.modules[name]
    stubs = {
        "libtorch_neuronx_lite": None,
        "libtorch_neuronx_lite.nki": None,
        "libtorch_neuronx_lite.nki.nki_hop": {"wrap_nki": lambda f: f},
        "vllm_neuron": {"envs": types.SimpleNamespace(VLLM_NEURON_CPU_MODE=True)},
        "vllm_neuron.utils": None,
        "vllm_neuron.utils.hardware_config": {"get_logical_nc_config": lambda: 1},
        "vllm_neuron.utils.neuron_utils": {"can_run_kernel": lambda t: False},
    }
    saved = {}
    for k, attrs in stubs.items():
        saved[k] = sys.modules.get(k)
        m = types.ModuleType(k)
        for a, v in (attrs or {}).items():
            setattr(m, a, v)
        sys.modules[k] = m
    try:
        spec = importlib.util.spec_from_file_location(name, _SRC)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    sys.modules[name] = mod
    return mod


def _bf16(a):
    import ml_dtypes

    return a.astype(ml_dtypes.bfloat16)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("bufs", [2, 4])
@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("tiles", [1, 3, 8])
def test_write_kernel_moves_every_row_once(lnc, tiles, bufs, split, monkeypatch):
    import nki

    m = _mod()
    monkeypatch.setattr(m, "_N_BUF", bufs)
    rng = np.random.default_rng(tiles)
    R, width = 4096, 256
    pool = _bf16(rng.standard_normal((R, width)))
    n = tiles * 128 - 5  # last tile has padding rows
    rows = _bf16(rng.standard_normal((tiles * 128, width)))
    dest = rng.permutation(R)[:n].astype(np.int32)
    index = np.full(tiles * 128, R, np.int32)  # out of range = skipped
    index[:n] = dest
    index2 = np.ascontiguousarray(index.reshape(tiles, 128).T)
    out_pool, done = nki.simulate(m._kv_rows_write_kernel)[lnc](
        pool=pool.copy(), rows=rows, row_index=index2, split=split
    )
    ref = pool.copy()
    ref[dest] = rows[:n]
    assert np.array_equal(np.asarray(out_pool).view(np.int16), ref.view(np.int16))
    assert not np.asarray(done).any()


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("bufs", [2, 4])
@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("tiles", [1, 2, 5])
def test_gather_kernel_reads_every_row(lnc, tiles, bufs, split, monkeypatch):
    import nki

    m = _mod()
    monkeypatch.setattr(m, "_N_BUF", bufs)
    rng = np.random.default_rng(10 + tiles)
    R, width = 2048, 512
    pool = _bf16(rng.standard_normal((R, width)))
    index = rng.integers(0, R, tiles * 128).astype(np.int32)
    index2 = np.ascontiguousarray(index.reshape(tiles, 128).T)
    after = np.zeros((128, 1), np.int32)
    out = nki.simulate(m._kv_rows_gather_kernel)[lnc](
        pool=pool, row_index=index2, after=after, width=width, split=split
    )
    assert np.array_equal(np.asarray(out).view(np.int16), pool[index].view(np.int16))
