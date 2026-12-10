# SPDX-License-Identifier: Apache-2.0
"""Static DMA-descriptor guard of ``src/kernels/swa_decode.py`` (``dma_elem_plan`` / ``dma_descriptors_fit``).

neuronx-cc 2.29 rejects an indirect gather whose innermost element exceeds 64 KiB (NCC_IBVF083, "vector DGE elem_size
(innermost dim) exceeds the 64KB descriptor limit"); the NKI simulator does not model it. The stock nkilib 2.34 gemma4
``attention_tkg`` batches V block rows up to V_CAP = 128 rows, i.e. 128 KiB at head_dim 512, so the head_dim 512 path
uses the patched copy in ``src/kernels/nkilib_g4_d512``. The expected verdicts below were produced by compiling
``swa_decode_attention_kernel`` with neuronx-cc 2.29.16866.0 (trn2, no device), stock and patched.

Needs nki/nkilib and torch, not vLLM or the simulator: ``pytest --noconftest test/unit/test_dma_descriptor_guard.py``.
"""

import contextlib
import importlib
import importlib.util
import io
import os
import pathlib
import sys
import types

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("nki") is None
    or importlib.util.find_spec("nkilib") is None,
    reason="needs nki/nkilib",
)

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

_KDIR = pathlib.Path(__file__).resolve().parents[2] / "src" / "kernels"
Q, D, BLOCK = (
    8,
    512,
    64,
)  # one TP4 rank of the Gemma 4 global layers: 8 q heads, 1 KV head


def _mod():
    name = "_gemma4_kernels"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(_KDIR)]
        sys.modules[name] = pkg
    return importlib.import_module(f"{name}.swa_decode")


def _stock(ctx, B, lnc, shard="sprior"):
    m = _mod()
    with contextlib.redirect_stdout(io.StringIO()):
        return m._dma_elem_plan_impl(
            ctx // BLOCK,
            BLOCK,
            B,
            Q,
            1,
            lnc,
            "gemma4",
            "0",
            shard,
            D,
            2,
            stock_v_cap=True,
        )


# neuronx-cc 2.29 on the stock kernel (sprior): (ctx, B, lnc) -> compiles?
_STOCK_NCC = {
    (2048, 1, 2): True,
    (2048, 1, 1): True,
    (2048, 4, 2): True,
    (2048, 4, 1): True,
    (2048, 8, 2): True,
    (2048, 8, 1): False,
    (4096, 1, 2): True,
    (4096, 1, 1): True,
    (4096, 4, 2): True,
    (4096, 4, 1): False,
    (4096, 8, 2): False,
    (4096, 8, 1): False,
    (8192, 1, 2): True,
    (8192, 1, 1): True,
    (8192, 4, 2): False,
    (8192, 4, 1): False,
    (8192, 8, 2): False,
    (8192, 8, 1): False,
    (12288, 1, 2): True,
    (12288, 1, 1): True,
    (12288, 4, 2): False,
    (12288, 4, 1): False,
    (12288, 8, 2): False,
    (12288, 8, 1): False,
}


@pytest.mark.parametrize("key", sorted(_STOCK_NCC))
def test_guard_matches_compiler_on_stock_kernel(key):
    ctx, B, lnc = key
    assert _stock(ctx, B, lnc).fits == _STOCK_NCC[key]


def test_hardware_run_1_config_is_flagged_on_stock():
    """Task 036 hardware run 1: LNC2, sprior, bucket 8192, B 4 / 8 (V gather 4 folds-batches x 32 rows x 512 x 2 B)."""
    for B in (4, 8):
        p = _stock(8192, B, 2)
        assert p.resized_block_len == 32
        assert p.v_elem_bytes == 128 * 1024 and not p.fits


@pytest.mark.parametrize("shard", ["sprior", "batch"])
@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("B", [1, 4, 8, 16])
@pytest.mark.parametrize("ctx", [2048, 4096, 8192, 12288])
def test_patched_path_fits(ctx, B, lnc, shard):
    """Patched d512 path: every bucket x batch x LNC x shard stays <= 64 KiB (all 48 compiled with neuronx-cc 2.29)."""
    m = _mod()
    p = m.dma_elem_plan(ctx // BLOCK, BLOCK, B, Q, 1, lnc, "gemma4", "0", shard, D)
    assert p.fits, p
    assert m.dma_descriptors_fit(
        ctx // BLOCK, BLOCK, B, Q, 1, lnc, "gemma4", "0", shard, D
    )


@pytest.fixture
def stock_guard(monkeypatch):
    """Point the guard at the stock-kernel model (as if the unpatched kernel were bound)."""
    m = _mod()

    def plan(*a, elem_bytes=2):
        with contextlib.redirect_stdout(io.StringIO()):
            return m._dma_elem_plan_impl(*a, elem_bytes, stock_v_cap=True)

    monkeypatch.setattr(m, "dma_elem_plan", plan)
    m._dma_guard_logged.clear()
    yield m
    m._dma_guard_logged.clear()


def test_guard_refuses_and_logs(stock_guard, caplog):
    """The hardware-run-1 config is refused (logged once) against the stock kernel and accepted on the patched one."""
    m = stock_guard
    args = (8192 // BLOCK, BLOCK, 4, Q, 1, 2, "gemma4", "0", "sprior", D)
    with caplog.at_level("WARNING"):
        assert not m.dma_descriptors_fit(*args)
        assert not m.dma_descriptors_fit(*args)
    msgs = [
        r.getMessage() for r in caplog.records if "PyTorch fallback" in r.getMessage()
    ]
    assert len(msgs) == 1 and "V gather 131072 B" in msgs[0]
    assert _mod()._dma_elem_plan_impl(*args, 2).fits  # patched copy


def test_inputs_refuse_oversized_config(stock_guard):
    import torch

    m = stock_guard
    B, M = 4, 8192 // BLOCK
    q = torch.zeros(Q, B, D, dtype=torch.bfloat16)
    k = torch.zeros(1, B, D, dtype=torch.bfloat16)
    table = torch.zeros(B, M, dtype=torch.int32)
    dims = (B * M + 1, 1, BLOCK, D)
    with pytest.raises(ValueError, match="DGE element limit"):
        m.swa_decode_inputs(
            q,
            k,
            k,
            table,
            torch.zeros(B, dtype=torch.int64),
            None,
            None,
            dims,
            2,
            "gemma4",
            "0",
            "sprior",
        )
    assert not m.swa_decode_kernel_fits(
        Q, B, (B, M), dims, 2, kernel="gemma4", pkv="0", shard="sprior"
    )
    assert m.swa_decode_kernel_fits(
        Q, 1, (1, M), dims, 2, kernel="gemma4", pkv="0", shard="sprior"
    )


def test_d256_sliding_layers_unaffected():
    """The head_dim 256 sliding path (installed kernel, V_CAP unchanged) fits at its shapes."""
    m = _mod()
    for B in (1, 4, 8, 16, 32):
        for lnc in (1, 2):
            for kernel in ("gemma4", "vendored"):
                assert m.dma_elem_plan(
                    36, 32, B * 4, 2, 1, lnc, kernel, "auto", "batch", 256
                ).fits
