# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the trace-time shape gates of the prefill levers (no device, no kernel run).

Each gate decides, from static shapes, whether a lever's kernel can take a call or the original path runs. Both sides
are checked at the shapes of TP 8 and TP 32 prefill chunks. Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0.
"""

import types

import pytest
import torch

from qwen4_exp_neuron import hc_feature_split as HF
from qwen4_exp_neuron import layers as L
from qwen4_exp_neuron import moe_prefill as MP
from qwen4_exp_neuron import qsa_select_width as QW
from qwen4_exp_neuron.kernels import hc_fused_sel


# ── hc_feature_split: the feature-split kernel takes at most 128 rows per rank ───────────────────────────────────
@pytest.mark.parametrize("m,lnc,ok", [(128, 2, True), (128, 1, True), (64, 1, True), (64, 2, False),
                                      (256, 2, False), (256, 1, False), (384, 2, False), (0, 2, False)])
def test_hc_fs_fits(m, lnc, ok):
    assert HF.fs_fits(m, lnc) is ok


@pytest.mark.parametrize("n,a,m,fs", [(1024, 8, 128, True), (2048, 8, 256, False), (4096, 8, 512, False),
                                      (1024, 16, 128, True), (2048, 16, 128, True), (512, 8, 128, True)])
def test_hc_rows_per_rank(n, a, m, fs):
    """Rows per rank of the token split (layers._hcs_rows) and the side of the gate they fall on at LNC 2."""
    assert L._hcs_rows(n, a) == m
    assert HF.fs_fits(m, 2) is fs


@pytest.mark.parametrize("m,want", [(128, "fs"), (256, "orig")])
def test_hc_split_local_dispatch(monkeypatch, m, want):
    """split_local_fs picks the kernel at trace time: hc_cte_sel_fs for m <= 128, the original method (the model's
    row-split hc_cte_sel) above."""
    import vllm_neuron.utils.hardware_config as HW

    assert HF.ENABLED and HF.install() is True
    seen = []

    def fake_nki(kernel):
        def run(**kw):
            seen.append((kernel, tuple(kw["gid"].shape)))
            k = kw["gid"].shape[1]
            return torch.zeros(k * 64, 8), torch.zeros(k * 64, 4)
        return run

    monkeypatch.setattr(L, "_kernels_available", lambda x: True)
    monkeypatch.setattr(L, "_nki", fake_nki)
    monkeypatch.setattr(L, "rank_tensor", lambda tp, dev: torch.tensor(0, dtype=torch.int32))
    monkeypatch.setattr(HW, "get_logical_nc_config", lambda: 2)
    n, d = 2048, 32
    mod = types.SimpleNamespace(_hcf_ready=True, _hcf_wd_t=None, _hcf_wup_t=None, _hcf_w1_cte=None,
                                _hcf_inj_cte=None, hc_norm=types.SimpleNamespace(eps=1e-6), hc=4,
                                block_inject_weight=None)
    x2 = torch.zeros(n, d, dtype=torch.bfloat16)
    mixed, w = HF.split_local_fs(mod, x2, n, m, tp=None)
    assert len(seen) == 1 and seen[0][1] == (1, m // 64)
    assert seen[0][0] is (HF.hc_cte_sel_fs if want == "fs" else hc_fused_sel.hc_cte_sel)
    assert tuple(mixed.shape) == (m, 8) and w is None


# ── moe_prefill: bit B only where the kernel supports it ───────────────────────────────────────────────────────
def _n_blocks(t, top_k, e_l, b=128):
    """Worst-case block count N of build_blockwise_mapping (kernels/moe_cte_dynamic.py docstring)."""
    return -(-(t * top_k - (e_l - 1)) // b) + e_l - 1


@pytest.mark.parametrize("t,e_l", [(1024, 32), (2048, 32), (128, 32), (1024, 8), (2048, 8)])
def test_moe_sched_bits_prefill_chunks(t, e_l):
    """TP 8 (32 local experts of 256) and TP 32 (8 local) prefill chunks: Z | B."""
    n = _n_blocks(t, 10, e_l)
    assert MP.sched_bits(e_l + 1, n, 2) == MP.SCHED_Z | MP.SCHED_B


@pytest.mark.parametrize("ns,n,shards", [(33, 33, 2), (33, 20, 2), (-1, 50, 2), (9, 50, 1), (1, 2, 2)])
def test_moe_sched_bits_fallback(ns, n, shards):
    """No dynamic region, fully static kernel, one shard, or no static block left: Z only."""
    assert MP.sched_bits(ns, n, shards) == MP.SCHED_Z


def test_moe_num_static_blocks():
    assert MP.num_static_blocks(-1, 40, 2) == 40
    assert MP.num_static_blocks(40, 40, 2) == 40
    assert MP.num_static_blocks(9, 40, 2) == 8  # (40 - 9) odd -> one fewer
    assert MP.num_static_blocks(9, 41, 2) == 9


# ── qsa_select_width: whole DMA chunks and the SBUF limit ───────────────────────────────────────────────────────
@pytest.mark.parametrize("nb,ok", [(2048, True), (5120, True), (12288, True), (17408, True), (17920, False),
                                   (1920, False), (128, False), (0, False)])
def test_qsa_width_fits(nb, ok):
    assert QW.width_fits(nb) is ok


# ── prefill_sp: the sequence-parallel precondition and its split-read kernel ─────────────────────────────────────
@pytest.mark.parametrize("n,a,m", [(1024, 8, 128), (2048, 8, 256), (8192, 8, 1024), (1536, 8, 0), (512, 8, 0),
                                   (2048, 16, 128), (1024, 16, 0), (1024, 1, 0), (256, 2, 0)])
def test_sp_rows(n, a, m):
    """n % (A * 128) == 0 and n >= layers._HCS_MIN_T; else 0 = the original layer forward and all-reduce."""
    from qwen4_exp_neuron import prefill_sp as SP

    assert SP.sp_rows(n, a) == m


@pytest.mark.parametrize("m,want", [(128, "fs"), (256, "orig"), (1024, "orig")])
def test_sp_hc_read_local_kernel(monkeypatch, m, want):
    """The local-row read picks the same kernel as split_local_fs: feature split for m <= 128, else hc_cte_sel."""
    import vllm_neuron.utils.hardware_config as HW

    from qwen4_exp_neuron import prefill_sp as SP

    assert HF.install() is True
    seen = []

    def fake_nki(kernel):
        def run(**kw):
            seen.append((kernel, tuple(kw["gid"].shape), tuple(kw["x"].shape)))
            k = kw["gid"].shape[1]
            return torch.zeros(k * 64, 8), torch.zeros(k * 64, 4)
        return run

    monkeypatch.setattr(L, "_kernels_available", lambda x: True)
    monkeypatch.setattr(L, "_nki", fake_nki)
    monkeypatch.setattr(HW, "get_logical_nc_config", lambda: 2)
    hc = types.SimpleNamespace(_hcf_ready=True, _hcf_wd_t=None, _hcf_wup_t=None, _hcf_w1_cte=None, _hcf_inj_cte=None,
                               hc_norm=types.SimpleNamespace(eps=1e-6), hc=4)
    mixed, w = SP.hc_read_local(hc, torch.zeros(m, 32, dtype=torch.bfloat16))
    assert len(seen) == 1 and seen[0][1] == (1, m // 64) and seen[0][2] == (m // 64, 64, 32)
    assert seen[0][0] is (HF.hc_cte_sel_fs if want == "fs" else hc_fused_sel.hc_cte_sel)
    assert tuple(mixed.shape) == (m, 8) and tuple(w.shape) == (m, 4)


def test_sp_sel_kernel_without_hc_lever(monkeypatch):
    """hc_feature_split not installed: the local-row read keeps the model's hc_cte_sel at every m."""
    monkeypatch.setattr(HF, "_ORIG", {})
    assert HF.sel_kernel(128, 2) is hc_fused_sel.hc_cte_sel
    assert HF.sel_kernel(256, 2) is hc_fused_sel.hc_cte_sel
