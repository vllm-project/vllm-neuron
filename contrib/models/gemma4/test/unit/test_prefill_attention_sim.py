# SPDX-License-Identifier: Apache-2.0
"""Prefill attention through nkilib ``attention_cte`` at head_dim 256 / 512 (``src/kernels/prefill_attention.py``), on
the NKI CPU simulator, against the model's own PyTorch prefill math.

Run with ``NKI_SIMULATOR=1`` (skipped otherwise): ``NKI_SIMULATOR=1 pytest --noconftest
test/unit/test_prefill_attention_sim.py``.

Shapes are one TP=4 rank of Gemma 4 31B: sliding layers 8 query heads / 4 KV heads, head_dim 256, window 1024, block
32; global layers 8 / 1, head_dim 512, block 64. Checked:

- single-shot chunks (no prior) against ``torch_ops.prefill_attention_torch`` (dense mask, fp32);
- later chunks of a segmented prefill: the prior is gathered from a paged cache the way the model does
  (``prior_block_ids``: sliding layers the trailing ``ceil(window / block) + 1`` blocks, global layers the whole
  table), against attention over the full concatenated sequence. Every cache slot at or after the prior length and
  every unallocated block is poisoned, so reading past ``prior_used_len`` would show;
- the trailing-window gather gives the same result as the whole-table gather (shift-invariant mask);
- negative controls: no window on a sliding layer, a prior length off by one block, must not match;
- the per-rank TP=4 shapes of the other checkpoints (E2B / E4B window 512 and 2 query heads, Gemma 3 1B one query head,
  4B / 12B, 27B head_dim 128), single-shot and segmented, with the Gemma 3 softmax scale (and a scale-1.0 negative control).

Simulator result only; hardware validation is still required.
"""

import importlib
import importlib.util
import os
import pathlib
import sys
import types

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1"
    or importlib.util.find_spec("nki") is None
    or importlib.util.find_spec("nkilib") is None,
    reason="needs NKI_SIMULATOR=1 and nki/nkilib",
)

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

_SRC = pathlib.Path(__file__).resolve().parents[2] / "src"


def _mods():
    """Import kernels/prefill_attention.py and torch_ops.py without the gemma4_neuron package (needs vLLM)."""
    name = "_gemma4_src_prefill"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(_SRC)]
        sys.modules[name] = pkg
        kp = types.ModuleType(f"{name}.kernels")
        kp.__path__ = [str(_SRC / "kernels")]
        sys.modules[f"{name}.kernels"] = kp
    return (
        importlib.import_module(f"{name}.kernels.prefill_attention"),
        importlib.import_module(f"{name}.torch_ops"),
    )


def _np(t):
    import ml_dtypes
    import torch

    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    if t.dtype == torch.int32:
        return t.contiguous().numpy()
    return t.contiguous().numpy()


def _torch(a):
    import ml_dtypes
    import torch

    a = np.asarray(a)
    if a.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16)
    return torch.from_numpy(a.copy())


class _Sim:
    def __init__(self, lnc):
        self.lnc = lnc
        self.calls = 0

    def __call__(self, **kw):
        import nki

        m, _ = _mods()
        self.calls += 1
        args = {k: (_np(v) if hasattr(v, "numpy") else v) for k, v in kw.items()}
        # The kernel the model calls for this layer (model.py: prefill_kernel_for): the vendored sliding-window copy on
        # sliding layers by default, the installed kernel otherwise.
        kernel = m.prefill_kernel_for(kw.get("sliding_window"))
        return _torch(nki.simulate(kernel)[self.lnc](**args))


def _rms(x):
    return x * (x.float().pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()


GEOM = {
    "swa": dict(nh=8, nkv=4, d=256, window=1024, block=32),
    "global": dict(nh=8, nkv=1, d=512, window=None, block=64),
}


def _qkv(g, nh, nkv, d, T):
    import torch

    q = _rms(torch.randn(nh, T, d, generator=g)).bfloat16()
    k = _rms(torch.randn(nkv, T, d, generator=g)).bfloat16()
    v = _rms(torch.randn(nkv, T, d, generator=g)).bfloat16()
    return q, k, v


def _full_ref(q, k, v, groups, window, offset):
    """Attention of queries at absolute positions offset..offset+T over keys 0..offset+T (fp32, dense mask)."""
    import torch

    nh, T, d = q.shape
    kk = k.float().repeat_interleave(groups, 0)
    vv = v.float().repeat_interleave(groups, 0)
    s = q.float() @ kk.transpose(1, 2)
    qp = torch.arange(T)[:, None] + offset
    kp = torch.arange(k.shape[1])[None]
    ok = kp <= qp
    if window:
        ok &= (qp - kp) < window
    s = s.masked_fill(~ok, float("-inf"))
    return s.softmax(-1) @ vv


def _check(got, ref, tol=6e-2):
    got, ref = got.float(), ref.float()
    assert got.shape == ref.shape
    assert not torch_isnan(got)
    err = (got - ref).abs().max().item()
    assert err < tol, f"max|err|={err:.3e}"
    return err


def torch_isnan(t):
    return bool(t.isnan().any())


@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("geom", list(GEOM))
@pytest.mark.parametrize("T", [256, 640, 2048])
def test_single_shot_matches_torch_prefill(geom, T, lnc):
    import torch

    m, ops = _mods()
    G = GEOM[geom]
    if lnc == 1 and T > 640:
        pytest.skip("LNC1 covered at small T")
    q, k, v = _qkv(torch.Generator().manual_seed(T), G["nh"], G["nkv"], G["d"], T)
    sim = _Sim(lnc)
    got = m.prefill_attention(sim, q, k, v, 1.0, G["window"])
    ref = ops.prefill_attention_torch(
        q, k, v, G["nh"] // G["nkv"], 1.0, G["window"], torch.bfloat16
    )
    _check(got, ref)
    assert sim.calls == 1
    if (
        geom == "swa" and T > 1024
    ):  # negative control: dropping the window must change the answer
        ref_nw = ops.prefill_attention_torch(q, k, v, 2, 1.0, None, torch.bfloat16)
        assert (got.float() - ref_nw.float()).abs().max().item() > 0.1


def _paged_case(G, cached, T, table_blocks, seed):
    """A request with `cached` tokens already in a paged cache (permuted blocks), and a new chunk of T tokens.

    Returns q, k, v of the chunk, the cache planes [2, n_blocks, nkv, block, d], the block row, and the full K/V.
    The chunk's own K/V is written into the cache too (as the model writes before attending); every slot at or after
    `cached` that is not the chunk, every unallocated block and the null block hold poison.
    """
    import torch

    g = torch.Generator().manual_seed(seed)
    nh, nkv, d, bs = G["nh"], G["nkv"], G["d"], G["block"]
    total = cached + T
    used_blocks = -(-total // bs)
    assert used_blocks <= table_blocks
    n_blocks = 1 + used_blocks + 3
    perm = (torch.randperm(used_blocks, generator=g) + 1).to(torch.int32)
    row = torch.full((table_blocks,), -1, dtype=torch.int32)
    row[:used_blocks] = perm
    kf = _rms(torch.randn(nkv, total, d, generator=g)).bfloat16()
    vf = _rms(torch.randn(nkv, total, d, generator=g)).bfloat16()
    q = _rms(torch.randn(nh, T, d, generator=g)).bfloat16()
    planes = torch.full((2, n_blocks, nkv, bs, d), 40.0).bfloat16()
    planes[1] = -40.0
    for t in range(total):
        b = int(row[t // bs])
        planes[0, b, :, t % bs] = kf[:, t]
        planes[1, b, :, t % bs] = vf[:, t]
    return q, kf[:, cached:], vf[:, cached:], planes, row, kf, vf


def _gather_prior(m, planes, row, cached, bs, window):
    import torch

    ids, used = m.prior_block_ids(
        row, torch.tensor([[cached]], dtype=torch.int32), bs, window
    )
    nkv, d = planes.shape[2], planes.shape[4]
    kp = planes[0][ids].permute(1, 0, 2, 3).reshape(nkv, -1, d)
    vp = planes[1][ids].permute(1, 0, 2, 3).reshape(nkv, -1, d)
    return kp, vp, used, ids


# (geometry, cached tokens, chunk T, table blocks). Sliding: inside the first window, just past it, deep (only the
# trailing window is read), table full. Global: short and long priors (flash sections over 2048-key d512 sections).
_SEG = [
    ("swa", 512, 512, 64),
    ("swa", 1024, 512, 96),
    ("swa", 4096, 512, 160),
    ("swa", 2048, 2048, 128),
    ("swa", 6144, 1024, 224),
    ("global", 512, 512, 32),
    ("global", 2048, 512, 64),
    ("global", 4096, 2048, 96),
    ("global", 8192, 512, 136),
]


@pytest.mark.parametrize("geom,cached,T,table", _SEG)
def test_segmented_chunk_matches_full_attention(geom, cached, T, table):
    m, _ = _mods()
    G = GEOM[geom]
    q, k, v, planes, row, kf, vf = _paged_case(G, cached, T, table, seed=cached + T)
    kp, vp, used, ids = _gather_prior(m, planes, row, cached, G["block"], G["window"])
    if G["window"] is not None:
        assert ids.shape[0] == m.trailing_window_blocks(G["window"], G["block"], table)
    sim = _Sim(2)
    got = m.prefill_attention(sim, q, k, v, 1.0, G["window"], kp, vp, used)
    ref = _full_ref(q, kf, vf, G["nh"] // G["nkv"], G["window"], cached)
    _check(got, ref)
    # Negative control: a prior length one block short must not match.
    bad = m.prefill_attention(sim, q, k, v, 1.0, G["window"], kp, vp, used - G["block"])
    assert (bad.float() - ref.float()).abs().max().item() > 0.05
    if G["window"] is not None and cached > G["window"]:
        # Whole-table gather (window off in the gather, on in the kernel) gives the same answer.
        kp2, vp2, used2, _ = _gather_prior(m, planes, row, cached, G["block"], None)
        full = m.prefill_attention(sim, q, k, v, 1.0, G["window"], kp2, vp2, used2)
        _check(got, full, tol=2e-2)
        # And no window in the kernel at all is wrong.
        nowin = m.prefill_attention(sim, q, k, v, 1.0, None, kp2, vp2, used2)
        assert (nowin.float() - ref.float()).abs().max().item() > 0.05


def test_trailing_window_block_count():
    m, _ = _mods()
    assert m.trailing_window_blocks(1024, 32, 1000) == 33
    assert m.trailing_window_blocks(1024, 64, 1000) == 17
    assert m.trailing_window_blocks(512, 32, 1000) == 17
    assert m.trailing_window_blocks(1024, 32, 20) == 20


def test_prior_block_ids_window_start():
    import torch

    m, _ = _mods()
    row = torch.arange(100, 300, dtype=torch.int32)
    # The window of the chunk's first query (position 4096) starts at token 3073, in block 96.
    ids, used = m.prior_block_ids(row, torch.tensor([[4096]]), 32, 1024)
    assert ids.tolist() == list(range(100 + 96, 100 + 96 + 33))
    assert used.tolist() == [4096 - 96 * 32]
    ids, used = m.prior_block_ids(row, torch.tensor([[512]]), 32, 1024)
    assert ids.tolist()[:16] == list(range(100, 116)) and used.tolist() == [512]
    ids, used = m.prior_block_ids(row, torch.tensor([[512]]), 32, None)
    assert ids.shape[0] == 200 and used.tolist() == [512]


def test_prior_block_ids_reads_only_live_blocks():
    """No gathered block may be the null block (0), an unallocated column (-1) or a sliding block the scheduler freed.

    The null block takes the decode padding writes of other requests, and a freed block can already belong to another
    request. Both are masked by prior_used_len, but on trn2 (26B-A4B, a 3,545-token prompt prefilled as 2048 + 1497)
    reading them changed the greedy token when other requests were decoding at the same time.
    """
    import torch

    m, _ = _mods()
    bs, window, cached = 32, 1024, 2048
    row = torch.full((512,), -1, dtype=torch.int32)
    row[: 2048 // bs + 47] = torch.arange(7, 7 + 2048 // bs + 47, dtype=torch.int32)
    # vLLM frees sliding blocks wholly before the window of the next token and puts the null block in their place.
    freed = (cached - window + 1) // bs
    row_swa = row.clone()
    row_swa[:freed] = 0
    ids, used = m.prior_block_ids(row_swa, torch.tensor([[cached]]), bs, window)
    assert (ids > 0).all(), ids
    assert int(ids[0]) == int(row[freed])  # first gathered block is the first live one
    assert ids.shape[0] == m.trailing_window_blocks(window, bs, 512)
    assert int(used) == cached - freed * bs and int(used) >= window - 1
    ids, used = m.prior_block_ids(row, torch.tensor([[cached]]), bs, None)
    assert (ids > 0).all() and ids.shape[0] == 512 and int(used) == cached
    assert ids[: cached // bs].tolist() == row[: cached // bs].tolist()


def test_prior_block_ids_of_a_row_without_blocks():
    """Model Runner V2 warms up a segmented prefill with a row of -1 columns: every gathered id must be in range."""
    import torch

    m, _ = _mods()
    row = torch.full((96,), -1, dtype=torch.int32)
    for window in (None, 1024):
        ids, used = m.prior_block_ids(
            row, torch.tensor([[0]], dtype=torch.int32), 32, window
        )
        assert int(ids.min()) >= 0
        assert int(used) == 0


def test_kernel_support_rule():
    import torch

    m, _ = _mods()
    assert m.prefill_kernel_supported(256, 8, 4, torch.bfloat16)
    assert m.prefill_kernel_supported(512, 8, 1, None)
    assert m.prefill_kernel_supported(128, 8, 4, None)  # Gemma 3 27B
    assert not m.prefill_kernel_supported(
        64, 4, 2, None
    )  # tiny CPU test geometries stay on PyTorch
    assert not m.prefill_kernel_supported(640, 8, 1, None)
    assert not m.prefill_kernel_supported(256, 8, 4, torch.float8_e4m3fn)


# Per-rank TP=4 geometries of the other checkpoints (block 32 unless noted): Gemma 4 E2B / E4B (2 query heads, 1 KV
# head after replication, window 512, d256 sliding + d512 global), Gemma 3 1B (1 query head, window 512, scale 1/16),
# 4B (2 / 1), 12B (4 / 2), 27B (head_dim 128, 8 / 4, scale 168 ** -0.5).
OTHER = {
    "e_swa": dict(nh=2, nkv=1, d=256, window=512, block=32, scale=1.0),
    "e_global": dict(nh=2, nkv=1, d=512, window=None, block=32, scale=1.0),
    "g3_1b_swa": dict(nh=1, nkv=1, d=256, window=512, block=32, scale=256**-0.5),
    "g3_4b_global": dict(nh=2, nkv=1, d=256, window=None, block=32, scale=256**-0.5),
    "g3_12b_swa": dict(nh=4, nkv=2, d=256, window=1024, block=32, scale=256**-0.5),
    "g3_27b_swa": dict(nh=8, nkv=4, d=128, window=1024, block=32, scale=168**-0.5),
    "g3_27b_global": dict(nh=8, nkv=4, d=128, window=None, block=32, scale=168**-0.5),
}


def _scaled_rms(g, shape, d):
    import torch

    # Gemma 3 has no QK-norm-to-unit-RMS + scale 1.0; give Q/K a spread that makes the softmax scale matter.
    return (_rms(torch.randn(*shape, generator=g)) * 2.0).bfloat16()


@pytest.mark.parametrize("geom", list(OTHER))
@pytest.mark.parametrize("T", [640, 2048])
def test_other_models_single_shot(geom, T):
    import torch

    m, ops = _mods()
    G = OTHER[geom]
    g = torch.Generator().manual_seed(T + G["d"] + G["nh"])
    q = _scaled_rms(g, (G["nh"], T, G["d"]), G["d"])
    k = _scaled_rms(g, (G["nkv"], T, G["d"]), G["d"])
    v = _rms(torch.randn(G["nkv"], T, G["d"], generator=g)).bfloat16()
    assert m.prefill_kernel_supported(G["d"], G["nh"], G["nkv"], None)
    sim = _Sim(2)
    got = m.prefill_attention(sim, q, k, v, G["scale"], G["window"])
    ref = ops.prefill_attention_torch(
        q, k, v, G["nh"] // G["nkv"], G["scale"], G["window"], torch.bfloat16
    )
    _check(got, ref)
    if G["scale"] != 1.0:  # negative control: the softmax scale must matter
        bad = ops.prefill_attention_torch(
            q, k, v, G["nh"] // G["nkv"], 1.0, G["window"], torch.bfloat16
        )
        assert (got.float() - bad.float()).abs().max().item() > 0.05
    if G["window"] is not None and T > G["window"]:
        nowin = ops.prefill_attention_torch(
            q, k, v, G["nh"] // G["nkv"], G["scale"], None, torch.bfloat16
        )
        assert (got.float() - nowin.float()).abs().max().item() > 0.05


_SEG_OTHER = [
    ("e_swa", 512, 512, 64),
    ("e_swa", 3072, 512, 128),
    # Window 512, chunk >= 1024 (Task 078: the vendored copy lost Q groups 4..7 of such chunks before the fix).
    ("e_swa", 2048, 2048, 160),
    ("e_swa", 6144, 1024, 256),
    ("g3_1b_swa", 2048, 2048, 160),
    ("e_global", 2048, 512, 96),
    ("g3_1b_swa", 1536, 512, 96),
    ("g3_4b_global", 2048, 512, 96),
    ("g3_12b_swa", 4096, 512, 160),
    ("g3_27b_swa", 2048, 512, 96),
    ("g3_27b_global", 2048, 512, 96),
]


@pytest.mark.parametrize("geom,cached,T,table", _SEG_OTHER)
def test_other_models_segmented(geom, cached, T, table):
    """Later chunk with the paged prior (trailing window on sliding layers), Gemma 3 scale folded into Q."""
    m, _ = _mods()
    G = OTHER[geom]
    q, k, v, planes, row, kf, vf = _paged_case(
        G, cached, T, table, seed=cached + T + G["nh"]
    )
    q = (q.float() * 2.0).bfloat16()
    kp, vp, used, ids = _gather_prior(m, planes, row, cached, G["block"], G["window"])
    if G["window"] is not None:
        assert ids.shape[0] == m.trailing_window_blocks(G["window"], G["block"], table)
    sim = _Sim(2)
    got = m.prefill_attention(sim, q, k, v, G["scale"], G["window"], kp, vp, used)
    qs = (q * G["scale"]) if G["scale"] != 1.0 else q
    ref = _full_ref(qs, kf, vf, G["nh"] // G["nkv"], G["window"], cached)
    _check(got, ref)
    bad = m.prefill_attention(
        sim, q, k, v, G["scale"], G["window"], kp, vp, used - G["block"]
    )
    assert (bad.float() - ref.float()).abs().max().item() > 0.05


# ---------------------------------------------------------------------------------------------------------------
# Packed prefill: several whole prompts in one step, per-token segment bounds (the kernel's sequence packing)
# ---------------------------------------------------------------------------------------------------------------


def _segment_bounds(lens, total):
    """Per-token [start, end) of its prompt; the tail after sum(lens) is padding, its own segment."""
    import torch

    sizes = list(lens) + ([total - sum(lens)] if total > sum(lens) else [])
    lo, hi, s = [], [], 0
    for n in sizes:
        lo += [s] * n
        hi += [s + n] * n
        s += n
    return torch.tensor(lo, dtype=torch.int32), torch.tensor(hi, dtype=torch.int32)


# (geometry, prompt lengths, bucket). Sliding: prompts shorter and longer than the window 1024, so the window and the
# bounds both cut. Global: d512.
_PACKED = [
    ("swa", [300, 77, 600], 1024),
    ("swa", [1500, 400], 2048),
    ("global", [500, 700, 100], 2048),
]


@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("geom,lens,T", _PACKED)
def test_packed_prompts_match_each_prompt_alone(geom, lens, T, lnc):
    """Each packed prompt's rows equal that prompt's own single-shot attention; padding rows are finite.

    Negative control: without the bounds a later prompt attends the earlier ones and moves off.
    """
    import torch

    m, ops = _mods()
    G = GEOM[geom]
    if lnc == 1 and T > 1024:
        pytest.skip("LNC1 covered at the small bucket")
    q, k, v = _qkv(
        torch.Generator().manual_seed(T + len(lens)), G["nh"], G["nkv"], G["d"], T
    )
    lo, hi = _segment_bounds(lens, T)
    sim = _Sim(lnc)
    got = m.prefill_attention(
        sim, q, k, v, 1.0, G["window"], bound_min=lo, bound_max=hi
    )
    assert sim.calls == 1
    assert not torch_isnan(got)
    groups = G["nh"] // G["nkv"]
    s = 0
    for n in lens:
        ref = ops.prefill_attention_torch(
            q[:, s : s + n],
            k[:, s : s + n],
            v[:, s : s + n],
            groups,
            1.0,
            G["window"],
            torch.bfloat16,
        )
        _check(got[:, s : s + n], ref)
        s += n
    # The model's torch fallback with the same bounds gives the same rows.
    ref_all = ops.prefill_attention_torch(
        q, k, v, groups, 1.0, G["window"], torch.bfloat16, bound_min=lo, bound_max=hi
    )
    _check(got[:, : sum(lens)], ref_all[:, : sum(lens)])
    unbounded = m.prefill_attention(sim, q, k, v, 1.0, G["window"])
    tail = slice(lens[0], lens[0] + lens[1])
    assert (unbounded[:, tail].float() - got[:, tail].float()).abs().max().item() > 0.05


def test_packed_bounds_refuse_a_prior():
    import torch

    m, _ = _mods()
    q = torch.zeros(2, 4, 128, dtype=torch.bfloat16)
    k = v = torch.zeros(1, 4, 128, dtype=torch.bfloat16)
    lo, hi = _segment_bounds([4], 4)
    with pytest.raises(ValueError, match="prior"):
        m.prefill_attention(
            lambda **kw: None,
            q,
            k,
            v,
            1.0,
            None,
            k,
            v,
            torch.ones(1, dtype=torch.int32),
            bound_min=lo,
            bound_max=hi,
        )
