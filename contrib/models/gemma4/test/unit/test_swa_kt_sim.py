# SPDX-License-Identifier: Apache-2.0
"""DMA-transpose K load of the sliding-window decode kernel (``GEMMA4_SWA_KT``, ``src/kernels/nkilib_g4_kt``) on the
NKI CPU simulator.

Run with ``NKI_SIMULATOR=1`` (skipped otherwise); needs nki 0.8.0 / nkilib 2.34 and torch, not vLLM:
``NKI_SIMULATOR=1 pytest --noconftest test/unit/test_swa_kt_sim.py``.

The patched kernel changes only how K reaches SBUF; the cache layout is unchanged, so the KV write and the prefill
prior gather are the ones ``test_kv_write_kernel.py`` / ``test_kv_kernels_lnc2_sim.py`` / ``test_prefill_attention_sim.py``
cover. Every case compares the kernel against the model's torch decode path (``grouped_decode_attention_torch`` over
the gathered blocks), with every slot the step must not see poisoned, at one rank of the Gemma 4 sliding layers:

- TP8: 4 query heads, 2 KV heads per rank; TP4: 8 query heads, 4 KV heads; head_dim 256, block 32, window 1024;
- the runner's trimmed frame (36 blocks = 1152 tokens) at about 1k and 4k context (``swa_kv_pos_offset`` 0 and > 0);
- batch 1, 13 (odd), 32 and decode-bucket padding rows (all-null table, position 0), LNC 1 and 2.

The patched path is proven to run (``dma_transpose`` call count) and to be the one the result depends on (a layout
mutation must fail). Simulator result only; hardware validation is still required.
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
os.environ.setdefault("NKI_PRECISE_FP", "1")

_KDIR = pathlib.Path(__file__).resolve().parents[2] / "src" / "kernels"
D, BLOCK, WINDOW, FRAME_BLOCKS = 256, 32, 1024, 36
TP = {8: (4, 2), 4: (8, 4)}  # TP -> (query heads, KV heads) per rank


def _mod():
    name = "_gemma4_kernels"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(_KDIR)]
        sys.modules[name] = pkg
    return importlib.import_module(f"{name}.swa_decode")


def _kt_mod():
    _mod()
    return sys.modules["_gemma4_kernels.nkilib_g4_kt.attention_tkg"]


def _np(t):
    import ml_dtypes
    import torch

    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.contiguous().numpy()


def _torch(a):
    import ml_dtypes
    import torch

    a = np.asarray(a)
    if a.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16)
    return torch.from_numpy(a.copy())


def _rms(x):
    return x * (x.float().pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()


def _positions(B, ctx, n_pad, seed):
    """Absolute positions: real rows spread around ``ctx`` (some short), then ``n_pad`` padding rows."""
    rng = np.random.default_rng(seed)
    real = B - n_pad
    pos = [int(ctx - rng.integers(0, 200)) for _ in range(real)]
    if real > 2:
        pos[1] = int(
            rng.integers(5, 300)
        )  # a short request (offset 0, mostly unallocated frame)
    return pos + [-1] * n_pad


def _make_case(tp, abs_pos, seed, frame_blocks=FRAME_BLOCKS):
    """One decode step at one rank. ``abs_pos[b] == -1``: a decode-bucket padding row (no blocks, position 0)."""
    import torch

    qh, kvh = TP[tp]
    G = qh // kvh
    g = torch.Generator().manual_seed(seed)
    B = len(abs_pos)
    pad = torch.tensor([p < 0 for p in abs_pos])
    pos = torch.tensor([max(p, 0) for p in abs_pos], dtype=torch.int64)
    start_block = torch.clamp(pos // BLOCK - frame_blocks + 1, min=0)
    offset = (start_block * BLOCK).to(torch.int32)
    frame_pos = pos - offset

    n_blocks = 1 + B * frame_blocks + 2  # block 0 = the null block
    table = (
        (torch.randperm(B * frame_blocks, generator=g) + 1)
        .view(B, frame_blocks)
        .to(torch.int32)
    )
    for b in range(B):
        if pad[b]:
            table[b] = -1
            continue
        fp, st = int(frame_pos[b]), max(0, int(frame_pos[b]) - WINDOW + 1)
        for j in range(frame_blocks):
            if (j + 1) * BLOCK <= st or j * BLOCK > fp:
                table[b, j] = -1

    wq = 0.5 + torch.rand(D, generator=g)
    wk = 0.5 + torch.rand(D, generator=g)
    q = (_rms(torch.randn(qh, B, D, generator=g)) * wq).bfloat16()
    k = (_rms(torch.randn(kvh, B, D, generator=g)) * wk).bfloat16()
    v = _rms(torch.randn(kvh, B, D, generator=g)).bfloat16()
    planes = _rms(torch.randn(2, n_blocks, kvh, BLOCK, D, generator=g)).bfloat16()
    planes[0] = (planes[0].float() * wk).bfloat16()
    for b in range(B):
        if pad[b]:
            continue
        fp, st = int(frame_pos[b]), max(0, int(frame_pos[b]) - WINDOW + 1)
        for j in range(frame_blocks):
            blk = int(table[b, j])
            if blk < 0:
                continue
            for s in range(BLOCK):
                f = j * BLOCK + s
                if f < st or f >= fp:
                    for h in range(kvh):
                        qd = q[h * G : (h + 1) * G, b].float().mean(0)
                        planes[0, blk, h, s] = (qd / qd.norm() * 20.0).bfloat16()
                        planes[1, blk, h, s] = 8.0
    planes[0, 0] = (
        30.0  # the null block (also where clamped inactive / padding gathers land)
    )
    planes[1, 0] = -8.0
    for b in range(B):
        if pad[b]:
            continue
        fp = int(frame_pos[b])
        blk = int(table[b, fp // BLOCK])
        planes[0, blk, :, fp % BLOCK] = k[:, b]
        planes[1, blk, :, fp % BLOCK] = v[:, b]
    return dict(
        tp=tp,
        B=B,
        pad=pad,
        q=q,
        k=k,
        v=v,
        planes=planes,
        flat=planes.reshape(-1).clone(),
        dims=(n_blocks, kvh, BLOCK, D),
        table=table,
        positions=pos,
        offset=offset,
    )


def _reference(c, window=WINDOW):
    import torch

    m = _mod()
    qh, kvh = TP[c["tp"]]
    B, M = c["table"].shape
    ids = torch.clamp(c["table"].reshape(-1), min=0).long()

    def gather(plane):
        return (
            plane[ids]
            .view(B, M, kvh, BLOCK, D)
            .permute(0, 2, 1, 3, 4)
            .reshape(B, kvh, M * BLOCK, D)
        )

    return m.grouped_decode_attention_torch(
        c["q"],
        gather(c["planes"][0]),
        gather(c["planes"][1]),
        c["positions"],
        c["offset"],
        B,
        1,
        M * BLOCK,
        kvh,
        qh // kvh,
        1.0,
        window,
    )


def _launcher(lnc):
    import nki

    m = _mod()

    def launch(**kw):
        args = {
            k: (_np(v) if hasattr(v, "dtype") and hasattr(v, "numpy") else v)
            for k, v in kw.items()
        }
        return _torch(nki.simulate(m.swa_decode_attention_kernel)[lnc](**args))

    return launch


def _run(c, lnc, kt, pkv=None):
    import torch

    m = _mod()
    if pkv is not None:
        os.environ["GEMMA4_D256_PKV"] = pkv
    try:
        return m.swa_decode_attention(
            _launcher(lnc),
            c["q"],
            c["k"],
            c["v"],
            c["flat"],
            c["dims"],
            c["table"],
            c["positions"],
            c["offset"],
            WINDOW,
            torch.zeros(128, 1, dtype=torch.int32),
            lnc,
            kernel="gemma4",
            kt=kt,
        )
    finally:
        os.environ.pop("GEMMA4_D256_PKV", None)


def _check(got, ref, real=None, tol=1e-1):
    got, ref = got.float().numpy(), ref.float().numpy()
    if real is not None:  # padding rows: any finite output is fine (vLLM drops them)
        assert np.isfinite(got).all()
        got, ref = got[real], ref[real]
    assert got.shape == ref.shape
    assert not np.isnan(got).any()
    err = np.abs(got - ref).max()
    cos = float((got * ref).sum() / (np.linalg.norm(got) * np.linalg.norm(ref)))
    assert err < tol and cos > 0.9995, f"max|err|={err:.3e} cos={cos:.6f}"
    return err, cos


class _Count:
    """Counts ``nisa.dma_transpose`` calls in the patched module (proof that the patched branch ran)."""

    def __init__(self):
        self.mod = _kt_mod()
        self.n = 0

    def __enter__(self):
        self.orig = self.mod.nisa.dma_transpose

        def spy(*a, **k):
            self.n += 1
            return self.orig(*a, **k)

        self.mod.nisa.dma_transpose = spy
        return self

    def __exit__(self, *exc):
        self.mod.nisa.dma_transpose = self.orig


# (tp, B, ctx, padding rows)
_GRID = [
    (8, 1, 1000, 0),
    (8, 13, 1000, 0),
    (8, 13, 4000, 0),
    (8, 32, 4000, 0),
    (8, 13, 4000, 3),
    (4, 1, 4000, 0),
    (4, 13, 1000, 0),
    (4, 32, 4000, 2),
]


@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("tp,B,ctx,n_pad", _GRID)
def test_kt_matches_torch_decode(tp, B, ctx, n_pad, lnc):
    """``kt=all`` (partitioned DMA-transpose K load on every legal bucket) against the torch decode path."""
    c = _make_case(
        tp, _positions(B, ctx, n_pad, seed=B + ctx + lnc), seed=tp * 1000 + B + lnc
    )
    if ctx >= 4000:
        assert (c["offset"] > 0).any()
    ref = _reference(c)
    real = (~c["pad"]).numpy()
    with _Count() as n:
        got = _run(c, lnc, "all")
    folded = B * TP[tp][1]
    assert n.n >= folded // lnc, (
        n.n
    )  # one K transpose per folded batch on each core (+ the stock helpers)
    _check(got, ref, real=real)
    # Negative controls: a narrower window drops visible keys; no window reads the poisoned slots (when any row's
    # window is full). Neither may match.
    with pytest.raises(AssertionError):
        _check(got, _reference(c, window=WINDOW // 4), real=real)
    if bool(((c["positions"] - c["offset"]) >= WINDOW)[~c["pad"]].any()):
        with pytest.raises(AssertionError):
            _check(got, _reference(c, window=None), real=real)


@pytest.mark.parametrize("lnc", [1, 2])
def test_kt_equals_stock_partitioned(lnc):
    """Same inputs, partitioned load forced on: the DMA-transpose load gives the stock PE-transpose result bit for bit."""
    c = _make_case(8, _positions(13, 4000, 1, seed=5), seed=55)
    stock = _run(c, lnc, "0", pkv="1")
    kt = _run(c, lnc, "1", pkv="1")
    assert np.array_equal(_np(stock), _np(kt))


def test_kt_two_chunks_and_resize():
    """160-block frame: two K chunks (128 + 32 blocks) and a V-side resize factor of 4 instead of 32."""
    c = _make_case(8, _positions(4, 6000, 0, seed=9), seed=99, frame_blocks=160)
    with _Count() as n:
        got = _run(c, 1, "all")
    assert n.n >= 2 * 4 * 2  # 2 chunks x 8 folded batches (TP8: 2 KV heads)
    _check(got, _reference(c))


def test_kt_layout_mutation_fails(monkeypatch):
    """Mutation control: dropping half of the staging copies (stale k_sb columns) must break the result."""
    kt = _kt_mod()
    orig = kt.nisa.tensor_copy
    state = {"n": 0}

    def swap_tiles(*a, **k):
        # The strided staging copies of the patched load are the only 4-d tensor_copy sources.
        src = k.get("src")
        if src is not None and len(src.shape) == 4:
            state["n"] += 1
            if state["n"] % 2:
                return (
                    None  # drop every other staging copy: half of k_sb keeps stale data
                )
        return orig(*a, **k)

    monkeypatch.setattr(kt.nisa, "tensor_copy", swap_tiles)
    c = _make_case(8, _positions(13, 1000, 0, seed=3), seed=33)
    got = _run(c, 1, "all")
    assert state["n"] > 0
    with pytest.raises(AssertionError):
        _check(got, _reference(c))


def test_kt_env_and_routing():
    """``GEMMA4_SWA_KT`` parsing; the patched kernel is used only with the partitioned load, gemma4, d <= 256."""
    import torch

    m = _mod()
    os.environ["GEMMA4_SWA_KT"] = "bogus"
    try:
        with pytest.raises(ValueError):
            m.env_swa_kt()
    finally:
        os.environ.pop("GEMMA4_SWA_KT")
    assert m.env_swa_kt() == "0"
    c = _make_case(8, [1000], seed=1)
    args = (
        c["q"],
        c["k"],
        c["v"],
        c["table"],
        c["positions"],
        c["offset"],
        WINDOW,
        c["dims"],
        2,
    )
    # B=1 at LNC2: 1 folded batch per core, auto does not plan the partitioned load -> stock kernel even with kt=1.
    assert "k_dma_transpose" not in m.swa_decode_inputs(
        *args, "gemma4", "auto", "batch", "1"
    )
    assert m.swa_decode_inputs(*args, "gemma4", "auto", "batch", "all")[
        "k_dma_transpose"
    ]
    assert "k_dma_transpose" not in m.swa_decode_inputs(
        *args, "vendored", "auto", "batch", "all"
    )
    assert "k_dma_transpose" not in m.swa_decode_inputs(
        *args, "gemma4", "auto", "batch", "0"
    )
    assert m.swa_decode_kernel_fits(4, 1, (1, 36), c["dims"], 2, kt="all")
    assert torch.equal(
        m.swa_decode_inputs(*args, "gemma4", "auto", "batch", "0")["block_table"],
        m.swa_decode_inputs(*args, "gemma4", "auto", "batch", "all")["block_table"],
    )
