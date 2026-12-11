# SPDX-License-Identifier: Apache-2.0
"""Sliding-window decode attention kernel (``src/kernels/swa_decode.py``) against the model's own PyTorch decode
attention math, on the NKI CPU simulator.

Run with ``NKI_SIMULATOR=1`` (skipped otherwise). Needs ``nki`` / ``nkilib`` (nki 0.8.0 / nkilib 2.34) and torch,
not vLLM: ``NKI_SIMULATOR=1 pytest --noconftest test/unit/test_swa_decode_sim.py``.

Shapes are one TP=4 rank of the Gemma 4 sliding-window layers: 8 query heads, 4 KV heads, head_dim 256, window
1024, block 32, and the runner's window-trimmed decode frame (36 blocks = 1152 tokens) with a nonzero
``swa_kv_pos_offset``. The cache is the flat shared buffer the model binds (K plane, then V plane); the new token's
K/V is written to it first, as ``write_kv`` does, then both paths read it:

- reference: ``grouped_decode_attention_torch`` (the function ``Gemma4Attention`` runs) over the blocks gathered
  with the trimmed table (-1 clamped to 0, as the model does);
- kernel: ``swa_decode_attention`` with ``nki.simulate`` as the launcher.

Every cache slot the step must not attend to (outside the window, after the active token, and the null block)
is poisoned so a mask error shows up as a large error, and a negative control checks that.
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
os.environ.setdefault("NKI_PRECISE_FP", "1")

_KDIR = pathlib.Path(__file__).resolve().parents[2] / "src" / "kernels"

Q_HEADS, KV_HEADS, D, BLOCK, WINDOW, FRAME_BLOCKS = 8, 4, 256, 32, 1024, 36
G = Q_HEADS // KV_HEADS


def _mod():
    """Import src/kernels/swa_decode.py without the gemma4_neuron package (its register() needs vLLM)."""
    name = "_gemma4_kernels"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(_KDIR)]
        sys.modules[name] = pkg
    return importlib.import_module(f"{name}.swa_decode")


def _np(t):
    """torch tensor -> numpy (bf16 via ml_dtypes)."""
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


def _make_case(abs_pos, seed, frame_blocks=FRAME_BLOCKS, window=WINDOW, trim=True):
    """One decode step. abs_pos[b] = absolute position of request b's new token.

    ``trim=False`` is a full-attention layer (Gemma 3): the whole table from block 0, no offset; with
    ``window=None`` nothing is outside the window.
    """
    import torch

    FRAME_BLOCKS = frame_blocks  # noqa: N806
    WINDOW = window if window is not None else 1 << 24  # noqa: N806
    g = torch.Generator().manual_seed(seed)
    B = len(abs_pos)
    T = B  # S_decode = 1
    abs_pos = torch.tensor(abs_pos, dtype=torch.int64)
    # Runner (S_decode = 1): start_block = max(0, ctx // bs - frame + 1), ctx = abs_pos.
    start_block = torch.clamp(abs_pos // BLOCK - FRAME_BLOCKS + 1, min=0)
    if not trim:
        assert int(abs_pos.max()) < FRAME_BLOCKS * BLOCK
        start_block = torch.zeros_like(start_block)
    offset = (start_block * BLOCK).to(torch.int32)
    frame_pos = abs_pos - offset

    n_blocks = 1 + B * FRAME_BLOCKS + 2  # block 0 = vLLM's null block, never allocated
    perm = (
        (torch.randperm(B * FRAME_BLOCKS, generator=g) + 1)
        .view(B, FRAME_BLOCKS)
        .to(torch.int32)
    )
    table = perm.clone()
    for b in range(B):
        fp, st = int(frame_pos[b]), max(0, int(frame_pos[b]) - WINDOW + 1)
        for j in range(FRAME_BLOCKS):
            # Freed by the SlidingWindowManager (wholly below the window) or not yet allocated.
            if (j + 1) * BLOCK <= st or j * BLOCK > fp:
                table[b, j] = -1

    # Post-norm / post-RoPE stand-ins: q, k RMS-normed with a QK-norm-like weight, v RMS-normed (V-norm).
    wq = 0.5 + torch.rand(D, generator=g)
    wk = 0.5 + torch.rand(D, generator=g)
    q = (_rms(torch.randn(Q_HEADS, T, D, generator=g)) * wq).bfloat16()
    k = (_rms(torch.randn(KV_HEADS, T, D, generator=g)) * wk).bfloat16()
    v = _rms(torch.randn(KV_HEADS, T, D, generator=g)).bfloat16()
    planes = _rms(torch.randn(2, n_blocks, KV_HEADS, BLOCK, D, generator=g)).bfloat16()
    planes[0] = (planes[0].float() * wk).bfloat16()

    # Poison every slot that must stay invisible (aligned with the request's queries, V large).
    for b in range(B):
        fp, st = int(frame_pos[b]), max(0, int(frame_pos[b]) - WINDOW + 1)
        for j in range(FRAME_BLOCKS):
            blk = int(table[b, j])
            if blk < 0:
                continue
            for s in range(BLOCK):
                f = j * BLOCK + s
                if f < st or f >= fp:
                    for h in range(KV_HEADS):
                        qd = q[h * G : (h + 1) * G, b].float().mean(0)
                        planes[0, blk, h, s] = (qd / qd.norm() * 20.0).bfloat16()
                        planes[1, blk, h, s] = 8.0
    planes[0, 0] = 30.0  # the null block
    planes[1, 0] = -8.0

    # The new token's K/V written first (write_kv), at its frame slot.
    for b in range(B):
        fp = int(frame_pos[b])
        blk = int(table[b, fp // BLOCK])
        assert blk > 0
        planes[0, blk, :, fp % BLOCK] = k[:, b]
        planes[1, blk, :, fp % BLOCK] = v[:, b]

    return dict(
        B=B,
        q=q,
        k=k,
        v=v,
        planes=planes,
        flat=planes.reshape(-1).clone(),
        dims=(n_blocks, KV_HEADS, BLOCK, D),
        table=table,
        positions=abs_pos,
        offset=offset if trim else None,
    )


def _reference(c, window=WINDOW, offset=True, scaling=1.0):
    """The model's torch decode path: gather the trimmed table (clamp -1 to 0), grouped fp32 attention."""
    import torch

    m = _mod()
    B, M = c["table"].shape
    ids = torch.clamp(c["table"].reshape(-1), min=0).long()
    kg = (
        c["planes"][0][ids]
        .view(B, M, KV_HEADS, BLOCK, D)
        .permute(0, 2, 1, 3, 4)
        .reshape(B, KV_HEADS, M * BLOCK, D)
    )
    vg = (
        c["planes"][1][ids]
        .view(B, M, KV_HEADS, BLOCK, D)
        .permute(0, 2, 1, 3, 4)
        .reshape(B, KV_HEADS, M * BLOCK, D)
    )
    return m.grouped_decode_attention_torch(
        c["q"],
        kg,
        vg,
        c["positions"],
        c["offset"] if offset else None,
        B,
        1,
        M * BLOCK,
        KV_HEADS,
        G,
        scaling,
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


def _run(c, lnc, kernel, pkv=None, window=WINDOW, q_scale=1.0):
    import torch

    m = _mod()
    if pkv is not None:
        os.environ["GEMMA4_D256_PKV"] = pkv
    try:
        return m.swa_decode_attention(
            _launcher(lnc),
            c["q"] if q_scale == 1.0 else c["q"] * q_scale,
            c["k"],
            c["v"],
            c["flat"],
            c["dims"],
            c["table"],
            c["positions"],
            c["offset"],
            window,
            torch.zeros(128, 1, dtype=torch.int32),
            lnc,
            kernel=kernel,
        )
    finally:
        os.environ.pop("GEMMA4_D256_PKV", None)


def _check(got, ref, tol=1e-1):
    got, ref = got.float().numpy(), ref.float().numpy()
    assert got.shape == ref.shape
    assert not np.isnan(got).any()
    err = np.abs(got - ref).max()
    cos = float((got * ref).sum() / (np.linalg.norm(got) * np.linalg.norm(ref)))
    assert err < tol and cos > 0.9995, f"max|err|={err:.3e} cos={cos:.6f}"
    return err, cos


# Absolute positions. 2000 / 1500: window full, frame trimmed (offset > 0, null head blocks);
# 1151: offset 0, active token in the last frame slot; 40: short request (offset 0).
_CASES = {
    1: [2000],
    3: [2000, 40, 1500],
    4: [2000, 1151, 1500, 700],
}


@pytest.mark.parametrize("kernel", ["gemma4", "vendored"])
@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("B", [1, 3, 4])
def test_kernel_matches_torch_decode(B, lnc, kernel):
    c = _make_case(_CASES[B], seed=100 * B + 10 * lnc + (kernel == "gemma4"))
    assert (c["offset"] > 0).any()
    got = _run(c, lnc, kernel)
    ref = _reference(c)
    _check(got, ref)
    # Negative control: a reference without the sliding window reads poisoned slots and must not match.
    with pytest.raises(AssertionError):
        _check(got, _reference(c, window=None))


@pytest.mark.parametrize("pkv", ["0", "1"])
def test_partitioned_kv_load_both_ways(pkv):
    """gemma4 kernel at LNC1 B=4 with partitioned_kv_load forced off and on: same answer."""
    c = _make_case(_CASES[4], seed=7)
    _check(_run(c, 1, "gemma4", pkv=pkv), _reference(c))


def test_plan_frame():
    m = _mod()
    # gemma4: batch_shard_sprior_max makes every even folded batch batch-shard; no padding at 1152.
    for B in (1, 3, 4, 16):
        p = m.plan_frame(36, 32, 4 * B, G, 1, 2, "gemma4", "auto")
        assert p.blocks == 36 and p.batch_sharded and not p.sprior_sharded
    assert m.plan_frame(
        36, 32, 4, G, 1, 1, "gemma4", "auto"
    ).partitioned_kv_load  # 4 folded per core
    assert not m.plan_frame(
        36, 32, 4, G, 1, 2, "gemma4", "auto"
    ).partitioned_kv_load  # 2 per core
    # vendored (stock rule): small folded batches split s_prior on LNC2 -> 1152 padded to 1280.
    for B in (1, 3, 4):
        p = m.plan_frame(36, 32, 4 * B, G, 1, 2, "vendored", "auto")
        assert p.sprior_sharded and p.blocks == 40
    assert (
        m.plan_frame(36, 32, 64, G, 1, 2, "vendored", "auto").blocks == 36
    )  # B=16 batch-shards
    assert m.plan_frame(36, 32, 4, G, 1, 1, "vendored", "auto").blocks == 36


def test_inputs_layout():
    """Frame coordinates, folding and the per-head table, without the simulator kernel."""
    import torch

    m = _mod()
    c = _make_case(_CASES[3], seed=3)
    kw = m.swa_decode_inputs(
        c["q"],
        c["k"],
        c["v"],
        c["table"],
        c["positions"],
        c["offset"],
        WINDOW,
        c["dims"],
        2,
        "vendored",
        "auto",
    )
    fp = (c["positions"] - c["offset"]).float()
    assert torch.equal(kw["pos_ids"][::KV_HEADS, 0], fp)
    assert torch.equal(
        kw["start_pos_ids"][::KV_HEADS, 0], torch.clamp(fp - WINDOW + 1, min=0)
    )
    assert kw["block_table"].shape == (
        3 * KV_HEADS,
        40,
    )  # padded for the LNC2 s_prior split
    assert (kw["block_table"][:, 36:] == -1).all()
    t = c["table"][1, 0]
    assert kw["block_table"][KV_HEADS + 2, 0] == (t * KV_HEADS + 2 if t >= 0 else -1)
    # q rows (b, h*d) and v folded (b, kv)
    assert torch.equal(kw["q_rows"].view(3, Q_HEADS, D)[2, 5], c["q"][5, 2])
    assert torch.equal(kw["v_active"][2 * KV_HEADS + 1, 0, 0], c["v"][1, 2])


@pytest.mark.parametrize("kernel", ["gemma4", "vendored"])
@pytest.mark.parametrize("lnc", [1, 2])
def test_self_slot_not_read_from_cache(lnc, kernel):
    """The new token is attended once, from the active K/V; its cache slot (already written) is not a prior slot.

    The kernel sees a cache whose self slot is poisoned; the reference sees the written cache. Equal outputs mean
    the kernel neither reads that slot nor counts the token twice (a pos_ids off-by-one does both)."""
    c = _make_case(_CASES[3], seed=21)
    ref = _reference(c)
    poisoned = c["planes"].clone()
    fpos = c["positions"] - c["offset"]
    for b in range(c["B"]):
        fp = int(fpos[b])
        blk = int(c["table"][b, fp // BLOCK])
        for h in range(KV_HEADS):
            qd = c["q"][h * G : (h + 1) * G, b].float().mean(0)
            poisoned[0, blk, h, fp % BLOCK] = (qd / qd.norm() * 20.0).bfloat16()
            poisoned[1, blk, h, fp % BLOCK] = 8.0
    c["flat"] = poisoned.reshape(-1).clone()
    _check(_run(c, lnc, kernel), ref)


# Gemma 3 full-attention layers (head_dim 256): the kernel reads the whole (or context-bucketed) table from block 0,
# no swa_kv_pos_offset, and model.py passes a window larger than any context (_NO_WINDOW). Gemma 3 also scales Q by
# query_pre_attn_scalar ** -0.5 = 1/16 before the kernel (exact in bf16); the reference applies it as the softmax
# scale on the unscaled Q.
_NO_WINDOW = 1 << 24
_FULL_CASES = {1: [2000], 3: [2047, 40, 1500]}


@pytest.mark.parametrize("kernel", ["gemma4", "vendored"])
@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("B", [1, 3])
def test_full_attention_layer_no_window(B, lnc, kernel):
    c = _make_case(
        _FULL_CASES[B],
        seed=500 + 10 * B + lnc,
        frame_blocks=64,
        window=None,
        trim=False,
    )
    got = _run(c, lnc, kernel, window=_NO_WINDOW, q_scale=1.0 / 16)
    ref = _reference(c, window=None, scaling=1.0 / 16)
    _check(got, ref)
    # Negative controls: a 1024 window (would drop early context) and the unscaled softmax must not match.
    with pytest.raises(AssertionError):
        _check(got, _reference(c, window=WINDOW, scaling=1.0 / 16))
    with pytest.raises(AssertionError):
        _check(got, _reference(c, window=None, scaling=1.0))
