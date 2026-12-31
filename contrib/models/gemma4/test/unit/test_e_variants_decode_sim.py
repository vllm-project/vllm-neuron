# SPDX-License-Identifier: Apache-2.0
"""Decode attention kernel (``src/kernels/swa_decode.py``) at the Gemma 4 E2B / E4B per-rank shapes, on the NKI CPU
simulator, against the model's own PyTorch decode math.

Run with ``NKI_SIMULATOR=1`` (skipped otherwise): ``NKI_SIMULATOR=1 pytest --noconftest
test/unit/test_e_variants_decode_sim.py``.

E2B / E4B have 8 query heads, 2 (E4B) or 1 (E2B) KV heads on both layer types, a 512-token window and no K=V. One rank:

| config | Q heads | KV heads | G |
|---|---|---|---|
| E4B / E2B at TP=4 (KV heads replicated x2 / x4) | 2 | 1 | 2 |
| E4B at TP=1 | 8 | 2 | 4 |
| E2B at TP=1 | 8 | 1 | 8 |

Sliding layers (head_dim 256) decode over the runner's window-trimmed table: ``512 // block + 1`` blocks rounded up to a
multiple of 128 tokens (``_compute_swa_num_blocks``), i.e. 20 x 32 or 10 x 64 = 640 tokens, with a nonzero
``swa_kv_pos_offset``. The kernel planner pads the table with null blocks where the LNC=2 split needs a multiple of 256.
Global layers (head_dim 512, V != K) decode over the full table from block 0 (no window; the opt-in
``GEMMA4_D512_DECODE=1`` path: ``kernel="gemma4"``, ``pkv="0"``).

Every slot the step must not attend to is poisoned (outside the window, at or after the active position, the null block),
and negative controls (no window on a sliding layer, a window on a global layer) must not match. Each case first asks the
model's static DMA-descriptor guard (``swa_decode_kernel_fits``); a refused case must make ``swa_decode_inputs`` raise,
which is the model's signal to take the PyTorch path. Simulator result only; hardware validation is still required.
"""

import importlib
import importlib.util
import os
import pathlib
import sys
import types
import zlib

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
P_MAX = 128
WINDOW = 512

# (Q heads, KV heads) per rank
GEOMS = {"tp4": (2, 1), "e4b-tp1": (8, 2), "e2b-tp1": (8, 1)}


def _mod():
    """Import src/kernels/swa_decode.py without the gemma4_neuron package (its register() needs vLLM)."""
    name = "_gemma4_kernels"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(_KDIR)]
        sys.modules[name] = pkg
    return importlib.import_module(f"{name}.swa_decode")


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


def _seed(*key):
    return zlib.crc32(repr(key).encode()) % 10_000


def runner_swa_blocks(window: int, block: int, batch: int, lnc: int) -> int:
    """vLLM Neuron 0.32 ``_compute_swa_num_blocks`` (no clip: max_model_len is larger than the window)."""
    n = window // block + 1
    per = P_MAX // block
    n = -(-n // per) * per
    if batch % lnc:
        n = max(n, (2 * lnc * P_MAX) // block)
    return n


def _make_case(abs_pos, q_heads, kv_heads, d, block, frame_blocks, window, seed):
    """One decode step (S_decode = 1). ``window=None``: a global layer over the full table from block 0."""
    import torch

    g = torch.Generator().manual_seed(seed)
    B = len(abs_pos)
    G = q_heads // kv_heads
    pos = torch.tensor(abs_pos, dtype=torch.int64)
    if window is not None:
        start_block = torch.clamp(pos // block - frame_blocks + 1, min=0)
    else:
        assert int(pos.max()) < frame_blocks * block
        start_block = torch.zeros_like(pos)
    offset = (start_block * block).to(torch.int32)
    fpos = pos - offset
    w = window if window is not None else 1 << 30

    n_blocks = 1 + B * frame_blocks + 2  # block 0 = vLLM's null block
    table = (
        (torch.randperm(B * frame_blocks, generator=g) + 1)
        .view(B, frame_blocks)
        .to(torch.int32)
    )
    for b in range(B):
        fp, st = int(fpos[b]), max(0, int(fpos[b]) - w + 1)
        for j in range(frame_blocks):
            if (j + 1) * block <= st or j * block > fp:
                table[b, j] = -1  # freed below the window, or not yet allocated

    wq = 0.5 + torch.rand(d, generator=g)
    wk = 0.5 + torch.rand(d, generator=g)
    q = (_rms(torch.randn(q_heads, B, d, generator=g)) * wq).bfloat16()
    k = (_rms(torch.randn(kv_heads, B, d, generator=g)) * wk).bfloat16()
    v = _rms(
        torch.randn(kv_heads, B, d, generator=g)
    ).bfloat16()  # V-norm; independent of K (no K=V)
    planes = _rms(torch.randn(2, n_blocks, kv_heads, block, d, generator=g)).bfloat16()
    planes[0] = (planes[0].float() * wk).bfloat16()

    for b in range(B):
        fp, st = int(fpos[b]), max(0, int(fpos[b]) - w + 1)
        for j in range(frame_blocks):
            blk = int(table[b, j])
            if blk < 0:
                continue
            for s in range(block):
                f = j * block + s
                if f < st or f >= fp:
                    for h in range(kv_heads):
                        qd = q[h * G : (h + 1) * G, b].float().mean(0)
                        planes[0, blk, h, s] = (qd / qd.norm() * 20.0).bfloat16()
                        planes[1, blk, h, s] = 8.0
    # Global layers: one visible key far back (slot 3), aligned with the queries and with a distinct V, so attention
    # must read the early context (a window would drop it).
    if window is None:
        for b in range(B):
            if int(fpos[b]) > 600:
                blk = int(table[b, 0])
                for h in range(kv_heads):
                    qd = q[h * G : (h + 1) * G, b].float().mean(0)
                    planes[0, blk, h, 3] = (qd / qd.norm() * 12.0).bfloat16()
                    planes[1, blk, h, 3] = -3.0
    planes[0, 0] = 30.0
    planes[1, 0] = -8.0
    for b in range(B):  # write_kv of the new token
        fp = int(fpos[b])
        blk = int(table[b, fp // block])
        assert blk > 0
        planes[0, blk, :, fp % block] = k[:, b]
        planes[1, blk, :, fp % block] = v[:, b]

    return dict(
        B=B,
        G=G,
        q=q,
        k=k,
        v=v,
        planes=planes,
        flat=planes.reshape(-1).clone(),
        dims=(n_blocks, kv_heads, block, d),
        table=table,
        positions=pos,
        offset=offset if window is not None else None,
    )


def _reference(c, window):
    import torch

    m = _mod()
    n_blocks, kvh, block, d = c["dims"]
    B, M = c["table"].shape
    ids = torch.clamp(c["table"].reshape(-1), min=0).long()

    def gather(plane):
        return (
            plane[ids]
            .view(B, M, kvh, block, d)
            .permute(0, 2, 1, 3, 4)
            .reshape(B, kvh, M * block, d)
        )

    return m.grouped_decode_attention_torch(
        c["q"],
        gather(c["planes"][0]),
        gather(c["planes"][1]),
        c["positions"],
        c["offset"],
        B,
        1,
        M * block,
        kvh,
        c["G"],
        1.0,
        window,
    )


def _launcher(lnc):
    import nki

    m = _mod()

    def launch(**kw):
        args = {k: (_np(v) if hasattr(v, "numpy") else v) for k, v in kw.items()}
        return _torch(nki.simulate(m.swa_decode_attention_kernel)[lnc](**args))

    return launch


def _check(got, ref, tol=1e-1):
    got, ref = got.float().numpy(), ref.float().numpy()
    assert got.shape == ref.shape
    assert not np.isnan(got).any()
    err = np.abs(got - ref).max()
    cos = float((got * ref).sum() / (np.linalg.norm(got) * np.linalg.norm(ref)))
    assert err < tol and cos > 0.9995, f"max|err|={err:.3e} cos={cos:.6f}"
    return err, cos


def _fits(c, lnc, kernel, pkv, shard):
    m = _mod()
    q_heads = c["q"].shape[0]
    return m.swa_decode_kernel_fits(
        q_heads,
        c["B"],
        tuple(c["table"].shape),
        c["dims"],
        lnc,
        kernel=kernel,
        pkv=pkv,
        shard=shard,
    )


def _run(c, lnc, window, kernel, pkv, shard):
    import torch

    m = _mod()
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
        window,
        torch.zeros(128, 1, dtype=torch.int32),
        lnc,
        kernel=kernel,
        pkv=pkv,
        shard=shard,
    )


def _positions(B, frame_tokens, window):
    """Mix of a trimmed-frame request, one at the frame edge and short ones (sliding); boundaries (global)."""
    if window is not None:
        base = [2000, frame_tokens - 1, 40, 700, 1311, 513, 96, 5000]
    else:
        base = [
            frame_tokens - 1,
            64,
            frame_tokens // 2 + 3,
            5,
            127,
            frame_tokens - 33,
            300,
            1,
        ]
    return base[:B]


# ---------------------------------------------------------------------------------------------------------------
# Sliding layers: head_dim 256, window 512
# ---------------------------------------------------------------------------------------------------------------

_SWA = [
    (geom, block, B, lnc)
    for geom in GEOMS
    for block in (32, 64)
    for B in (1, 4, 8)
    for lnc in (1, 2)
]


@pytest.mark.parametrize(
    "geom,block,B,lnc", _SWA, ids=[f"{g}-bl{b}-B{n}-lnc{lnc}" for g, b, n, lnc in _SWA]
)
def test_swa_window512(geom, block, B, lnc):
    import torch

    q_heads, kv_heads = GEOMS[geom]
    m = _mod()
    frame = runner_swa_blocks(WINDOW, block, B, lnc)
    assert (
        frame * block == 640
    )  # 512 // block + 1 blocks, rounded to a multiple of 128 tokens
    c = _make_case(
        _positions(B, frame * block, WINDOW),
        q_heads,
        kv_heads,
        256,
        block,
        frame,
        WINDOW,
        seed=_seed(geom, block, B, lnc),
    )
    if B > 1:
        assert (c["offset"] > 0).any() and (c["offset"] == 0).any()
    plan = m.plan_frame(
        frame, block, B * kv_heads, q_heads // kv_heads, 1, lnc, "gemma4", "auto"
    )
    # The LNC2 s_prior split needs a multiple of 256: 640 -> 768 when the planner splits s_prior.
    tokens = plan.blocks * block
    assert tokens % (P_MAX * (lnc if plan.sprior_sharded else 1)) == 0
    print(
        f"\n[swa512] {geom} block={block} B={B} lnc={lnc}: table {frame}->{plan.blocks} blocks ({tokens} tokens), "
        f"sprior_shard={plan.sprior_sharded} batch_shard={plan.batch_sharded} pkv={plan.partitioned_kv_load}"
    )
    if not _fits(c, lnc, "gemma4", "auto", "batch"):
        with pytest.raises(ValueError, match="DGE element limit"):
            m.swa_decode_inputs(
                c["q"],
                c["k"],
                c["v"],
                c["table"],
                c["positions"],
                c["offset"],
                WINDOW,
                c["dims"],
                lnc,
                "gemma4",
            )
        pytest.skip("refused by the DMA guard (PyTorch fallback)")
    got = _run(c, lnc, WINDOW, "gemma4", None, "batch")
    err, cos = _check(got, _reference(c, WINDOW))
    print(f"    max|err|={err:.3e} cos={cos:.6f}")
    with pytest.raises(AssertionError):
        _check(got, _reference(c, None))
    assert torch.isfinite(got.float()).all()


@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("geom", ["tp4", "e2b-tp1"])
def test_swa_window512_vendored_kernel(geom, lnc):
    """GEMMA4_D256_KERNEL=vendored at the 1-KV-head shapes (stock s_prior rule: 640 -> 768 on LNC2)."""
    q_heads, kv_heads = GEOMS[geom]
    m = _mod()
    frame = runner_swa_blocks(WINDOW, 32, 4, lnc)
    plan = m.plan_frame(
        frame, 32, 4 * kv_heads, q_heads // kv_heads, 1, lnc, "vendored", "auto"
    )
    if lnc == 2 and plan.sprior_sharded:
        assert plan.blocks == 24
    c = _make_case(
        _positions(4, frame * 32, WINDOW),
        q_heads,
        kv_heads,
        256,
        32,
        frame,
        WINDOW,
        seed=77 + lnc,
    )
    assert _fits(c, lnc, "vendored", "auto", "batch")
    _check(_run(c, lnc, WINDOW, "vendored", None, "batch"), _reference(c, WINDOW))


def test_runner_frame_sizes():
    """Runner frame widths for window 512 vs 1024 (31B) at the two block sizes and the odd-batch LNC2 floor."""
    for block in (32, 64):
        for B in (1, 2, 3, 4, 8):
            for lnc in (1, 2):
                assert runner_swa_blocks(512, block, B, lnc) * block == 640
                assert runner_swa_blocks(1024, block, B, lnc) * block == 1152


# ---------------------------------------------------------------------------------------------------------------
# Global layers: head_dim 512, V != K, full table (GEMMA4_D512_DECODE=1)
# ---------------------------------------------------------------------------------------------------------------

_GLOBAL = [
    (geom, block, frame_tokens, B, lnc, shard)
    for geom in ("tp4", "e4b-tp1")
    for block in (32, 64)
    for frame_tokens in (1024, 2048)
    for B in (1, 4, 8)
    for lnc, shard in ((1, "sprior"), (2, "sprior"), (2, "batch"))
    if not (
        frame_tokens == 2048 and block == 32 and B == 8
    )  # keeps the simulator time down
]


@pytest.mark.parametrize(
    "geom,block,frame_tokens,B,lnc,shard",
    _GLOBAL,
    ids=[f"{g}-bl{b}-ctx{f}-B{n}-lnc{lnc}-{s}" for g, b, f, n, lnc, s in _GLOBAL],
)
def test_global_d512_v_ne_k(geom, block, frame_tokens, B, lnc, shard):
    q_heads, kv_heads = GEOMS[geom]
    m = _mod()
    frame = frame_tokens // block
    c = _make_case(
        _positions(B, frame_tokens, None),
        q_heads,
        kv_heads,
        512,
        block,
        frame,
        None,
        seed=_seed(geom, block, frame_tokens, B, lnc, shard),
    )
    assert not np.allclose(
        c["planes"][0].float().numpy(), c["planes"][1].float().numpy()
    )
    if not _fits(c, lnc, "gemma4", "0", shard):
        with pytest.raises(ValueError, match="DGE element limit"):
            m.swa_decode_inputs(
                c["q"],
                c["k"],
                c["v"],
                c["table"],
                c["positions"],
                None,
                None,
                c["dims"],
                lnc,
                "gemma4",
                "0",
                shard,
            )
        pytest.skip("refused by the DMA guard (PyTorch fallback)")
    got = _run(c, lnc, None, "gemma4", "0", shard)
    err, cos = _check(got, _reference(c, None))
    print(
        f"\n[d512] {geom} block={block} ctx={frame_tokens} B={B} lnc={lnc} {shard}: max|err|={err:.3e} cos={cos:.6f}"
    )
    with pytest.raises(AssertionError):
        _check(got, _reference(c, WINDOW))


# ---------------------------------------------------------------------------------------------------------------
# DMA guard over the E-variant serving shapes (no simulator kernel; plain-int planning)
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("geom", list(GEOMS))
def test_dma_guard_e_variant_buckets(geom):
    """Every E-variant decode bucket the model can emit either fits the 64 KiB DGE element limit or is refused, and
    the sliding frames (640 tokens) always fit. Global tables up to 32k tokens are refused only at large batches."""
    q_heads, kv_heads = GEOMS[geom]
    m = _mod()
    G = q_heads // kv_heads
    for lnc in (1, 2):
        for B in (1, 2, 4, 8, 16, 32):
            for block in (32, 64):
                frame = runner_swa_blocks(WINDOW, block, B, lnc)
                p = m.dma_elem_plan(
                    frame,
                    block,
                    B * kv_heads,
                    G,
                    1,
                    lnc,
                    "gemma4",
                    "auto",
                    "batch",
                    256,
                )
                assert p.fits, (geom, lnc, B, block, p)
                for ctx in (2048, 8192, 32768):
                    pg = m.dma_elem_plan(
                        ctx // block,
                        block,
                        B * kv_heads,
                        G,
                        1,
                        lnc,
                        "gemma4",
                        "0",
                        "sprior",
                        512,
                    )
                    if B <= 8 and ctx <= 8192:
                        assert pg.fits, (geom, lnc, B, block, ctx, pg)
