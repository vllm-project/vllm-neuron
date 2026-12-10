# SPDX-License-Identifier: Apache-2.0
"""Head_dim 512 global-layer decode attention (``GEMMA4_D512_DECODE=1``) against the model's own PyTorch decode math,
on the NKI CPU simulator.

Run with ``NKI_SIMULATOR=1`` (skipped otherwise): ``NKI_SIMULATOR=1 pytest --noconftest test/unit/test_global_d512_sim.py``.

Shapes are one TP=4 rank of the Gemma 4 global layers: 8 query heads, 1 KV head, head_dim 512, block 64, the full
table from block 0 (no ``swa_kv_pos_offset``, no window; frames of 1024, 4096 and 12288 tokens = max_model_len). The
model passes ``window=None``, ``kernel="gemma4"``, ``pkv="0"`` and ``shard`` from ``GEMMA4_D512_SHARD``; the test calls
``swa_decode_attention`` the same way. K and V planes hold different values (V = v_norm(k_raw), K = RoPE(k_norm(k_raw))).

Every slot the step must not attend to (at or after the active position, unallocated blocks, the null block) is
poisoned, and negative controls (a sliding window, a shifted position) must not match. The kernel's own SBUF
estimate (the allocator's peak, auto-allocated, per partition) is printed; the simulator itself does not check SBUF.
Simulator result only; hardware validation is still required.
"""

import contextlib
import importlib
import importlib.util
import io
import os
import pathlib
import re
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

Q_HEADS, KV_HEADS, D, BLOCK = 8, 1, 512, 64
G = Q_HEADS // KV_HEADS
SBUF_BYTES = 212_984  # usable bytes per partition on trn2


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


def _make_case(abs_pos, frame_blocks, seed):
    """One decode step on the full table. abs_pos[b] = position of request b's new token (< frame)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    B = len(abs_pos)
    pos = torch.tensor(abs_pos, dtype=torch.int64)
    assert int(pos.max()) < frame_blocks * BLOCK

    # Only the blocks a request has reached are allocated; the rest of the row is -1.
    used = [int(p) // BLOCK + 1 for p in abs_pos]
    n_blocks = 1 + sum(used) + 2  # block 0 = vLLM's null block
    perm = (torch.randperm(sum(used), generator=g) + 1).to(torch.int32)
    table = torch.full((B, frame_blocks), -1, dtype=torch.int32)
    o = 0
    for b in range(B):
        table[b, : used[b]] = perm[o : o + used[b]]
        o += used[b]

    wq = 0.5 + torch.rand(D, generator=g)
    wk = 0.5 + torch.rand(D, generator=g)
    q = (_rms(torch.randn(Q_HEADS, B, D, generator=g)) * wq).bfloat16()
    k = (_rms(torch.randn(KV_HEADS, B, D, generator=g)) * wk).bfloat16()
    v = _rms(torch.randn(KV_HEADS, B, D, generator=g)).bfloat16()
    planes = _rms(torch.randn(2, n_blocks, KV_HEADS, BLOCK, D, generator=g)).bfloat16()
    planes[0] = (planes[0].float() * wk).bfloat16()

    # Poison: every slot at or after the active position in the allocated blocks (aligned with the queries).
    for b in range(B):
        p = int(pos[b])
        qd = q[:, b].float().mean(0)
        kp = (qd / qd.norm() * 20.0).bfloat16()
        for j in range(used[b]):
            blk = int(table[b, j])
            lo = max(0, p - j * BLOCK)
            if lo < BLOCK:
                planes[0, blk, 0, lo:] = kp
                planes[1, blk, 0, lo:] = 8.0
    planes[0, 0] = 30.0  # the null block
    planes[1, 0] = -8.0
    # The new token's K/V written first (write_kv) at its slot.
    for b in range(B):
        p = int(pos[b])
        blk = int(table[b, p // BLOCK])
        planes[0, blk, :, p % BLOCK] = k[:, b]
        planes[1, blk, :, p % BLOCK] = v[:, b]

    return dict(
        B=B,
        q=q,
        k=k,
        v=v,
        planes=planes,
        flat=planes.reshape(-1).clone(),
        dims=(n_blocks, KV_HEADS, BLOCK, D),
        table=table,
        positions=pos,
    )


def _reference(c, window=None, positions=None):
    """The model's torch decode path: gather the table (clamp -1 to 0), grouped fp32 attention, scale 1.0."""
    import torch

    m = _mod()
    B, M = c["table"].shape
    ids = torch.clamp(c["table"].reshape(-1), min=0).long()

    def gather(plane):
        return (
            plane[ids]
            .view(B, M, KV_HEADS, BLOCK, D)
            .permute(0, 2, 1, 3, 4)
            .reshape(B, KV_HEADS, M * BLOCK, D)
        )

    return m.grouped_decode_attention_torch(
        c["q"],
        gather(c["planes"][0]),
        gather(c["planes"][1]),
        c["positions"] if positions is None else positions,
        None,
        B,
        1,
        M * BLOCK,
        KV_HEADS,
        G,
        1.0,
        window,
    )


class _Launcher:
    """nki.simulate launcher that records the kernel allocator's peak SBUF usage (bytes per partition)."""

    def __init__(self, lnc):
        self.lnc = lnc
        self.sbuf_peak = None
        self.kw = None

    def __call__(self, **kw):
        import nki
        from nkilib.core.utils import logging as nlog

        m = _mod()
        self.kw = {k: v for k, v in kw.items() if not hasattr(v, "numpy")}
        args = {k: (_np(v) if hasattr(v, "numpy") else v) for k, v in kw.items()}
        nlog._ENV_LOG_LEVELS["gemma4-swa-decode"] = nlog.LogLevel.DEBUG
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                out = nki.simulate(m.swa_decode_attention_kernel)[self.lnc](**args)
        finally:
            nlog._ENV_LOG_LEVELS.pop("gemma4-swa-decode", None)
        hits = re.findall(r"SB memory statistics: max_usage=(\d+) B", buf.getvalue())
        self.sbuf_peak = max(int(h) for h in hits) if hits else None
        return _torch(out)


def _run(c, lnc, shard):
    import torch

    m = _mod()
    launch = _Launcher(lnc)
    out = m.swa_decode_attention(
        launch,
        c["q"],
        c["k"],
        c["v"],
        c["flat"],
        c["dims"],
        c["table"],
        c["positions"],
        None,
        None,  # no window
        torch.zeros(128, 1, dtype=torch.int32),
        lnc,
        kernel="gemma4",
        pkv="0",
        shard=shard,
    )
    return out, launch


def _check(got, ref, tol=1e-1):
    got, ref = got.float().numpy(), ref.float().numpy()
    assert got.shape == ref.shape
    assert not np.isnan(got).any()
    err = np.abs(got - ref).max()
    cos = float((got * ref).sum() / (np.linalg.norm(got) * np.linalg.norm(ref)))
    assert err < tol and cos > 0.9995, f"max|err|={err:.3e} cos={cos:.6f}"
    return err, cos


# (frame_blocks, positions). Includes a frame-full request (pos = frame - 1, active token in the last slot), a
# request at block boundaries, and a short one; unused table entries are -1.
_CASES = {
    (16, 1): [1023],
    (16, 3): [1023, 64, 700],
    (16, 4): [1000, 1023, 5, 511],
    (64, 1): [4095],
    (64, 3): [3000, 4095, 130],
    (64, 4): [4095, 2048, 64, 3333],
    (192, 1): [12287],
    (192, 3): [12287, 64, 8191],
    (192, 4): [12000, 12287, 8192, 300],
}

# Full matrix at 1024, 4096 and 12288 (= max_model_len; LNC1 has one shard mode only, the flag acts on LNC2).
_PARAMS = [
    (16, B, lnc, sh) for B in (1, 3, 4) for lnc in (1, 2) for sh in ("sprior", "batch")
]
_PARAMS += [(64, B, 2, sh) for B in (1, 3, 4) for sh in ("sprior", "batch")]
_PARAMS += [(64, 4, 1, "sprior")]
_PARAMS += [(64, B, 1, "sprior") for B in (1, 3)]
_PARAMS += [
    (192, B, lnc, sh)
    for B in (1, 3, 4)
    for lnc in (1, 2)
    for sh in ("sprior", "batch")
    if lnc == 2 or sh == "sprior"
]


# Decode-context buckets of hardware run 1 (2048 / 4096 / 8192, plus the full 12288 table) at B 1 / 4 / 8, LNC2. The
# B >= 4 cases batch V gathers across folds or batches: on the stock kernel they exceed the 64 KiB DGE element limit
# (NCC_IBVF083 at compile time, not modelled by the simulator); this runs the patched nkilib_g4_d512 copy.
_BUCKET_CASES = {
    (32, 1): [2047],
    (32, 4): [2047, 64, 1000, 1500],
    (32, 8): [2047, 64, 1000, 1500, 5, 2000, 1024, 777],
    (64, 1): [4095],
    (64, 4): [4095, 2048, 64, 3333],
    (64, 8): [4095, 2048, 64, 3333, 4000, 1, 2500, 3071],
    (128, 1): [8191],
    (128, 4): [8191, 4096, 64, 6000],
    (128, 8): [8191, 4096, 64, 6000, 7000, 3, 5000, 8000],
    (192, 1): [12287],
    (192, 4): [12000, 12287, 8192, 300],
    (192, 8): [12000, 12287, 8192, 300, 9000, 64, 4097, 11111],
}
_BUCKET_PARAMS = [
    (fb, B, 2, sh)
    for fb in (32, 64, 128, 192)
    for B in (1, 4, 8)
    for sh in ("sprior", "batch")
]


@pytest.mark.parametrize("frame_blocks,B,lnc,shard", _BUCKET_PARAMS)
def test_global_d512_buckets_match_torch_decode(frame_blocks, B, lnc, shard):
    m = _mod()
    c = _make_case(
        _BUCKET_CASES[(frame_blocks, B)],
        frame_blocks,
        seed=7000 + 1000 * frame_blocks + 10 * B,
    )
    plan = m.dma_elem_plan(frame_blocks, BLOCK, B, G, 1, lnc, "gemma4", "0", shard, D)
    assert plan.fits, plan  # every K/V gather <= 64 KiB with the patched kernel
    got, launch = _run(c, lnc, shard)
    err, cos = _check(got, _reference(c))
    print(
        f"\n[d512 bucket] ctx={frame_blocks * BLOCK} B={B} lnc={lnc} shard={shard}: max|err|={err:.3e} cos={cos:.6f} "
        f"resized block {plan.resized_block_len}, K/V gather {plan.k_elem_bytes}/{plan.v_elem_bytes} B, "
        f"SBUF estimate={launch.sbuf_peak} B/partition"
    )
    if launch.sbuf_peak is not None:
        assert launch.sbuf_peak <= SBUF_BYTES


@pytest.mark.parametrize("frame_blocks,B,lnc,shard", _PARAMS)
def test_global_d512_matches_torch_decode(frame_blocks, B, lnc, shard):
    import torch

    m = _mod()
    c = _make_case(
        _CASES[(frame_blocks, B)], frame_blocks, seed=1000 * frame_blocks + 10 * B + lnc
    )
    got, launch = _run(c, lnc, shard)
    ref = _reference(c)
    err, cos = _check(got, ref)
    plan = m.plan_frame(frame_blocks, BLOCK, B, G, 1, lnc, "gemma4", "0", shard)
    assert launch.kw.get("partitioned_kv_load") is False
    assert "start_pos_ids" not in launch.kw  # no window passed
    print(
        f"\n[d512] frame={frame_blocks * BLOCK} B={B} lnc={lnc} shard={shard}: max|err|={err:.3e} cos={cos:.6f} "
        f"plan(blocks={plan.blocks}, sprior_sharded={plan.sprior_sharded}, batch_sharded={plan.batch_sharded}, "
        f"bssm={plan.batch_shard_sprior_max}) kernel SBUF estimate={launch.sbuf_peak} B/partition "
        f"(of {SBUF_BYTES})"
    )
    if launch.sbuf_peak is not None:
        assert launch.sbuf_peak <= SBUF_BYTES
    # Negative controls: a sliding window (drops early context) must not match; nor, when a request has slots after
    # its position, a reference that attends the whole table (reads the poisoned slots and null-block padding).
    with pytest.raises(AssertionError):
        _check(got, _reference(c, window=frame_blocks * BLOCK // 4))
    full = torch.full_like(c["positions"], frame_blocks * BLOCK - 1)
    if not torch.equal(full, c["positions"]):
        with pytest.raises(AssertionError):
            _check(got, _reference(c, positions=full))


def test_plan_global():
    """Sharding of the full 12288 table: stock rule splits s_prior on LNC2, batch mode batch-shards even batches."""
    m = _mod()
    for B in (1, 3, 4):
        p = m.plan_frame(192, BLOCK, B, G, 1, 2, "gemma4", "0", "sprior")
        assert (
            p.batch_shard_sprior_max == 0
            and p.blocks == 192
            and not p.partitioned_kv_load
        )
        assert p.sprior_sharded == (B * G < 128) and not p.batch_sharded
        q = m.plan_frame(192, BLOCK, B, G, 1, 2, "gemma4", "0", "batch")
        assert (
            q.blocks == 192
            and q.batch_sharded == (B % 2 == 0)
            and q.sprior_sharded == (B % 2 == 1)
        )
    # B*G >= 128 batch-shards under the stock rule as well.
    assert m.plan_frame(192, BLOCK, 16, G, 1, 2, "gemma4", "0", "sprior").batch_sharded


def test_inputs_no_window():
    """window=None: no start_pos_ids, pos_ids = absolute positions, the table only remapped (1 KV head)."""
    import torch

    m = _mod()
    c = _make_case(_CASES[(16, 3)], 16, seed=3)
    kw = m.swa_decode_inputs(
        c["q"],
        c["k"],
        c["v"],
        c["table"],
        c["positions"],
        None,
        None,
        c["dims"],
        2,
        "gemma4",
        "0",
        "sprior",
    )
    assert "start_pos_ids" not in kw
    assert torch.equal(kw["pos_ids"][:, 0], c["positions"].float())
    assert torch.equal(kw["block_table"], c["table"])
    assert kw["partitioned_kv_load"] is False and kw["batch_shard_sprior_max"] == 0
    # zeros offset (context-bucketed tables) gives the same frame coordinates
    kw0 = m.swa_decode_inputs(
        c["q"],
        c["k"],
        c["v"],
        c["table"],
        c["positions"],
        torch.zeros(3, dtype=torch.int32),
        None,
        c["dims"],
        2,
        "gemma4",
        "0",
        "sprior",
    )
    assert torch.equal(kw0["pos_ids"], kw["pos_ids"])


def test_global_shard_env(monkeypatch):
    m = _mod()
    monkeypatch.delenv("GEMMA4_D512_SHARD", raising=False)
    assert m.env_global_shard() == "sprior"
    monkeypatch.setenv("GEMMA4_D512_SHARD", "batch")
    assert m.env_global_shard() == "batch"
    monkeypatch.setenv("GEMMA4_D512_SHARD", "x")
    with pytest.raises(ValueError):
        m.env_global_shard()
