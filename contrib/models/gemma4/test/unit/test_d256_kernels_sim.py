# SPDX-License-Identifier: Apache-2.0
"""Vendored head_dim-256 decode kernels (``src/kernels/nkilib_d256``) against a NumPy reference, on the NKI
CPU simulator.

Run with ``NKI_SIMULATOR=1``; skipped otherwise. Needs ``nki`` and ``nkilib`` (nki 0.8.0 / nkilib 2.34) but not
vLLM, so it also runs from a bare simulator venv (``pytest --noconftest``). The target defaults to trn2.

Shapes are one TP=4 rank of the Gemma 4 sliding-window layers: head_dim 256, 8 query heads, 4 KV heads, block
size 32 and the runner's window-trimmed decode frame (36 blocks = 1152 tokens, ``swa_kv_pos_offset`` frame
coordinates). The hidden size is reduced to 1024 to keep the simulator fast; it does not change the attention
path. Every case checks the attention output (and, with the in-kernel update, the written cache rows) against
an independent float32 reference.

Two mask modes:
- ``pos``: ``pos_ids`` + ``swa_start_pos_ids``, mask generated in the kernel. nkilib 2.34 then appends the
  active KV as its own tile (``append_active_kv``).
- ``ext``: an external folded mask (as ``gen_attention_decode_mask(..., kv_heads=...)`` builds it), active
  token at the frame tail. This is the tail-overwrite path that the grouped d-tiled stitch patch changes.

This is a simulator-only result; hardware validation is still required (see the task notes).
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

_KDIR = pathlib.Path(__file__).resolve().parents[2] / "src" / "kernels" / "nkilib_d256"

# Gemma 4 sliding-window layer, one TP=4 rank.
Q_HEADS, KV_HEADS, D, BLOCK, WINDOW = 8, 4, 256, 32, 1024
H = 1024
EPS = 1e-6


def _kernels():
    """Import the vendored modules without importing gemma4_neuron (which needs vLLM)."""
    name = "_gemma4_nkilib_d256"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(_KDIR)]
        sys.modules[name] = pkg
    abt = importlib.import_module(f"{name}.attention_block_tkg")
    tkg = importlib.import_module(f"{name}.attention_tkg")
    return abt, tkg


def _bf16():
    import ml_dtypes

    return ml_dtypes.bfloat16


def _f32(x):
    return np.asarray(x).astype(np.float32)


def _rms(x, w=None):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return y * w if w is not None else y


def _rope(x, cos, sin):
    """Contiguous-halves RoPE (HF rotate_half). x [..., D]; cos/sin [D/2] broadcastable."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _make_case(B, n_frame_blocks, pos_frame, seed, mode, null_head_blocks=True):
    """Kernel inputs plus what the reference needs. pos_frame[b] = frame position of the active token."""
    bf = _bf16()
    rng = np.random.default_rng(seed)
    S = 1
    s_ctx = n_frame_blocks * BLOCK
    n_pool = B * n_frame_blocks + 3
    X = rng.uniform(-1, 1, (B, S, H)).astype(bf)
    W_qkv = rng.normal(0, 1 / np.sqrt(H), (H, D * (Q_HEADS + 2 * KV_HEADS))).astype(bf)
    gq = rng.uniform(0.5, 1.5, (1, D)).astype(bf)
    gk = rng.uniform(0.5, 1.5, (1, D)).astype(bf)
    cos = rng.uniform(-1, 1, (D // 2, B, S)).astype(bf)
    sin = rng.uniform(-1, 1, (D // 2, B, S)).astype(bf)
    K_cache = rng.uniform(-1, 1, (n_pool, KV_HEADS, BLOCK, D)).astype(bf)
    V_cache = rng.uniform(-1, 1, (n_pool, KV_HEADS, BLOCK, D)).astype(bf)
    # Shared vLLM table [B, n_frame_blocks] of base blocks, every entry a real block so a mask leak shows up.
    # Disjoint blocks per request (as vLLM allocates them), in random pool order.
    table = (
        rng.permutation(n_pool)[: B * n_frame_blocks]
        .reshape(B, n_frame_blocks)
        .astype(np.int32)
    )
    pos = np.asarray(pos_frame, np.float32).reshape(B, 1)
    start = np.maximum(0, pos - WINDOW + 1).astype(np.float32)
    if null_head_blocks:
        # Blocks wholly below the window start, and blocks after the active token, are null (-1) as the
        # runner gives them (freed by the SlidingWindowManager / not yet allocated).
        for b in range(B):
            for j in range(n_frame_blocks):
                if (j + 1) * BLOCK <= start[b, 0] or j * BLOCK > pos[b, 0]:
                    table[b, j] = -1
    # Per-head pool numbering, as kv_cache.build_per_head_block_table builds it.
    kv_h = np.arange(KV_HEADS, dtype=np.int32)[None, :, None]
    per_head = np.where(
        table[:, None, :] < 0, -1, table[:, None, :] * KV_HEADS + kv_h
    ).astype(np.int32)
    c = dict(
        B=B,
        S=S,
        s_ctx=s_ctx,
        X=X,
        W_qkv=W_qkv,
        gq=gq,
        gk=gk,
        cos=cos,
        sin=sin,
        K_cache=K_cache,
        V_cache=V_cache,
        table=table,
        per_head=per_head,
        pos=pos,
        start=start,
    )
    _poison(c, mode)
    return c


def _poison(c, mode):
    """Make every slot the step must NOT attend to (below the window start, at or after the active token, the
    overwritten tail slot) dominate if it leaks: K aligned with that request's queries, V large.

    Gemma 4 scores are unscaled QK-norm dot products, so the softmax is peaky and a mask error over a few
    random keys can hide inside bf16 noise; a poisoned key cannot."""
    q, _, _ = _qkv_reference(c)
    G = Q_HEADS // KV_HEADS
    bf = _bf16()
    frame = np.arange(c["s_ctx"])
    for b in range(c["B"]):
        bad = ~_valid_frame(c, b, mode)
        blk = c["table"][b, frame // BLOCK]
        bad &= blk >= 0  # null blocks are never read
        for h in range(KV_HEADS):
            qd = q[b, h * G : (h + 1) * G].mean(0)
            kp = (4.0 * qd / np.linalg.norm(qd) * np.sqrt(D) / 4).astype(
                bf
            )  # |k| ~ sqrt(D): score ~ 2x a real one
            c["K_cache"][blk[bad], h, frame[bad] % BLOCK] = kp
            c["V_cache"][blk[bad], h, frame[bad] % BLOCK] = bf(8.0)


def _qkv_reference(c):
    """q [B, Q_HEADS, D], k, v [B, KV, D] after QK-norm and RoPE, rounded to bf16 at the kernel's stage
    boundaries (projection, norm, RoPE)."""
    bf = _bf16()

    def r(t):
        return _f32(t.astype(bf))

    B = c["B"]
    x = _f32(c["X"])[:, 0]  # [B, H]
    qkv = r(x @ _f32(c["W_qkv"]))
    q = qkv[:, : Q_HEADS * D].reshape(B, Q_HEADS, D)
    k = qkv[:, Q_HEADS * D : (Q_HEADS + KV_HEADS) * D].reshape(B, KV_HEADS, D)
    v = qkv[:, (Q_HEADS + KV_HEADS) * D :].reshape(B, KV_HEADS, D)
    q, k = r(_rms(q, _f32(c["gq"])[0])), r(_rms(k, _f32(c["gk"])[0]))
    cos = _f32(c["cos"])[:, :, 0].T[:, None, :]  # [B, 1, D/2]
    sin = _f32(c["sin"])[:, :, 0].T[:, None, :]
    return r(_rope(q, cos, sin)), r(_rope(k, cos, sin)), v


def _valid_frame(c, b, mode):
    """Frame slots the step must attend to as prior (the active token is added separately)."""
    p, st, s_ctx = int(c["pos"][b, 0]), int(c["start"][b, 0]), c["s_ctx"]
    frame = np.arange(s_ctx)
    valid = (frame >= st) & (frame < p)
    if mode == "ext":
        valid &= frame < s_ctx - 1  # the active token overwrites the last frame slot
    return valid


def _reference(c, mode, W_out=None, strict=True, ignore_mask=False):
    """float32 reference for one decode step. Returns (attn [B, Q_HEADS, D], k_new, v_new [B, KV, D], out)."""
    B = c["B"]
    G = Q_HEADS // KV_HEADS
    bf = _bf16()
    q, k, v = _qkv_reference(c)

    Kc, Vc = _f32(c["K_cache"]), _f32(c["V_cache"])
    s_ctx = c["s_ctx"]
    attn = np.zeros((B, Q_HEADS, D), np.float32)
    frame = np.arange(s_ctx)
    for b in range(B):
        valid = _valid_frame(c, b, mode)
        blk = c["table"][b, frame // BLOCK]
        if ignore_mask:
            valid = blk >= 0
        off = frame % BLOCK
        for h in range(KV_HEADS):
            kp = Kc[np.maximum(blk, 0), h, off]  # [s_ctx, D]
            vp = Vc[np.maximum(blk, 0), h, off]
            assert not (strict and ((blk < 0) & valid).any()), (
                "a null block inside the window"
            )
            kk = np.concatenate([kp[valid], k[b, h][None]], 0)
            vv = np.concatenate([vp[valid], v[b, h][None]], 0)
            for g in range(G):
                qh = h * G + g
                s = kk @ q[b, qh]  # softmax_scale 1.0 (Gemma 4)
                w = np.exp(s - s.max())
                # The kernel keeps exp(QK - max) in bf16 for the PV matmul and divides by the fp32 sum.
                attn[b, qh] = (_f32(w.astype(bf)) @ vv) / w.sum()
    out = None
    if W_out is not None:
        out = attn.reshape(B, Q_HEADS * D).astype(_bf16()).astype(np.float32) @ _f32(
            W_out
        )
    return attn, k, v, out


def _ext_mask(c, lnc):
    """Folded decode mask (gen_attention_decode_mask(kv_heads=...) layout) in the kernel's QK layout."""
    import torch
    from nkilib.core.attention.attention_tkg_utils import is_qk_swapped
    from nkilib.core.attention.gen_mask_tkg_torch import gen_mask_tkg_hbm_torch_ref

    B, S, s_ctx = c["B"], c["S"], c["s_ctx"]
    G = Q_HEADS // KV_HEADS
    swapped = is_qk_swapped(
        bs=B,
        q_head=Q_HEADS,
        d_head=D,
        s_active=S,
        curr_sprior=s_ctx,
        lnc=lnc,
        p_max=128,
        is_block_kv=True,
        is_2byte_kv=True,
        fp8_packed=False,
        fuse_rope=False,
        kv_heads=KV_HEADS,
    )

    def fold(t):
        return torch.from_numpy(
            np.repeat(t.reshape(B, S), KV_HEADS, axis=0).reshape(1, -1).copy()
        )

    m = gen_mask_tkg_hbm_torch_ref[lnc](
        pos_ids_hbm=fold(c["pos"]),
        bs=B * KV_HEADS,
        q_head=G,
        s_active=S,
        s_prior=s_ctx,
        start_pos_hbm=fold(c["start"]),
        block_len=BLOCK,
        active_mask=torch.ones(S, B * KV_HEADS, G, S),
        transposed_out=swapped,
    ).numpy()
    shape = (B, Q_HEADS, S, s_ctx) if swapped else (s_ctx, B, Q_HEADS, S)
    return np.ascontiguousarray(m.reshape(shape)).astype(np.uint8)


def _run(c, mode, lnc, update_cache, W_out=None):
    import nki
    from nkilib.core.utils.common_types import QuantizationType

    abt, _ = _kernels()
    B, S = c["B"], c["S"]
    kv_idx = None
    if update_cache:
        # The new token's slot in frame position pos (never read as prior: prior is < pos).
        slots = np.zeros((B, KV_HEADS, S), np.uint32)
        for b in range(B):
            p = int(c["pos"][b, 0])
            base = c["table"][b, p // BLOCK]
            assert base >= 0
            for h in range(KV_HEADS):
                slots[b, h, 0] = (base * KV_HEADS + h) * BLOCK + p % BLOCK
        kv_idx = slots
    use_pos = mode == "pos"
    kw = dict(
        X=c["X"],
        X_hidden_dim_actual=None,
        rmsnorm_X_enabled=False,
        rmsnorm_X_eps=None,
        rmsnorm_X_gamma=None,
        W_qkv=c["W_qkv"],
        bias_qkv=None,
        quantization_type_qkv=QuantizationType.NONE,
        weight_dequant_scale_qkv=None,
        input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=True,
        rmsnorm_QK_pre_rope_eps=EPS,
        rmsnorm_QK_pre_rope_W_Q=c["gq"],
        rmsnorm_QK_pre_rope_W_K=c["gk"],
        cos=c["cos"],
        sin=c["sin"],
        rope_contiguous_layout=True,
        rmsnorm_QK_post_rope_enabled=False,
        rmsnorm_QK_post_rope_eps=EPS,
        rmsnorm_QK_post_rope_W_Q=None,
        rmsnorm_QK_post_rope_W_K=None,
        K_cache_transposed=False,
        active_blocks_table=c["per_head"],
        K_cache=c["K_cache"].copy(),
        V_cache=c["V_cache"].copy(),
        attention_mask=np.ones((S, B, Q_HEADS, S), np.uint8)
        if use_pos
        else _ext_mask(c, lnc),
        sink=None,
        update_cache=update_cache,
        kv_cache_update_idx=kv_idx,
        W_out=W_out,
        bias_out=None,
        quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None,
        input_dequant_scale_out=None,
        transposed_out=False,
        out_in_sb=False,
        softmax_scale=1.0,
        pos_ids=c["pos"] if use_pos else None,
        swa_start_pos_ids=c["start"] if use_pos else None,
    )
    res = nki.simulate(abt.attention_block_tkg)[lnc](**kw)
    return [np.asarray(r) for r in res], kw


def _check_attn(got, ref, tol=1e-1):
    """bf16 kernel vs float32 reference. Scores are unscaled (softmax_scale 1.0 after QK-norm), so the bf16
    probabilities differ from fp32 by up to a few 1e-2 on O(1) outputs; a mask error gives cos << 0.999."""
    got, ref = _f32(got), _f32(ref)
    assert not np.isnan(got).any()
    err = np.abs(got - ref).max()
    cos = float((got * ref).sum() / (np.linalg.norm(got) * np.linalg.norm(ref)))
    assert err < tol and cos > 0.9995, f"max|err|={err:.3e} cos={cos:.6f}"
    return err


# (lnc, n_frame_blocks, B, frame positions). 36 blocks = the runner's 1152-token SWA frame at block size 32.
# pos 1100 = window full (start 77, blocks 0-1 null); 40 = short request; 1151 = last frame slot.
_CASES = {
    "lnc1_b1": (1, 36, 1, [1100]),
    "lnc1_b3": (1, 36, 3, [1100, 40, 700]),
    "lnc2_b3_f1280": (2, 40, 3, [1250, 40, 700]),
    "lnc2_b16": (
        2,
        36,
        16,
        [
            1100,
            40,
            700,
            1150,
            1024,
            1023,
            5,
            900,
            1100,
            300,
            31,
            32,
            64,
            1000,
            777,
            1149,
        ],
    ),
}


@pytest.mark.parametrize("mode", ["pos", "ext"])
@pytest.mark.parametrize("case", list(_CASES))
def test_attention_no_update(case, mode):
    lnc, nblk, B, pos = _CASES[case]
    if mode == "ext":
        pos = [
            min(p, nblk * BLOCK - 2) for p in pos
        ]  # tail overwrite: the last frame slot is the active token
    c = _make_case(B, nblk, pos, seed=sum(map(ord, case)), mode=mode)
    (attn, k_new, v_new), _ = _run(c, mode, lnc, update_cache=False)
    r_attn, r_k, r_v, _ = _reference(c, mode)
    _check_attn(attn.reshape(B, Q_HEADS, D), r_attn)
    # Negative control: the same reference without the sliding window (or with the active token's slot
    # attended) must NOT match, so the check above discriminates mask errors.
    # Negative control: the reference that also reads the poisoned slots must not match.
    with pytest.raises(AssertionError):
        _check_attn(
            attn.reshape(B, Q_HEADS, D), _reference(c, mode, ignore_mask=True)[0]
        )
    # New K is returned as [D, B, KV, S], new V as [B, KV, S, D] (post norm + RoPE for K).
    np.testing.assert_allclose(
        _f32(k_new)[..., 0].transpose(1, 2, 0), r_k, rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(_f32(v_new)[:, :, 0], r_v, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("mode", ["pos", "ext"])
@pytest.mark.parametrize("case", ["lnc1_b3", "lnc2_b16"])
def test_in_kernel_kv_update(case, mode):
    """SUPPORTS_D256_BLOCK_KV_UPDATE: the kernel writes K/V of the new token into the paged cache."""
    abt, _ = _kernels()
    assert abt.SUPPORTS_D256_BLOCK_KV_UPDATE
    lnc, nblk, B, pos = _CASES[case]
    if mode == "ext":
        pos = [min(p, nblk * BLOCK - 2) for p in pos]
    c = _make_case(B, nblk, pos, seed=7, mode=mode)
    res, kw = _run(c, mode, lnc, update_cache=True)
    r_attn, r_k, r_v, _ = _reference(c, mode)
    _check_attn(res[0].reshape(B, Q_HEADS, D), r_attn)
    K_after, V_after = _f32(kw["K_cache"]), _f32(kw["V_cache"])
    K_exp, V_exp = _f32(c["K_cache"]).copy(), _f32(c["V_cache"]).copy()
    for b in range(B):
        p = int(c["pos"][b, 0])
        base = c["table"][b, p // BLOCK]
        K_exp[base, :, p % BLOCK] = r_k[b]
        V_exp[base, :, p % BLOCK] = r_v[b]
    np.testing.assert_allclose(K_after, K_exp, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(V_after, V_exp, rtol=2e-2, atol=2e-2)
    # Nothing else in the cache changed.
    changed = (
        np.abs(K_after - _f32(c["K_cache"]))
        .reshape(K_after.shape[0], KV_HEADS, BLOCK, -1)
        .max(-1)
        > 0
    )
    assert changed.sum() <= B * KV_HEADS


@pytest.mark.parametrize("case", ["lnc1_b3", "lnc2_b16"])
def test_in_kernel_out_proj(case):
    """SUPPORTS_D256_OUT_PROJ: d_head 256 consumed as two 128-wide virtual heads by output_projection_tkg."""
    abt, _ = _kernels()
    assert abt.SUPPORTS_D256_OUT_PROJ
    lnc, nblk, B, pos = _CASES[case]
    c = _make_case(B, nblk, pos, seed=11, mode="pos")
    W_out = np.random.default_rng(3).normal(0, 0.05, (Q_HEADS * D, H)).astype(_bf16())
    res, _ = _run(c, "pos", lnc, update_cache=False, W_out=W_out)
    _, _, _, r_out = _reference(c, "pos", W_out=W_out)
    got = _f32(res[0]).reshape(B, H)
    err = np.abs(got - r_out).max()
    cos = float((got * r_out).sum() / (np.linalg.norm(got) * np.linalg.norm(r_out)))
    assert cos > 0.9995 and err < 0.02 * np.abs(r_out).max() + 0.05, (
        f"max|err|={err:.3e} cos={cos:.6f}"
    )


def test_group_stitch_reached_on_ext_mask_path():
    """The grouped d-tiled K/V stitch (the attention_tkg patch) runs only on the tail-overwrite path."""
    _, tkg = _kernels()
    assert tkg.D_TILED_STITCH
    seen = []
    orig = tkg._d_tiled_stitch_group_size

    def spy(*a, **k):
        n = orig(*a, **k)
        seen.append(n)
        return n

    tkg._d_tiled_stitch_group_size = spy
    try:
        lnc, nblk, B, pos = _CASES["lnc1_b3"]
        c = _make_case(
            B, nblk, [min(p, nblk * BLOCK - 2) for p in pos], seed=5, mode="ext"
        )
        _run(c, "ext", lnc, update_cache=False)
        ext = list(seen)
        seen.clear()
        c = _make_case(B, nblk, pos, seed=5, mode="pos")
        _run(c, "pos", lnc, update_cache=False)
        posm = list(seen)
    finally:
        tkg._d_tiled_stitch_group_size = orig
    assert max(ext) > 1, ext
    assert max(posm) == 1, posm  # append_active_kv: the stitch stays off


@pytest.mark.parametrize("mode", ["pos", "ext"])
@pytest.mark.parametrize("case", ["lnc1_b3", "lnc2_b16"])
def test_matches_stock_nkilib(case, mode):
    """Without out-proj / KV update (the stock-supported d256 surface) the patched copy is bit-identical to the
    installed nkilib 2.34 kernel: the patches only regroup copies (V extract, active-token stitch)."""
    import nki
    from nkilib.experimental.transformer.attention_block_tkg import (
        attention_block_tkg as stock,
    )

    lnc, nblk, B, pos = _CASES[case]
    if mode == "ext":
        pos = [min(p, nblk * BLOCK - 2) for p in pos]
    c = _make_case(B, nblk, pos, seed=13, mode=mode)
    res, kw = _run(c, mode, lnc, update_cache=False)
    kw = dict(kw, K_cache=c["K_cache"].copy(), V_cache=c["V_cache"].copy())
    ref = nki.simulate(stock)[lnc](**kw)
    for got, exp in zip(res, ref):
        np.testing.assert_array_equal(_f32(got), _f32(np.asarray(exp)))


def test_lnc2_small_batch_1152_frame_is_rejected():
    """Known limit (stock nkilib 2.34 too, not the patches): at LNC2 a small batch is s_prior-sharded across the two cores, and the 1152-token
    SWA frame (36 x 32) splits into 576 per core, which is not a multiple of 128. The kernel rejects it, so the
    caller must use a 1280-token frame (or LNC1) for those batch sizes. B=16 batch-shards and is fine."""
    lnc, nblk, B, pos = 2, 36, 3, [1100, 40, 700]
    c = _make_case(B, nblk, pos, seed=1, mode="pos")
    with pytest.raises(
        AssertionError, match="Sharded s_prior must be divisible by p_max"
    ):
        _run(c, "pos", lnc, update_cache=False)
