# SPDX-License-Identifier: Apache-2.0
"""Global-layer DCP / K-only layout helpers (``src/global_dcp.py``), pure torch.

- ownership and row math vs a brute-force page model, pads and page boundaries included, every rank;
- the rows every rank writes partition the sequence (each token stored exactly once);
- K-only exactness: ``derive_k(v_norm(x))`` == ``rope(k_norm(x))`` bitwise in bf16 (the model's own norm / RoPE ops);
- LSE merge of D emulated ranks == full attention (float32), and a negative control (no merge weights);
- prior de-interleave == sequence order;
- the declared head_size gives the page size the layout needs (vLLM page unification arithmetic).
"""

import importlib.util
import pathlib
import sys

import pytest
import torch

_SRC = pathlib.Path(__file__).resolve().parents[2] / "src"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_g4_{name}", _SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


GD = _load("global_dcp")
TO = _load("torch_ops")


@pytest.mark.parametrize(
    "dcp,konly", [(1, True), (2, False), (2, True), (4, True), (8, False)]
)
def test_row_math_brute_force(dcp, konly):
    bs_g, n_blocks = 32 * dcp * (2 if konly else 1), 5
    rpp = bs_g // dcp
    rows_per_plane = rpp // 2 if konly else rpp
    table = torch.tensor([3, 1, 4, 2])  # sequence page j -> pool block
    n_tok = 4 * bs_g - 7
    pos = torch.arange(n_tok)
    slots = table[pos // bs_g] * bs_g + pos % bs_g
    slots = torch.cat([slots, torch.tensor([-1, -1])])  # pads
    owners = {}
    for r in range(dcp):
        rows = GD.write_row_index(slots, bs_g, rpp, torch.tensor([r]), n_blocks, konly)
        oob = 2 * n_blocks * rows_per_plane
        assert (rows[-2:] == oob).all()
        for t in range(n_tok):
            off = int(pos[t]) % bs_g
            mine = off // rpp == r
            if not mine:
                assert int(rows[t]) == oob
                continue
            owners[t] = owners.get(t, 0) + 1
            lr = off % rpp
            blk = int(table[int(pos[t]) // bs_g])
            if konly:
                want = (
                    (lr // rows_per_plane) * n_blocks * rows_per_plane
                    + blk * rows_per_plane
                    + lr % rows_per_plane
                )
            else:
                want = blk * rpp + lr
            assert int(rows[t]) == want
            assert 0 <= want < oob
    assert sorted(owners) == list(range(n_tok)) and set(owners.values()) == {1}


@pytest.mark.parametrize("dcp,konly", [(2, False), (2, True), (4, True)])
def test_write_gather_roundtrip(dcp, konly):
    """Rows written per rank, gathered per rank through pages_to_rows, land at local_positions."""
    d, n_blocks = 8, 6
    bs_g = 4 * dcp * (2 if konly else 1)
    rpp = bs_g // dcp
    rows_per_plane = rpp // 2 if konly else rpp
    table = torch.tensor([5, 2, 3])
    n_tok = 3 * bs_g - 3
    pos = torch.arange(n_tok)
    slots = table[pos // bs_g] * bs_g + pos % bs_g
    x = torch.randn(n_tok, d)
    for r in range(dcp):
        flat = torch.full((2 * n_blocks * rows_per_plane * d,), 99.0)
        rank = torch.tensor([r])
        rows = GD.write_row_index(slots, bs_g, rpp, rank, n_blocks, konly)
        view = flat.view(-1, d)
        keep = rows < view.shape[0]
        if konly:
            view.index_copy_(0, rows[keep], x[keep])
        else:
            rr = torch.cat([rows[keep], rows[keep] + n_blocks * rows_per_plane])
            view.index_copy_(0, rr, torch.cat([x[keep], -x[keep]]))
        planes = flat.view(2, n_blocks, 1, rows_per_plane, d)
        kb, vb = planes[0][table], planes[1][table]
        k, v = GD.pages_to_rows(kb, vb, konly)
        k, v = k.reshape(-1, d), v.reshape(-1, d)
        lpos = GD.local_positions(table.shape[0], bs_g, rpp, rank)
        for i, p in enumerate(lpos.tolist()):
            if p < n_tok:
                assert torch.equal(k[i], x[p])
                assert torch.equal(v[i], x[p] if konly else -x[p])


def _layer(head_dim=512, seed=0):
    torch.manual_seed(seed)
    k_norm = TO.Gemma4RMSNorm(head_dim, 1e-6, torch.bfloat16)
    with torch.no_grad():
        k_norm.weight.copy_((1.0 + 0.3 * torch.randn(head_dim)).to(torch.bfloat16))
    v_norm = TO.Gemma4VNorm(head_dim, 1e-6)
    rope = TO.Gemma4RotaryEmbedding(head_dim, 1e6, 0.25)
    return k_norm, v_norm, rope


def test_konly_derived_k_is_bitwise():
    k_norm, v_norm, rope = _layer()
    pos = torch.tensor([0, 1, 7, 1023, 4095, 65000])
    raw = (3.0 * torch.randn(1, pos.shape[0], 512)).to(torch.bfloat16)
    cos, sin = rope(pos, device=raw.device, dtype=torch.bfloat16)
    k_ref = TO._apply_rotary_emb(k_norm(raw), cos.unsqueeze(0), sin.unsqueeze(0))
    v = v_norm(raw)
    c2, s2 = GD.rope_cos_sin(pos, 1e6, 512, rope.rope_angles, 1.0, torch.bfloat16)
    k = GD.derive_k(v, k_norm.weight, c2, s2, rope.rope_angles)
    assert torch.equal(k, k_ref)
    # negative control: derived without the weight differs
    assert not torch.equal(
        GD.derive_k(v, torch.ones_like(k_norm.weight), c2, s2, rope.rope_angles), k_ref
    )


def _full_attention(q, k, v, keep, scaling):
    H, T, d = q.shape
    B, L, _ = k.shape
    S = T // B
    out = torch.zeros(H, T, d)
    for b in range(B):
        for s in range(S):
            t = b * S + s
            sc = (q[:, t].float() @ k[b].float().T) * scaling
            sc = sc.masked_fill(~keep[b, s].view(1, L), float("-inf"))
            out[:, t] = torch.softmax(sc, -1) @ v[b].float()
    return out


@pytest.mark.parametrize("dcp", [1, 2, 4])
def test_lse_merge_equals_full_attention(dcp):
    torch.manual_seed(dcp)
    H, B, S, L, d = 4, 3, 2, 24, 16  # L divisible by dcp * rpp layout below
    rpp, n_cols = 3, L // (3 * dcp)
    bs_g = rpp * dcp
    q = torch.randn(H, B * S, d)
    k = torch.randn(B, L, d) * 2
    v = torch.randn(B, L, d)
    ctx = torch.tensor([[5, 6], [L - 2, L - 1], [0, 1]])  # query positions per (b, s)
    keep_full = torch.arange(L).view(1, 1, L) <= ctx.view(B, S, 1)
    ref = _full_attention(q, k, v, keep_full, 1.0)
    outs, lses = [], []
    for r in range(dcp):
        lpos = GD.local_positions(n_cols, bs_g, rpp, torch.tensor([r]))
        keep = lpos.view(1, 1, -1) <= ctx.view(B, S, 1)
        o, lse = GD.partial_attention(q, k[:, lpos], v[:, lpos], keep, 1.0)
        outs.append(o)
        lses.append(lse)
    lse_all = torch.stack(lses)
    merged = sum(
        o * GD.merge_scale(lse, lse_all).unsqueeze(-1) for o, lse in zip(outs, lses)
    )
    torch.testing.assert_close(merged, ref, rtol=1e-5, atol=1e-5)
    if dcp > 1:  # negative control: plain sum / mean of partials is wrong
        assert (sum(outs) / dcp - ref).abs().max() > 1e-2


def test_interleave_prior():
    dcp, n_cols, rpp, d = 4, 3, 2, 5
    seq = torch.randn(n_cols * dcp * rpp, d)
    per_rank = [
        seq[GD.local_positions(n_cols, dcp * rpp, rpp, torch.tensor([r]))]
        for r in range(dcp)
    ]
    assert torch.equal(GD.interleave_prior(torch.cat(per_rank), dcp, n_cols, rpp), seq)


@pytest.mark.parametrize(
    "tp,dcp,konly,want_block",
    [
        (8, 2, False, 64),
        (8, 2, True, 128),
        (16, 4, False, 64),
        (16, 4, True, 128),
        (32, 8, True, 256),
        (4, 1, True, 128),
    ],
)
def test_declared_head_size_page_math(tp, dcp, konly, want_block):
    """31B: sliding page = 32 tokens x 2 planes x (16 / TP heads) x 256 x 2 B; the global layer's declared page must
    divide it, and the unified block (``32 * ratio``) gives each rank rpp rows of 512 in both planes."""
    swa_page = 32 * 2 * max(1, 16 // tp) * 256 * 2
    hs = GD.declared_head_size(512, dcp, konly)
    glob_page = 32 * 2 * 1 * hs * 2
    assert swa_page % glob_page == 0
    bs_g = 32 * swa_page // glob_page
    assert bs_g == want_block
    kv_dims, bsg, rpp = GD.logical_kv_dims((10, 1, bs_g, hs), 512, dcp, konly)
    assert bsg == bs_g and rpp * dcp == bs_g
    assert (
        kv_dims[2] * 512 * 2 * 2 == swa_page
    )  # both planes of rows_per_plane x 512 bf16 fill the page


def test_flags():
    assert (
        GD.parse_dcp_flag("0") == 0
        and GD.parse_dcp_flag("auto") == "auto"
        and GD.parse_dcp_flag("4") == 4
    )
    assert GD.parse_dcp_flag("1") == 0
    with pytest.raises(ValueError):
        GD.parse_dcp_flag("x")
    assert GD.parse_konly_flag("1") and not GD.parse_konly_flag("0")
    assert GD.resolve_layout(
        "auto", True, eligible=True, k_eq_v=True, num_kv_replicas=4
    ) == (4, True)
    assert GD.resolve_layout(
        "auto", True, eligible=False, k_eq_v=True, num_kv_replicas=4
    ) == (1, False)
    assert GD.resolve_layout(
        2, False, eligible=True, k_eq_v=True, num_kv_replicas=4
    ) == (2, False)
    assert GD.resolve_layout(
        0, True, eligible=True, k_eq_v=False, num_kv_replicas=4
    ) == (1, False)
    with pytest.raises(ValueError):
        GD.resolve_layout(3, False, eligible=True, k_eq_v=True, num_kv_replicas=4)


def test_prefill_prior_torch_matches_full():
    torch.manual_seed(3)
    nkv, groups, P, T, d = 1, 4, 12, 6, 8
    q = torch.randn(nkv * groups, T, d)
    kp, vp = torch.randn(nkv, P, d), torch.randn(nkv, P, d)
    k, v = torch.randn(nkv, T, d), torch.randn(nkv, T, d)
    used = torch.tensor([9])
    out = GD.prefill_attention_prior_torch(q, k, v, kp, vp, used, groups, 1.0)
    kk = torch.cat([kp[:, :9], k], 1)
    vv = torch.cat([vp[:, :9], v], 1)
    keep = torch.ones(T, 9 + T, dtype=torch.bool)
    keep[:, 9:] = torch.tril(torch.ones(T, T, dtype=torch.bool))
    sc = (q @ kk.repeat_interleave(groups, 0).transpose(1, 2)).masked_fill(
        ~keep, float("-inf")
    )
    ref = torch.softmax(sc, -1) @ vv.repeat_interleave(groups, 0)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_konly_fold_matches_explicit_k():
    """partial_attention_konly (weight folded into Q, only RoPE dims of K built) == partial_attention on derive_k."""
    k_norm, v_norm, rope = _layer(head_dim=128, seed=5)
    H, B, S, L = 4, 2, 2, 40
    torch.manual_seed(5)
    q = torch.randn(H, B * S, 128).to(torch.bfloat16)
    x = v_norm((3.0 * torch.randn(B, L, 128)).to(torch.bfloat16))
    pos = torch.arange(L) * 37
    c, s = GD.rope_cos_sin(pos, 1e6, 128, rope.rope_angles, 1.0, torch.bfloat16)
    keep = torch.rand(B, S, L) > 0.2
    k = GD.derive_k(x, k_norm.weight, c, s, rope.rope_angles)
    ref_o, ref_l = GD.partial_attention(q, k, x, keep, 1.0)
    o, lse = GD.partial_attention_konly(
        q, x, k_norm.weight, c, s, rope.rope_angles, keep, 1.0
    )
    # only difference: bf16 rounding of w * x on the NoPE dims (folded in float32 instead)
    torch.testing.assert_close(o, ref_o, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(lse, ref_l, rtol=1e-2, atol=5e-2)
    # float32 inputs: identical up to fp32 rounding
    xf, qf, wf = x.float(), q.float(), k_norm.weight.float()
    cf, sf = c.float(), s.float()
    o32, l32 = GD.partial_attention_konly(
        qf, xf, wf, cf, sf, rope.rope_angles, keep, 1.0
    )
    r32, rl32 = GD.partial_attention(
        qf, GD.derive_k(xf, wf, cf, sf, rope.rope_angles), xf, keep, 1.0
    )
    torch.testing.assert_close(o32, r32, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(l32, rl32, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("n_blocks", [1, 7, 64])
def test_gather_block_ids_spread(n_blocks):
    """GEMMA4_GATHER_SPREAD: allocated entries unchanged, unallocated ones in range and (where possible) distinct."""
    torch.manual_seed(5)
    B, nb = 4, 12
    table = torch.randint(0, n_blocks, (B, nb), dtype=torch.int32)
    live = torch.tensor([12, 3, 0, 7]).view(B, 1)
    table = torch.where(
        torch.arange(nb).view(1, nb) < live, table, torch.full_like(table, -1)
    )
    off = GD.gather_block_ids(table, n_blocks, False)
    on = GD.gather_block_ids(table, n_blocks, True)
    flat = table.reshape(-1)
    alloc = flat >= 0
    assert on.dtype == flat.dtype and on.shape == flat.shape
    assert torch.equal(on[alloc], flat[alloc]) and torch.equal(off[alloc], flat[alloc])
    assert (off[~alloc] == 0).all()
    assert int(on.min()) >= 0 and int(on.max()) < n_blocks
    # every run of unallocated entries of one row reads min(len, n_blocks) distinct blocks
    for b in range(B):
        r = on.view(B, nb)[b][table[b] < 0]
        assert len(set(r.tolist())) == min(r.numel(), n_blocks)
