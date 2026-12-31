# SPDX-License-Identifier: Apache-2.0
"""The NKI decode kernels in the NKI CPU simulator (``nki.simulate``) against ``ops.py``, at TP8 per-rank shapes.

Needs the ``nki`` package (Neuron images); skipped elsewhere. The model runs one rank per physical core (LNC 1);
the simulator follows ``NEURON_LOGICAL_NC_CONFIG``, which is set before ``nki`` loads (at LNC 2 a kernel runs on two
shards, and the grouped prefill MoE's scatter-add would add its output twice).
"""

import os

os.environ["NEURON_LOGICAL_NC_CONFIG"] = "1"

import pytest  # noqa: E402
import torch  # noqa: E402

nki = pytest.importorskip("nki")

from inkling2_neuron import ops  # noqa: E402
from inkling2_neuron.kernels import attn_decode as K4  # noqa: E402
from inkling2_neuron.kernels import moe_decode_hw as K2  # noqa: E402

H, I, E, K = 2304, 144, 16, 8


def _moe_inputs(T, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(T, H, generator=g) * 0.5).bfloat16()
    gate_up = (torch.randn(E, H, 2 * I, generator=g) * 0.03).bfloat16()
    down = (torch.randn(E, I, H, generator=g) * 0.03).bfloat16()
    idx = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
    w = torch.rand(T, K, generator=g)
    return x, idx, w, gate_up, down


@pytest.mark.parametrize("T", [1, 2])
def test_moe_decode_hw_matches_gather(T):
    x, idx, w, gate_up, down = _moe_inputs(T)
    ref = ops.moe_gather(x, idx, w, gate_up, down, 4.0, 25.0)
    out = torch.as_tensor(nki.simulate(K2.inkling2_moe_decode_hw)(
        x, idx.reshape(1, -1).to(torch.int32), w.reshape(1, -1).float(), gate_up, down)).float()
    # the kernel rounds the routing-weighted activation to bf16 before the down projection
    assert (out - ref).abs().max() <= 1e-2 * ref.abs().max()


@pytest.mark.parametrize("T", [1, 2])
def test_moe_decode_hw_fp8_matches_gather(T):
    """fp8 experts: the kernel DMAs the e4m3 codes and applies the gate/up (per output column) and down (per input
    row) scales to its results; the torch MoE does the same algebra on the same codes."""
    from inkling2_neuron import weights as W
    x, idx, w, gate_up, down = _moe_inputs(T, seed=2)
    gc, gs = W.to_fp8_e4m3(gate_up, "out")
    dc, ds = W.to_fp8_e4m3(down, "in")
    ref = ops.moe_gather(x, idx, w, gc, dc, 4.0, 25.0, gu_scale=gs, dn_scale=ds)
    out = torch.as_tensor(nki.simulate(K2.inkling2_moe_decode_hw)(
        x, idx.reshape(1, -1).to(torch.int32), w.reshape(1, -1).float(), gc, dc, gs, ds)).float()
    assert (out - ref).abs().max() <= 1e-2 * ref.abs().max()
    # and close to the bf16 experts it was quantized from
    bf = ops.moe_gather(x, idx, w, gate_up, down, 4.0, 25.0)
    cos = torch.nn.functional.cosine_similarity(out.reshape(1, -1), bf.reshape(1, -1)).item()
    assert cos > 0.995, cos


def test_moe_decode_hw_all_padding_is_zero():
    """Warmup decodes rows that are all padding: every expert load is skipped and the output must stay finite (it
    reaches the null block's caches)."""
    x, idx, w, gate_up, down = _moe_inputs(2, seed=4)
    pad = torch.full_like(idx, E)
    out = torch.as_tensor(nki.simulate(K2.inkling2_moe_decode_hw)(
        x, pad.reshape(1, -1).to(torch.int32), torch.zeros(1, 2 * K), gate_up, down)).float()
    assert torch.equal(out, torch.zeros_like(out))


def test_moe_decode_hw_skips_padding_rows():
    x, idx, w, gate_up, down = _moe_inputs(2, seed=1)
    ref = ops.moe_gather(x, idx, w, gate_up, down, 4.0, 25.0)
    pad = idx.clone()
    pad[1] = E                                      # a padding row: every expert id out of range
    out = torch.as_tensor(nki.simulate(K2.inkling2_moe_decode_hw)(
        x, pad.reshape(1, -1).to(torch.int32), w.reshape(1, -1).float(), gate_up, down)).float()
    assert (out[0] - ref[0]).abs().max() <= 1e-2 * ref[0].abs().max()
    assert torch.isfinite(out[1]).all()


@pytest.mark.parametrize("T", [1, 2])
@pytest.mark.parametrize("fp8", [False, True])
def test_moe_decode_ws_matches_gather(T, fp8):
    """The weight-stationary kernel against the torch MoE and the token-stationary kernel, with one padding expert
    id (= E: its loads are skipped and its routing weight is 0)."""
    from inkling2_neuron import weights as W
    x, idx, w, gate_up, down = _moe_inputs(T, seed=5)
    idx = idx.clone()
    w = w.clone()
    idx[0, K - 1] = E
    w[0, K - 1] = 0.0
    args = (x, idx.reshape(1, -1).to(torch.int32), w.reshape(1, -1).float())
    if fp8:
        gc, gs = W.to_fp8_e4m3(gate_up, "out")
        dc, ds = W.to_fp8_e4m3(down, "in")
        wts, scl = (gc, dc), (gs, ds)
    else:
        wts, scl = (gate_up, down), ()
    ref_idx = idx.clamp(max=E - 1)                 # the padding slot has w = 0: any expert gives the same sum
    ref = ops.moe_gather(x, ref_idx, w, *wts, 4.0, 25.0, **(dict(gu_scale=scl[0], dn_scale=scl[1]) if fp8 else {}))
    out = torch.as_tensor(nki.simulate(K2.inkling2_moe_decode_ws)(*args, *wts, *scl)).float()
    assert torch.isfinite(out).all()
    assert (out - ref).abs().max() <= 1e-2 * ref.abs().max()
    old = torch.as_tensor(nki.simulate(K2.inkling2_moe_decode_hw)(*args, *wts, *scl)).float()
    assert (out - old).abs().max() <= 1e-2 * old.abs().max()


@pytest.mark.parametrize("fp8", [False, True])
def test_moe_decode_ws_all_padding_is_zero(fp8):
    from inkling2_neuron import weights as W
    x, idx, w, gate_up, down = _moe_inputs(2, seed=4)
    pad = torch.full_like(idx, E)
    if fp8:
        gc, gs = W.to_fp8_e4m3(gate_up, "out")
        dc, ds = W.to_fp8_e4m3(down, "in")
        extra = (gc, dc, gs, ds)
    else:
        extra = (gate_up, down)
    out = torch.as_tensor(nki.simulate(K2.inkling2_moe_decode_ws)(
        x, pad.reshape(1, -1).to(torch.int32), torch.zeros(1, 2 * K), *extra)).float()
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.parametrize("L,window,q_pos,kv0", [(1280, 1024, [3000, 1100], [2048, 256]),
                                                (1280, 1024, [5, 700], [0, 0]),
                                                (2048, None, [2047, 900], [0, 0])])
def test_attn_decode_matches_core(L, window, q_pos, kv0):
    g = torch.Generator().manual_seed(2)
    B, hq, d, ext = 2, 3, 128, 1024
    q = (torch.randn(B, hq, d, generator=g) * 0.3).bfloat16()
    k = (torch.randn(B, L, d, generator=g) * 0.3).bfloat16()
    v = torch.randn(B, L, d, generator=g).bfloat16()
    rel = torch.randn(B, hq, ext, generator=g).bfloat16()
    sink = torch.randn(B, hq, generator=g)
    qp, ks = torch.tensor(q_pos), torch.tensor(kv0)
    kv_pos = ks.view(-1, 1) + torch.arange(L).view(1, -1)
    ref = ops.attention_core(q.unsqueeze(2), k.unsqueeze(1), v.unsqueeze(1), rel.unsqueeze(2), sink.unsqueeze(-1),
                             qp.view(-1, 1), kv_pos, window, ext).squeeze(2).float()
    relp, start, bounds = K4.prepare(rel, qp, ks, L, window)
    out = torch.as_tensor(nki.simulate(K4.inkling2_attn_decode)(q, k, v, relp, start, bounds, sink.float())).float()
    assert (out - ref).abs().max() <= 1e-2 * ref.abs().max()


def _relfold_case(B, L, window, q_pos, kv0, seed, pad=None):
    g = torch.Generator().manual_seed(seed)
    hq, d, d_rel, ext = 3, 128, 16, 1024
    q = (torch.randn(B, hq, d, generator=g) * 0.3).bfloat16()
    k = (torch.randn(B, L, d, generator=g) * 0.3).bfloat16()
    v = torch.randn(B, L, d, generator=g).bfloat16()
    r = (torch.randn(B, hq, d_rel, generator=g) * 0.5).bfloat16()
    r_proj = (torch.randn(d_rel, ext, generator=g) * 0.5).bfloat16()
    sink = torch.randn(B, hq, generator=g)
    qp, ks = torch.tensor(q_pos), torch.tensor(kv0)
    kv_pos = ks.view(-1, 1) + torch.arange(L).view(1, -1)
    rel = r @ r_proj                                                  # [B, hq, E] bf16, as ops.attention
    ref = ops.attention_core(q.unsqueeze(2), k.unsqueeze(1), v.unsqueeze(1), rel.unsqueeze(2), sink.unsqueeze(-1),
                             qp.view(-1, 1), kv_pos, window, ext).squeeze(2).float()
    # the fp32 bias (no bf16 rounding of r @ r_proj): what the folded kernel computes
    ref32 = ops.attention_core(q.unsqueeze(2), k.unsqueeze(1), v.unsqueeze(1),
                               (r.float() @ r_proj.float()).unsqueeze(2), sink.unsqueeze(-1), qp.view(-1, 1), kv_pos,
                               window, ext).squeeze(2).float()
    pad = L if pad is None else pad
    rtab = K4.rel_table(r_proj, pad)
    start, bounds = K4.prepare_fold(qp, ks, L, window, ext, pad)
    out = torch.as_tensor(nki.simulate(K4.inkling2_attn_decode_relfold)(
        q, k, v, r, rtab, start, bounds.contiguous(), sink.float())).float()
    # the table kernel on the same inputs (the path this one replaces)
    relp, st0, b0 = K4.prepare(rel, qp, ks, L, window)
    old = torch.as_tensor(nki.simulate(K4.inkling2_attn_decode)(q, k, v, relp, st0, b0, sink.float())).float()
    return out, ref, ref32, old


# q positions near 0, near the extent (1024) and past it; windowed (sliding) and full layers
@pytest.mark.parametrize("B,L,window,q_pos,kv0", [
    (1, 256, None, [3], [0]),
    (1, 256, 1024, [250], [0]),
    (2, 1024, None, [1023, 5], [0, 0]),
    (2, 1024, 1024, [1030, 1500], [256, 512]),
    (4, 1024, None, [0, 1, 700, 1023], [0, 0, 0, 0]),
    (1, 2048, None, [2047], [0]),
    (2, 2048, None, [1100, 2000], [0, 0]),
    (4, 2048, 1024, [1024, 3000, 1500, 2047], [0, 1024, 256, 0]),
    (4, 2048, None, [1022, 1023, 1024, 1025], [0, 0, 0, 0]),
])
def test_attn_decode_relfold_matches_core(B, L, window, q_pos, kv0):
    out, ref, ref32, old = _relfold_case(B, L, window, q_pos, kv0, seed=7 + B + L)
    d, rr = _err(out, ref)
    d32, r32 = _err(out, ref32)
    do, ro = _err(old, ref)
    dk = (out - old).abs().max().item()
    print(f"relfold B={B} L={L} win={window} q={q_pos}: vs core {d:.3e} (rel {rr:.3e}); vs fp32-bias core "
          f"{d32:.3e} (rel {r32:.3e}); table kernel vs core {do:.3e} (rel {ro:.3e}); vs table kernel {dk:.3e}")
    # the same bf16 bias as the table kernel: equal to it up to an output rounding, and as close to the core
    assert dk <= 4e-3 * old.abs().max().item()
    assert rr <= max(1.5e-2, 1.1 * ro) and r32 <= 1.5e-2


def test_attn_decode_relfold_wide_pad():
    """A table padded past the context (the model pads by max_model_len): the start clamps, and keys beyond the
    extent or in the far past read zero columns."""
    out, ref, _, old = _relfold_case(2, 1024, None, [5000, 1200], [3900, 0], seed=3, pad=4608)
    d, rr = _err(out, ref)
    _, ro = _err(old, ref)
    dk = (out - old).abs().max().item()
    print(f"relfold wide pad: vs core {d:.3e} (rel {rr:.3e}); table kernel rel {ro:.3e}; vs table kernel {dk:.3e}")
    assert dk <= 4e-3 * old.abs().max().item()
    assert rr <= max(1.5e-2, 1.1 * ro)


def _routing(T, E_, mode, g):
    """``[T, K]`` expert ids: ``random`` (distinct per row), ``skewed`` (every row shares experts 0-3, the other 4
    random), ``distinct`` (no expert in two rows; needs ``T * K <= E_``)."""
    if mode == "distinct":
        return torch.randperm(E_, generator=g)[:T * K].view(T, K)
    rows = []
    for _ in range(T):
        if mode == "skewed":
            rest = torch.randperm(E_ - 4, generator=g)[:K - 4] + 4
            rows.append(torch.cat([torch.arange(4), rest])[torch.randperm(K, generator=g)])
        else:
            rows.append(torch.randperm(E_, generator=g)[:K])
    return torch.stack(rows)


def _err(out, ref):
    d = (out - ref).abs().max().item()
    return d, d / ref.abs().max().item()


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("T,E_,mode", [(1, 16, "random"), (2, 16, "distinct"), (2, 16, "skewed"),
                                       (8, 128, "random"), (8, 128, "skewed"), (8, 64, "distinct"),
                                       (32, 128, "random"), (32, 128, "skewed")])
def test_moe_decode_grouped_matches_dense(T, E_, mode, fp8):
    """The grouped decode MoE (each active expert loaded once, all its rows in one matmul) against the torch MoE."""
    from inkling2_neuron import weights as W
    from inkling2_neuron.kernels import moe_decode_grouped as K6

    g = torch.Generator().manual_seed(5 + T)
    x = (torch.randn(T, H, generator=g) * 0.5).bfloat16()
    gate_up = (torch.randn(E_, H, 2 * I, generator=g) * 0.03).bfloat16()
    down = (torch.randn(E_, I, H, generator=g) * 0.03).bfloat16()
    idx = _routing(T, E_, mode, g)
    w = torch.rand(T, K, generator=g)
    act, cw = K6.tables(idx, w, E_)
    n_act = int((act < E_).sum())
    assert n_act == len(set(idx.reshape(-1).tolist()))
    if fp8:
        gc, gs = W.to_fp8_e4m3(gate_up, "out")
        dc, ds = W.to_fp8_e4m3(down, "in")
        ref = ops.moe_dense(x, idx, w, gc, dc, 4.0, 25.0, group=16, gu_scale=gs, dn_scale=ds)
        out = torch.as_tensor(nki.simulate(K6.inkling2_moe_decode_grouped)(x, act, cw, gc, dc, gs, ds)).float()
    else:
        ref = ops.moe_dense(x, idx, w, gate_up, down, 4.0, 25.0, group=16)
        out = torch.as_tensor(nki.simulate(K6.inkling2_moe_decode_grouped)(x, act, cw, gate_up, down)).float()
    d, r = _err(out, ref)
    print(f"grouped T={T} E={E_} {mode} fp8={fp8} active={n_act}: max|diff| {d:.3e} rel {r:.3e}")
    assert r <= 1e-2


def test_moe_decode_grouped_padding_rows():
    """Padding rows (``valid`` False) contribute nothing and come out zero; an all-padding call is all zeros."""
    from inkling2_neuron.kernels import moe_decode_grouped as K6

    T, E_ = 4, 16
    g = torch.Generator().manual_seed(9)
    x = (torch.randn(T, H, generator=g) * 0.5).bfloat16()
    gate_up = (torch.randn(E_, H, 2 * I, generator=g) * 0.03).bfloat16()
    down = (torch.randn(E_, I, H, generator=g) * 0.03).bfloat16()
    idx = _routing(T, E_, "random", g)
    w = torch.rand(T, K, generator=g)
    valid = torch.tensor([True, False, True, False])
    act, cw = K6.tables(idx, w, E_, valid)
    out = torch.as_tensor(nki.simulate(K6.inkling2_moe_decode_grouped)(x, act, cw, gate_up, down)).float()
    ref = ops.moe_dense(x, idx, w, gate_up, down, 4.0, 25.0, group=16)
    for t in (0, 2):
        assert (out[t] - ref[t]).abs().max() <= 1e-2 * ref[t].abs().max()
    assert torch.equal(out[1], torch.zeros_like(out[1])) and torch.equal(out[3], torch.zeros_like(out[3]))
    act, cw = K6.tables(idx, w, E_, torch.zeros(T, dtype=torch.bool))
    assert bool((act == E_).all())
    out = torch.as_tensor(nki.simulate(K6.inkling2_moe_decode_grouped)(x, act, cw, gate_up, down)).float()
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.parametrize("T,E_", [(64, 16), (256, 128)])
def test_moe_prefill_grouped_matches_dense(T, E_):
    from inkling2_neuron.kernels import moe_prefill_grouped as K5

    g = torch.Generator().manual_seed(3)
    x = (torch.randn(T, H, generator=g) * 0.5).bfloat16()
    gate_up = (torch.randn(E_, H, 2 * I, generator=g) * 0.03).bfloat16()
    down = (torch.randn(E_, I, H, generator=g) * 0.03).bfloat16()
    idx = torch.stack([torch.randperm(E_, generator=g)[:K] for _ in range(T)])
    w = torch.rand(T, K, generator=g)
    ref = ops.moe_dense(x, idx, w, gate_up, down, 4.0, 25.0, group=min(E_, 32))
    tok, wt, nt = K5.tables(idx, w, E_)
    out = torch.as_tensor(nki.simulate(K5.inkling2_moe_prefill)(x, tok, wt, nt, gate_up, down)).float()
    assert (out - ref).abs().max() <= 1e-2 * ref.abs().max()
