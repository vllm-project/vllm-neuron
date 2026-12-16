# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests of the Llama 3-backed Phi-3 implementation (``src/llama3_backed.py``).

They check, against plain-torch references and HuggingFace's Phi-3 RoPE:

* the partial-rotary row permutation + ``Phi3RotaryEmbedding`` give the same
  per-head q.k as HF (Phi-4-mini: 96 of 128 dims, LongRoPE short and long);
* KV-head replication factors for the Phi-4 / Phi-4-mini shapes;
* the shared-boundary KV layout (``PHI3_SHARED_KV=1``) gives the same
  attention output as plain GQA, summed over the TP ranks;
* the checkpoint wrapper splits fused ``qkv_proj`` / ``gate_up_proj`` rows into
  the Llama 3 names.

Run: ``VLLM_NEURON_CPU_MODE=1 pytest contrib/models/phi3/test/unit/test_phi3_llama3_backed_cpu.py -v``
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    name = "contrib_phi3_local_src"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "_local_src.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


model = _load_local_src().load("llama3_backed")
native = _load_local_src().load("model")

PHI4_MINI = dict(
    hidden_size=3072,
    num_attention_heads=24,
    num_key_value_heads=8,
    intermediate_size=8192,
    max_position_embeddings=131072,
    original_max_position_embeddings=4096,
    partial_rotary_factor=0.75,
    rope_theta=10000.0,
    rope_scaling={
        "type": "longrope",
        # 48 factors (rotary_dim 96 / 2); values from the Phi-4-mini range.
        "short_factor": [1.0 + 0.05 * i for i in range(48)],
        "long_factor": [1.0 + 0.5 * i for i in range(48)],
    },
)


@pytest.mark.parametrize(
    ("heads", "kv", "tp", "expected"),
    [(40, 10, 4, 2), (40, 10, 2, 1), (24, 8, 4, 1), (24, 8, 2, 1), (24, 8, 8, 1)],
    ids=["phi4-tp4", "phi4-tp2", "mini-tp4", "mini-tp2", "mini-tp8"],
)
def test_kv_replication(heads, kv, tp, expected):
    assert model._kv_replication(heads, kv, tp) == expected


def test_shared_kv_layout_phi4_tp4():
    q_map, kv_map = model._shared_kv_layout(40, 10, 4)
    assert kv_map == [0, 1, 2, 2, 3, 4, 5, 6, 7, 7, 8, 9]
    assert len(q_map) == 48
    assert sorted(h for h in q_map if h >= 0) == list(range(40))
    # No saving when KV heads already divide TP.
    assert model._shared_kv_layout(24, 8, 4) is None


def test_shared_kv_layout_matches_gqa():
    torch.manual_seed(0)
    nq, nkv, d, h, t, tp = 40, 10, 16, 64, 7, 4
    g = nq // nkv
    x = torch.randn(t, h, dtype=torch.float64)
    wq, wk, wv = (torch.randn(n * d, h, dtype=torch.float64) / h**0.5 for n in (nq, nkv, nkv))
    wo = torch.randn(h, nq * d, dtype=torch.float64) / (nq * d) ** 0.5
    mask = torch.full((t, t), float("-inf"), dtype=torch.float64).triu(1)

    def attn(q, k, v, grp):
        k, v = k.repeat_interleave(grp, 0), v.repeat_interleave(grp, 0)
        return torch.softmax(q @ k.transpose(1, 2) / d**0.5 + mask, -1) @ v

    def heads_of(w, n):
        return (x @ w.T).view(t, n, d).transpose(0, 1)

    ref = attn(heads_of(wq, nq), heads_of(wk, nkv), heads_of(wv, nkv), g)
    ref = ref.transpose(0, 1).reshape(t, -1) @ wo.T

    q_map, kv_map = model._shared_kv_layout(nq, nkv, tp)
    nq_r, nkv_r = len(q_map) // tp, len(kv_map) // tp

    def rows(w, hm, zero):
        out = w.view(-1, d, h)[torch.tensor([max(i, 0) for i in hm])].clone()
        if zero:
            out[torch.tensor([i < 0 for i in hm])] = 0
        return out.reshape(-1, h)

    wq2, wk2, wv2 = rows(wq, q_map, True), rows(wk, kv_map, False), rows(wv, kv_map, False)
    wo2 = torch.zeros(h, len(q_map) * d, dtype=torch.float64)
    for s, q in enumerate(q_map):
        if q >= 0:
            wo2[:, s * d : (s + 1) * d] = wo[:, q * d : (q + 1) * d]
    out = 0
    for r in range(tp):
        def sl(w, n):
            return w[r * n * d : (r + 1) * n * d]

        o = attn(heads_of(sl(wq2, nq_r), nq_r), heads_of(sl(wk2, nkv_r), nkv_r),
                 heads_of(sl(wv2, nkv_r), nkv_r), nq_r // nkv_r)
        out = out + o.transpose(0, 1).reshape(t, -1) @ wo2[:, r * nq_r * d : (r + 1) * nq_r * d].T
    assert (out - ref).abs().max().item() < 1e-10


@pytest.mark.parametrize("use_long", [False, True], ids=["short", "long"])
def test_partial_longrope_matches_hf(use_long):
    from transformers import Phi3Config
    from transformers.models.phi3.modeling_phi3 import (
        Phi3RotaryEmbedding as HFRotary,
        apply_rotary_pos_emb,
    )

    torch.manual_seed(0)
    hf = Phi3Config(**PHI4_MINI)
    d = hf.hidden_size // hf.num_attention_heads
    info = model._rope_info(hf)
    rot_dim = int(d * info["partial_rotary_factor"])
    t = 6000 if use_long else 2000  # HF uses long factors past 4096
    pos = torch.arange(t)
    hr = HFRotary(hf)
    cos, sin = hr(torch.zeros(1, t, d), pos[None])
    q = torch.randn(1, 2, t, d, dtype=torch.float64)
    k = torch.randn(1, 2, t, d, dtype=torch.float64)
    qh, kh = apply_rotary_pos_emb(q, k, cos.double(), sin.double())
    ref = qh @ kh.transpose(-1, -2)

    perm = model._rotary_row_perm(d, rot_dim)
    ours = model.Phi3RotaryEmbedding(d, info, use_long)
    c2, s2 = ours(pos, "cpu", torch.float64)

    def rotate(x):
        x = x[..., perm]
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        return x * c2 + torch.cat((-x2, x1), -1) * s2

    out = rotate(q) @ rotate(k).transpose(-1, -2)
    err = (out - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-5, err


def test_checkpoint_splits_fused_rows():
    d, nh, nkv, inter, h = 4, 4, 2, 6, 8
    qkv = torch.arange((nh + 2 * nkv) * d * h, dtype=torch.float32).view(-1, h)
    gate_up = torch.arange(2 * inter * h, dtype=torch.float32).view(-1, h)

    class _Fake(model._Phi3Checkpoint):
        layout = {"head_dim": d, "num_heads": nh, "num_kv_heads": nkv, "kv_rep": 1,
                  "intermediate_size": inter, "row_perm": None}

        def __init__(self):
            self._tensor_name_to_file = model._VirtualIndex(self)
            dict.__setitem__(self._tensor_name_to_file, "l.self_attn.qkv_proj.weight", "f")
            dict.__setitem__(self._tensor_name_to_file, "l.mlp.gate_up_proj.weight", "f")
            self._src = {"l.self_attn.qkv_proj.weight": qkv, "l.mlp.gate_up_proj.weight": gate_up}

    def _base_get_slice(self, name):
        return model._TensorSlice(self._src[name])

    orig = model.SafetensorsCheckpoint._get_slice
    model.SafetensorsCheckpoint._get_slice = _base_get_slice
    try:
        ck = _Fake()
        assert "l.self_attn.k_proj.weight" in ck._tensor_name_to_file
        q = ck._get_slice("l.self_attn.q_proj.weight")[:]
        k = ck._get_slice("l.self_attn.k_proj.weight")[:]
        v = ck._get_slice("l.self_attn.v_proj.weight")[:]
        g = ck._get_slice("l.mlp.gate_proj.weight")[:]
        u = ck._get_slice("l.mlp.up_proj.weight")[:]
    finally:
        model.SafetensorsCheckpoint._get_slice = orig
    assert torch.equal(torch.cat([q, k, v]), qkv)
    assert torch.equal(torch.cat([g, u]), gate_up)


@pytest.mark.parametrize("mml", [8192, 16384, 65536, 131072])
def test_longrope_blend_scales_long_factors(monkeypatch, mml):
    from transformers import Phi3Config

    hf = Phi3Config(**PHI4_MINI)
    info = model._rope_info(hf)
    monkeypatch.delenv("PHI3_LONGROPE_SCALE_TO_MAX_MODEL_LEN", raising=False)
    assert model._longrope_blend(info, mml) == 1.0
    monkeypatch.setenv("PHI3_LONGROPE_SCALE_TO_MAX_MODEL_LEN", "1")
    a = model._longrope_blend(info, mml)
    assert a == pytest.approx((mml / 4096 - 1) / (131072 / 4096 - 1))
    d = hf.hidden_size // hf.num_attention_heads
    blended = model.Phi3RotaryEmbedding(d, info, True, a)
    ref_info = dict(info, long_factor=[1 + a * (f - 1) for f in info["long_factor"]])
    ref = model.Phi3RotaryEmbedding(d, ref_info, True, 1.0)
    assert blended.inv_freq_list == pytest.approx(ref.inv_freq_list)


def test_native_longrope_blend_is_opt_in(monkeypatch):
    from transformers import Phi3Config as HFPhi3Config

    hf = HFPhi3Config(**PHI4_MINI)
    cfg = native.Phi3Config.from_configs(hf, None)
    monkeypatch.delenv("PHI3_LONGROPE_SCALE_TO_MAX_MODEL_LEN", raising=False)
    assert native._longrope_blend(cfg) == 1.0


def test_fp8_kv_rejected_for_phi4_hidden_size():
    """SDK 2.34: an FP8 KV cache is rejected for Phi-4's hidden size, accepted for Phi-4-mini's."""
    factory = _load_local_src().load("factory")

    class _NC:
        fp8_packed_kv = True

    phi4 = type("C", (), {"hidden_size": 5120})()
    mini = type("C", (), {"hidden_size": 3072})()
    with pytest.raises(ValueError, match="FP8 KV cache is not supported"):
        factory._check_fp8_kv_supported(phi4, _NC())
    factory._check_fp8_kv_supported(mini, _NC())
    factory._check_fp8_kv_supported(phi4, None)
