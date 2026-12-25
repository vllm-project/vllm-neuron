# SPDX-License-Identifier: Apache-2.0
"""CPU checks of ep_place (no device): table choice, switch values, the load-time self-checks on a small synthetic FP8
checkpoint, and the order with wio_free. Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0."""

import hashlib
import logging
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from qwen4_exp_neuron import ep_place as EP
from qwen4_exp_neuron import layers as L
from qwen4_exp_neuron import model_bf16 as MB
from qwen4_exp_neuron import wio_free as WF

# (L, E, R) -> table md5 (int64 bytes + shape, as ep_place.parse computes it)
SHIPPED = {
    (48, 512, 8): "e417fe3d0e7bd9767affc40f8ca0d4d8",
    (48, 512, 32): "bc020b2a4be07bc85b71798e56204b9d",
    (40, 256, 8): "44aac8ddb71b6d7d8b935cf3e46cf569",
    (40, 256, 32): "b23825aff2e25b73053c87e14fd5e8ac",
}
NL, NE, H, I = 2, 8, 128, 128  # synthetic checkpoint: 2 layers, 8 experts, FP8 block 128
FP8 = torch.float8_e4m3fn


@pytest.fixture(autouse=True)
def _restore():
    yield
    EP.uninstall()


def _cfg(size, rank=0, n_l=NL, n_e=NE):
    return SimpleNamespace(tp=SimpleNamespace(size=size, rank=rank), fp8_block_size=(128, 128),
                           num_hidden_layers=n_l, num_experts=n_e)


def _save(path, **arrays):
    np.savez_compressed(path, **arrays)
    return str(path)


# ── shipped tables and the automatic choice ──────────────────────────────────────────────────────────────────────────
def test_shipped_files_are_the_five_tables():
    names = sorted(f for f in os.listdir(EP.TABLE_DIR) if f.endswith(".npz"))
    assert names == sorted(EP.table_name(*k) for k in SHIPPED)


@pytest.mark.parametrize("key", sorted(SHIPPED))
def test_shipped_table(key):
    path, tkey, t, md5 = EP.shipped(*key)
    with np.load(path, allow_pickle=False) as z:
        assert z.files == [EP.TABLE_KEY] and z[EP.TABLE_KEY].dtype == np.uint8
    assert tkey == EP.TABLE_KEY and t.shape == key[:2] and int(t.max()) + 1 == key[2] and md5 == SHIPPED[key]
    assert EP.permuted_layers(t) > 0


@pytest.mark.parametrize("key", [(48, 512, 16), (40, 256, 16), (48, 512, 4), (40, 256, 4), (47, 512, 32), (48, 256, 8)])
def test_no_shipped_table(key):
    assert EP.shipped(*key) is None


def _auto_calls(monkeypatch, key):
    """Run the automatic loader for one main-model and one MTP prefix; returns (orig calls, placed md5s)."""
    calls, placed = [], []

    def orig(*a):
        calls.append(a[1])
        return {}

    def fake_make_loader(o, t, md5):
        assert o is orig
        assert t.shape == key[:2]

        def fn(*a):
            placed.append(md5)
            return {}
        return fn

    monkeypatch.setattr(EP, "make_loader", fake_make_loader)
    auto = EP.make_auto_loader(orig)
    cfg = _cfg(key[2], n_l=key[0], n_e=key[1])
    for prefix in ("model.layers.0.mlp.experts", "model.layers.1.mlp.experts", "layers.0.mlp.experts"):
        auto("ckpt", prefix, [], {}, cfg, torch.bfloat16)
    return calls, placed


@pytest.mark.parametrize("key", sorted(SHIPPED))
def test_auto_picks_the_table_of_the_model(monkeypatch, caplog, key):
    with caplog.at_level(logging.WARNING, logger=EP.__name__):
        calls, placed = _auto_calls(monkeypatch, key)
    assert placed == [SHIPPED[key]] * 2 and calls == ["layers.0.mlp.experts"]  # MTP prefix: original loader
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 1 and EP.table_name(*key) in msgs[0] and SHIPPED[key] in msgs[0]


def test_auto_without_table_runs_the_original(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger=EP.__name__):
        calls, placed = _auto_calls(monkeypatch, (48, 512, 16))
    assert placed == [] and calls == ["model.layers.0.mlp.experts", "model.layers.1.mlp.experts",
                                      "layers.0.mlp.experts"]
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 1 and msgs[0].startswith("ep_place: no table for L=48 E=512 R=16")


# ── switch values ────────────────────────────────────────────────────────────────────────────────────────────────────
def test_switch_values(tmp_path):
    orig = MB._load_per_expert
    assert EP.install("0") is False and MB._load_per_expert is orig
    for v in ("", "1", " 1 "):
        assert EP.install(v) is True
        assert MB._load_per_expert.__name__ == "_load_per_expert_auto"
        EP.uninstall()
        assert MB._load_per_expert is orig
    t = np.repeat(np.arange(2), NE // 2)[None].repeat(NL, 0)[:, ::-1].copy()
    p = _save(tmp_path / "t.npz", mine=t)
    assert EP.install(f"{p}:mine") is True
    fn = MB._load_per_expert
    assert fn.__name__ == "_load_per_expert_placed" and fn.ep_md5 == EP.parse(f"{p}:mine")[3]
    assert EP.install(f"{p}:mine") is True and MB._load_per_expert is not fn  # re-install wraps the original again
    EP.uninstall()
    assert MB._load_per_expert is orig


def test_install_refuses_a_foreign_loader(monkeypatch):
    monkeypatch.setattr(MB, "_load_per_expert", lambda *a: {})
    with pytest.raises(RuntimeError, match="another module"):
        EP.install("1")


def _malformed(tmp_path):
    good = np.repeat(np.arange(2), NE // 2)[None].repeat(NL, 0)
    uneven = good.copy()
    uneven[1, 0] = 1
    (tmp_path / "text.npz").write_text("not a zip")
    np.save(tmp_path / "obj.npy", np.array([object()]), allow_pickle=True)
    return {
        "no_colon": "plain",
        "empty_key": f"{_save(tmp_path / 'g.npz', ep_g=good)}:",
        "no_file": f"{tmp_path}/missing.npz:ep_g",
        "bad_key": f"{tmp_path / 'g.npz'}:other",
        "not_npz": f"{tmp_path / 'text.npz'}:ep_g",
        "float": f"{_save(tmp_path / 'f.npz', ep_g=good.astype(np.float32))}:ep_g",
        "one_dim": f"{_save(tmp_path / 'd1.npz', ep_g=good[0])}:ep_g",
        "negative": f"{_save(tmp_path / 'n.npz', ep_g=good - 1)}:ep_g",
        "not_multiple": f"{_save(tmp_path / 'm.npz', ep_g=np.array([[0, 1, 2, 0, 1, 2, 0, 1]]))}:ep_g",
        "uneven": f"{_save(tmp_path / 'u.npz', ep_g=uneven)}:ep_g",
        "pickled": f"{tmp_path / 'obj.npy'}:ep_g",
    }


@pytest.mark.parametrize("case", ["no_colon", "empty_key", "no_file", "bad_key", "not_npz", "float", "one_dim",
                                  "negative", "not_multiple", "uneven", "pickled"])
def test_malformed_values_raise(tmp_path, case):
    v = _malformed(tmp_path)[case]
    with pytest.raises(ValueError, match=EP.ENV):
        EP.parse(v)
    orig = MB._load_per_expert
    with pytest.raises(ValueError, match=EP.ENV):
        EP.install(v)
    assert MB._load_per_expert is orig


def test_unsigned_and_signed_tables_parse_equal(tmp_path):
    t = np.random.default_rng(0).permutation(np.repeat(np.arange(4), 2))[None].repeat(3, 0)
    a = EP.parse(f"{_save(tmp_path / 'a.npz', ep_g=t.astype(np.uint8))}:ep_g")
    b = EP.parse(f"{_save(tmp_path / 'b.npz', ep_g=t.astype(np.int64))}:ep_g")
    assert np.array_equal(a[2], b[2]) and a[2].dtype == np.int64 and a[3] == b[3]


def test_shipped_file_with_wrong_contents_raises(tmp_path):
    t = np.repeat(np.arange(2), NE // 2)[None].repeat(NL, 0)
    _save(tmp_path / EP.table_name(NL, NE, 4), ep_g=t)  # named R = 4, holds R = 2
    with pytest.raises(RuntimeError, match="holds"):
        EP.shipped(NL, NE, 4, table_dir=str(tmp_path))


# ── synthetic FP8 checkpoint: the placed loader and its self-checks ──────────────────────────────────────────────────
@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(0)
    sd = {}
    for l in range(NL):
        sd[f"model.layers.{l}.mlp.gate.weight"] = torch.randn(NE, H, generator=g).to(torch.bfloat16)
        for e in range(NE):
            for proj, shape in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                k = f"model.layers.{l}.mlp.experts.{e}.{proj}"
                sd[k + ".weight"] = (torch.randn(*shape, generator=g) * 50).clamp(-440, 440).to(FP8)
                sd[k + ".weight_scale_inv"] = torch.rand(1, 1, generator=g) + 0.01
    d = tmp_path_factory.mktemp("ckpt")
    save_file(sd, str(d / "model.safetensors"))
    return str(d), sd


def _items(sd, l):
    out = []
    for name in sd:
        m = MB._PER_EXPERT.match(name)
        if m and m.group(1) == f"model.layers.{l}.mlp.experts":
            out.append((int(m.group(2)), m.group(3), m.group(4), name, "model.safetensors"))
    return out


def _params(n_loc, l):
    p = f"model.layers.{l}.mlp."
    meta = dict(device="meta")
    return {p + "experts.gate_up_proj": torch.empty(n_loc, H, 2 * I, dtype=FP8, **meta),
            p + "experts.down_proj": torch.empty(n_loc, I, H, dtype=FP8, **meta),
            p + "gate.weight": torch.empty(NE, H, dtype=torch.float32, **meta)}


def _table(seed=1, n_r=2, n_l=NL):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(np.repeat(np.arange(n_r), NE // n_r)) for _ in range(n_l)])


def _load(fn, ckpt, size, rank, l):
    path, sd = ckpt
    return fn(path, f"model.layers.{l}.mlp.experts", _items(sd, l), _params(NE // size, l), _cfg(size, rank),
              torch.bfloat16)


def _bits(t):
    return t.view(torch.uint8) if t.dtype == FP8 else t


def test_placed_loader_moves_experts_and_router(ckpt, caplog):
    orig = MB._load_per_expert
    t = _table()
    perm = EP.perm_of(t)
    fn = EP.make_loader(orig, t, "md5x")
    with caplog.at_level(logging.WARNING, logger=EP.__name__):
        for l in range(NL):
            ref = _load(orig, ckpt, 1, 0, l)  # every expert, checkpoint order
            for rank in range(2):
                out = _load(fn, ckpt, 2, rank, l)
                gate = out[f"model.layers.{l}.mlp.gate.weight"]
                assert torch.equal(gate, ckpt[1][f"model.layers.{l}.mlp.gate.weight"][torch.from_numpy(perm[l])])
                for k in ("gate_up_proj", "down_proj", "gate_up_scale", "down_scale"):
                    name = f"model.layers.{l}.mlp.experts.{k}"
                    want = ref[name][torch.from_numpy(perm[l][rank * 4:(rank + 1) * 4])]
                    assert torch.equal(_bits(out[name]), _bits(want)), (l, rank, k)
    assert any("self-check ok" in r.getMessage() for r in caplog.records)


def test_contiguous_table_equals_the_original(ckpt):
    orig = MB._load_per_expert
    fn = EP.make_loader(orig, np.repeat(np.arange(2), NE // 2)[None].repeat(NL, 0), "id")
    for rank in range(2):
        a, b = _load(orig, ckpt, 2, rank, 1), _load(fn, ckpt, 2, rank, 1)
        gate = b.pop("model.layers.1.mlp.gate.weight")
        assert torch.equal(gate, ckpt[1]["model.layers.1.mlp.gate.weight"])
        assert a.keys() == b.keys() and all(torch.equal(_bits(a[k]), _bits(b[k])) for k in a)


@pytest.mark.parametrize("bad", ["ranks", "layers"])
def test_planted_table_that_does_not_fit_fails(ckpt, bad):
    t = _table(n_r=4) if bad == "ranks" else _table(n_l=1)
    fn = EP.make_loader(MB._load_per_expert, t, "bad")
    with pytest.raises(RuntimeError, match="self-check failed"):
        for l in range(NL):
            _load(fn, ckpt, 2, 0, l)


def test_planted_loader_that_ignores_the_slots_fails(ckpt):
    """A loader that reads the experts in checkpoint order (the renaming lost) must fail the value probe."""
    orig = MB._load_per_expert
    sd = ckpt[1]

    def stale(path, prefix, items, params, config, dtype):
        return orig(path, prefix, _items(sd, int(prefix.split(".")[2])), params, config, dtype)

    assert list(EP.perm_of(_table())[0][:4]) != [0, 1, 2, 3]
    fn = EP.make_loader(stale, _table(), "stale")
    with pytest.raises(RuntimeError, match="loaded values are not those"):
        _load(fn, ckpt, 2, 0, 0)


# ── order with wio_free ──────────────────────────────────────────────────────────────────────────────────────────────
class _TinyMoe(nn.Module):
    def __init__(self, n_loc):
        super().__init__()
        self.gate = nn.Linear(H, NE, bias=False, device="meta")
        L._wio_buffer(self.gate)
        self.experts = nn.Module()
        for k, shape in (("gate_up_proj", (n_loc, H, 2 * I)), ("down_proj", (n_loc, I, H))):
            self.experts.register_parameter(k, nn.Parameter(torch.empty(*shape, dtype=FP8, device="meta"),
                                                            requires_grad=False))
        for k, shape in (("gate_up_scale", (n_loc, 1, 2 * I)), ("down_scale", (n_loc, 1, H))):
            self.experts.register_parameter(k, nn.Parameter(torch.empty(*shape, device="meta"), requires_grad=False))


class _TinyModel(nn.Module):
    """load_weights shaped like Qwen4ExpForCausalLM's: per-expert loader looked up at call time, then
    load_state_dict(assign=True), whose post-hooks fill the [in, out] copies."""

    def __init__(self, size, rank):
        super().__init__()
        self.config = _cfg(size, rank)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList()
        for _ in range(NL):
            layer = nn.Module()
            layer.mlp = _TinyMoe(NE // size)
            self.model.layers.append(layer)

    def load_weights(self, path, sd):
        params = dict(self.named_parameters())
        state = {}
        for l in range(NL):
            state[f"model.layers.{l}.mlp.gate.weight"] = sd[f"model.layers.{l}.mlp.gate.weight"]  # plain pass
            state.update(MB._load_per_expert(path, f"model.layers.{l}.mlp.experts", _items(sd, l), params,
                                             self.config, torch.bfloat16))
        self.load_state_dict(state, strict=False, assign=True)
        return set(state)


def test_wio_free_frees_after_the_permuted_router_is_copied(ckpt, tmp_path, monkeypatch):
    monkeypatch.setattr(L, "_WEIGHTS_IN_OUT_MAX_T", 1 << 20)
    path, sd = ckpt
    t = _table(seed=3)
    perm = EP.perm_of(t)
    assert EP.install(f"{_save(tmp_path / 't.npz', ep_g=t)}:ep_g")
    WF._wrap(_TinyModel)
    assert _TinyModel.load_weights._wio_free
    m = _TinyModel(2, 1)
    m.load_weights(path, sd)
    for l in range(NL):
        gate = m.model.layers[l].mlp.gate
        assert gate.weight.numel() == 0  # freed by wio_free
        want = sd[f"model.layers.{l}.mlp.gate.weight"][torch.from_numpy(perm[l])]
        assert torch.equal(gate._wio_t, want.t())  # the copy holds the PERMUTED router rows
        assert m.model.layers[l].mlp.experts.gate_up_proj.dtype == FP8


def test_md5_matches_parse(tmp_path):
    t = _table()
    md5 = hashlib.md5(np.ascontiguousarray(t.astype(np.int64)).tobytes() + repr(t.shape).encode()).hexdigest()
    assert EP.parse(f"{_save(tmp_path / 'x.npz', ep_g=t.astype(np.uint8))}:ep_g")[3] == md5
