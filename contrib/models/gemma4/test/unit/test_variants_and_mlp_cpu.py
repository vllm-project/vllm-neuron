# SPDX-License-Identifier: Apache-2.0
"""CPU tests: unsupported Gemma 4 variants are rejected at load, and the MLP falls back to traceable torch where the
NKI MLP kernel would reject the shape. Pure torch + transformers, no vLLM, no NKI.

Run: ``pytest --noconftest test/unit/test_variants_and_mlp_cpu.py`` (the package conftest needs vLLM).
"""

import importlib
import pathlib
import sys
import types

import pytest
import torch

pytest.importorskip("transformers")

_SRC = pathlib.Path(__file__).resolve().parents[2] / "src"
_PKG = "_gemma_shared_cpu"


def _load(name):
    if _PKG not in sys.modules:
        pkg = types.ModuleType(_PKG)
        pkg.__path__ = [str(_SRC)]
        sys.modules[_PKG] = pkg
    return importlib.import_module(f"{_PKG}.{name}")


def _load_factory():
    """factory.py imports NeuronConfig from vLLM Neuron at module level; stub that one name if vLLM is absent."""
    try:
        import vllm_neuron.model.neuron_config  # noqa: F401
    except ImportError:
        for mod in ("vllm_neuron", "vllm_neuron.model"):
            sys.modules.setdefault(mod, types.ModuleType(mod))
        stub = types.ModuleType("vllm_neuron.model.neuron_config")
        stub.NeuronConfig = type("NeuronConfig", (), {})
        sys.modules.setdefault("vllm_neuron.model.neuron_config", stub)
    return _load("factory")


cfgmod = _load("config")
ops = _load("torch_ops")
factory = _load_factory()


# ---------------------------------------------------------------------------------------------------------------
# Text fields of the four Hub configs (config.json of google/gemma-4-*-it; layer_types and the vision/audio
# configs left out, the transformers defaults fill them).
# ---------------------------------------------------------------------------------------------------------------

_COMMON = {
    "attention_bias": False,
    "final_logit_softcapping": 30.0,
    "global_head_dim": 512,
    "head_dim": 256,
    "hidden_activation": "gelu_pytorch_tanh",
    "model_type": "gemma4_text",
    "rms_norm_eps": 1e-06,
    "tie_word_embeddings": True,
    "vocab_size": 262144,
    "vocab_size_per_layer_input": 262144,
}
HUB_TEXT = {
    "gemma-4-E2B-it": {
        **_COMMON,
        "attention_k_eq_v": False,
        "enable_moe_block": False,
        "hidden_size": 1536,
        "hidden_size_per_layer_input": 256,
        "intermediate_size": 6144,
        "num_attention_heads": 8,
        "num_experts": None,
        "num_global_key_value_heads": None,
        "num_hidden_layers": 35,
        "num_key_value_heads": 1,
        "num_kv_shared_layers": 20,
        "sliding_window": 512,
        "use_double_wide_mlp": True,
    },
    "gemma-4-E4B-it": {
        **_COMMON,
        "attention_k_eq_v": False,
        "enable_moe_block": False,
        "hidden_size": 2560,
        "hidden_size_per_layer_input": 256,
        "intermediate_size": 10240,
        "num_attention_heads": 8,
        "num_experts": None,
        "num_global_key_value_heads": None,
        "num_hidden_layers": 42,
        "num_key_value_heads": 2,
        "num_kv_shared_layers": 18,
        "sliding_window": 512,
        "use_double_wide_mlp": False,
    },
    "gemma-4-26B-A4B-it": {
        **_COMMON,
        "attention_k_eq_v": True,
        "enable_moe_block": True,
        "hidden_size": 2816,
        "hidden_size_per_layer_input": 0,
        "intermediate_size": 2112,
        "moe_intermediate_size": 704,
        "num_attention_heads": 16,
        "num_experts": 128,
        "num_global_key_value_heads": 2,
        "num_hidden_layers": 30,
        "num_key_value_heads": 8,
        "num_kv_shared_layers": 0,
        "sliding_window": 1024,
        "top_k_experts": 8,
        "use_double_wide_mlp": False,
    },
    "gemma-4-31B-it": {
        **_COMMON,
        "attention_k_eq_v": True,
        "enable_moe_block": False,
        "hidden_size": 5376,
        "hidden_size_per_layer_input": 0,
        "intermediate_size": 21504,
        "num_attention_heads": 32,
        "num_experts": None,
        "num_global_key_value_heads": 4,
        "num_hidden_layers": 60,
        "num_key_value_heads": 16,
        "num_kv_shared_layers": 0,
        "sliding_window": 1024,
        "use_double_wide_mlp": False,
    },
}


def _hub(name):
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "dtype": "bfloat16",
        "text_config": dict(HUB_TEXT[name]),
    }


def _as_object(d):
    from transformers import Gemma4Config as HFGemma4Config

    return HFGemma4Config(
        **{k: v for k, v in d.items() if k not in ("architectures", "model_type")}
    )


# E2B / E4B (KV sharing, per-layer input embeddings, double-width MLP) are implemented; only MoE is rejected.
_EXPECT = {
    "gemma-4-31B-it": None,
    "gemma-4-E2B-it": None,
    "gemma-4-E4B-it": None,
    "gemma-4-26B-A4B-it": ["MoE"],
}


@pytest.mark.parametrize("as_object", [False, True], ids=["dict", "PretrainedConfig"])
@pytest.mark.parametrize("name", list(_EXPECT))
def test_gemma4_variant_validation(name, as_object):
    hf = _hub(name)
    if as_object:
        hf = _as_object(hf)
    expected = _EXPECT[name]
    validate = factory.Gemma4ForConditionalGeneration._validate_config
    if expected is None:
        assert cfgmod.unsupported_gemma4_reasons(hf) == []
        validate(hf, None)
        return
    reasons = cfgmod.unsupported_gemma4_reasons(hf)
    assert len(reasons) == len(expected)
    for want in expected:
        assert any(want in r for r in reasons), (want, reasons)
    with pytest.raises(ValueError, match="not supported") as exc:
        validate(hf, None)
    for want in expected:
        assert want in str(exc.value)


def test_rejection_ignores_layer_override(monkeypatch):
    """GEMMA4_NUM_LAYERS does not change the decision, which reads the raw HF config."""
    monkeypatch.setenv("GEMMA4_NUM_LAYERS", "2")
    factory.Gemma4ForConditionalGeneration._validate_config(
        _hub("gemma-4-E4B-it"), None
    )
    with pytest.raises(ValueError, match="MoE"):
        factory.Gemma4ForConditionalGeneration._validate_config(
            _hub("gemma-4-26B-A4B-it"), None
        )


def test_kv_sharing_without_any_source_is_rejected():
    hf = _hub("gemma-4-E4B-it")
    hf["text_config"]["num_kv_shared_layers"] = 42
    with pytest.raises(ValueError, match="no layer computes K/V"):
        factory.Gemma4ForConditionalGeneration._validate_config(hf, None)


def test_gemma3_not_affected():
    hf = {
        "architectures": ["Gemma3ForCausalLM"],
        "model_type": "gemma3_text",
        "torch_dtype": "bfloat16",
        "hidden_size": 1152,
        "intermediate_size": 6912,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "num_hidden_layers": 26,
        "head_dim": 256,
        "sliding_window": 512,
    }
    assert cfgmod.unsupported_gemma4_reasons(hf) == []
    factory.Gemma4ForConditionalGeneration._validate_config(hf, None)


# ---------------------------------------------------------------------------------------------------------------
# MLP: explicit tanh GELU and the kernel / torch selection
# ---------------------------------------------------------------------------------------------------------------


def test_explicit_gelu_matches_torch_gelu_tanh():
    torch.manual_seed(0)
    x = torch.randn(4096, dtype=torch.float32) * 6
    ref32 = torch.nn.functional.gelu(x, approximate="tanh")
    torch.testing.assert_close(ops.gelu_tanh(x), ref32, rtol=1e-6, atol=1e-6)
    xb = x.to(torch.bfloat16)
    ref = torch.nn.functional.gelu(xb.float(), approximate="tanh").to(torch.bfloat16)
    got = ops.gelu_tanh(xb.float()).to(torch.bfloat16)
    # Same bf16 value, or one bf16 ulp apart where the float32 results straddle a rounding boundary (atol covers the
    # far negative tail, where the result is ~1e-7 and one side may round to 0).
    torch.testing.assert_close(got, ref, rtol=2**-7, atol=1e-6)
    assert (got != ref).float().mean() < 0.01


@pytest.mark.parametrize("norm", [False, True])
def test_geglu_mlp_torch_matches_reference(norm):
    torch.manual_seed(1)
    T, H, inter = 7, 1152, 384
    dt = torch.bfloat16
    x = torch.randn(T, H, dtype=dt)
    g = torch.randn(H, inter, dtype=dt) * H**-0.5
    u = torch.randn(H, inter, dtype=dt) * H**-0.5
    d = torch.randn(inter, H, dtype=dt) * inter**-0.5
    w = (torch.rand(H) + 0.5).to(dt) if norm else None
    xin = x
    if norm:
        xf = x.float()
        xin = w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(dt)
    act = torch.nn.functional.gelu((xin @ g).float(), approximate="tanh").to(dt)
    ref = (act * (xin @ u)) @ d
    got = ops.geglu_mlp_torch(x, g, u, d, norm_weight=w, eps=1e-6)
    assert got.dtype == dt
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_geglu_mlp_torch_traces_without_gelu_op():
    """No aten.gelu in the graph: the op Dynamo skips on the Neuron backend."""
    from torch.fx.experimental.proxy_tensor import make_fx

    T, H, inter = 4, 256, 128
    args = [
        torch.randn(*s, dtype=torch.bfloat16)
        for s in ((T, H), (H, inter), (H, inter), (inter, H))
    ]
    gm = make_fx(lambda x, g, u, d: ops.geglu_mlp_torch(x, g, u, d))(*args)
    targets = {str(n.target) for n in gm.graph.nodes if n.op == "call_function"}
    assert not any("gelu" in t for t in targets), targets
    assert any("tanh" in t for t in targets)


# (model, H, I): the full intermediate size; at TP=4 each rank holds I // 4. Decode T: the batch buckets.
_SHAPES = {
    "gemma-3-1b": (1152, 6912),
    "gemma-3-4b": (2560, 10240),
    "gemma-3-12b": (3840, 15360),
    "gemma-4-31B": (5376, 21504),
}


@pytest.mark.parametrize("model", list(_SHAPES))
@pytest.mark.parametrize("T", [1, 4, 8, 128])
def test_mlp_selection_decode_tp4_lnc2(model, T):
    H, inter = _SHAPES[model]
    fits = ops.mlp_kernel_fits(T, H, inter // 4, lnc=2)
    assert fits == (model != "gemma-3-1b"), (model, T)


@pytest.mark.parametrize("model", list(_SHAPES))
def test_mlp_selection_prefill_tp4_lnc2(model):
    """Prefill (T = 2048) goes to CTE, which has no H % 256 rule; 31B fits after the existing I chunking."""
    H, inter = _SHAPES[model]
    i_rank = inter // 4
    if model == "gemma-4-31B":
        assert not ops.mlp_kernel_fits(2048, H, i_rank, lnc=2)
        assert ops.mlp_kernel_fits(
            2048, H, i_rank // 2, lnc=2
        )  # the 2 chunks model.py uses
    else:
        assert ops.mlp_kernel_fits(2048, H, i_rank, lnc=2)


def test_mlp_selection_rules():
    assert not ops.mlp_kernel_fits(1, 1000, 512, lnc=1)  # H % 128
    assert ops.mlp_kernel_fits(1, 1152, 1728, lnc=1)  # no H-sharding rule at LNC=1
    assert ops.mlp_kernel_fits(256, 1152, 1728, lnc=2) is True  # T > 128: CTE
    assert not ops.mlp_kernel_fits(512, 2560, 4608, lnc=2)  # ceil(4608 / 512) = 9 banks
    assert ops.mlp_kernel_fits(256, 7168, 8192, lnc=2)  # I-sharded CTE: 4096 per core
    assert not ops.mlp_kernel_fits(256, 7168, 8192, lnc=1)


def test_replicated_rules_match_plugin_predicate():
    """If the plugin is importable, the replicated rules agree with its _can_use_kernel."""
    mlp = pytest.importorskip("vllm_neuron.functional.mlp")
    import unittest.mock as um

    for lnc in (1, 2):
        with (
            um.patch.object(mlp, "get_logical_nc_config", return_value=lnc),
            um.patch.object(mlp, "can_run_kernel", return_value=True),
        ):
            for H, inter in _SHAPES.values():
                for T in (1, 8, 96, 128, 129, 256, 2048):
                    h = torch.empty(T, H, dtype=torch.bfloat16)
                    w = torch.empty(H, inter // 4, dtype=torch.bfloat16)
                    assert mlp._can_use_kernel(h, w) == ops.mlp_kernel_fits(
                        T, H, inter // 4, lnc
                    )


# ---------------------------------------------------------------------------------------------------------------
# E2B / E4B config parsing (Hub config.json text fields, with the Hub layer_types)
# ---------------------------------------------------------------------------------------------------------------


def _hub_layer_types(n_layers, period):
    return [
        "full_attention" if (i + 1) % period == 0 else "sliding_attention"
        for i in range(n_layers)
    ]


# name: (layers, period of full layers, first shared, sliding source, full source, KV heads, widths by layer range)
_E_EXPECT = {
    "gemma-4-E4B-it": (42, 6, 24, 22, 23, 2, {range(0, 42): 10240}),
    "gemma-4-E2B-it": (
        35,
        5,
        15,
        13,
        14,
        1,
        {range(0, 15): 6144, range(15, 35): 12288},
    ),
}


@pytest.mark.parametrize("as_object", [False, True], ids=["dict", "PretrainedConfig"])
@pytest.mark.parametrize("name", list(_E_EXPECT))
def test_e_variant_config_parsing(name, as_object):
    layers, period, first, s_src, f_src, kvh, widths = _E_EXPECT[name]
    hf = _hub(name)
    hf["text_config"]["layer_types"] = _hub_layer_types(layers, period)
    cfg = cfgmod.Gemma4Config.from_configs(_as_object(hf) if as_object else hf)
    assert cfg.num_hidden_layers == layers and cfg.sliding_window == 512
    assert (
        cfg.hidden_size_per_layer_input == 256
        and cfg.vocab_size_per_layer_input == 262144
    )
    assert cfg.first_kv_shared_layer_idx == first
    for i in range(layers):
        g = cfg.layer_geometry(i)
        full = (i + 1) % period == 0
        assert g.layer_type == ("full_attention" if full else "sliding_attention")
        # E-variants: no K=V, so the global layers keep num_key_value_heads (transformers per_layer_config).
        assert (g.head_dim, g.num_kv_heads, g.k_eq_v) == (
            512 if full else 256,
            kvh,
            False,
        )
        assert g.kv_shared == (i >= first)
        assert g.kv_source_layer == ((f_src if full else s_src) if i >= first else i)
        assert cfg.stores_shared_kv(i) == (i in (s_src, f_src))
        assert g.intermediate_size == next(w for r, w in widths.items() if i in r)


@pytest.mark.parametrize("name", list(_E_EXPECT))
def test_e_variant_geometry_matches_transformers(name):
    """Our per-layer geometry == transformers' own Gemma4TextAttention / Gemma4TextMLP on the Hub text config."""
    from transformers import Gemma4TextConfig
    from transformers.models.gemma4 import modeling_gemma4 as m

    layers, period = _E_EXPECT[name][:2]
    text = {k: v for k, v in HUB_TEXT[name].items() if k != "model_type"}
    text["layer_types"] = _hub_layer_types(layers, period)
    small = {
        **text,
        "hidden_size": 64,
        "intermediate_size": 32,
        "vocab_size": 8,
        "vocab_size_per_layer_input": 8,
    }
    tcfg = Gemma4TextConfig(**small)
    ours = cfgmod.Gemma4Config.from_configs({"model_type": "gemma4_text", **small})
    for i in range(layers):
        a = m.Gemma4TextAttention(tcfg, i)
        g = ours.layer_geometry(i)
        assert g.kv_shared == a.is_kv_shared_layer
        assert ours.stores_shared_kv(i) == a.store_full_length_kv
        assert g.head_dim == a.head_dim
        assert g.num_kv_heads == tcfg.num_attention_heads // a.num_key_value_groups
        assert g.intermediate_size == m.Gemma4TextMLP(tcfg, i).intermediate_size


def test_31b_and_a4b_global_kv_heads_unchanged():
    """With attention_k_eq_v the global layers keep num_global_key_value_heads (31B: 4, 26B-A4B: 2)."""
    for name, want in (("gemma-4-31B-it", 4), ("gemma-4-26B-A4B-it", 2)):
        hf = _hub(name)
        n = HUB_TEXT[name]["num_hidden_layers"]
        hf["text_config"]["layer_types"] = _hub_layer_types(n, 6)
        cfg = cfgmod.Gemma4Config.from_configs(hf)
        assert cfg.get_layer_num_kv_heads(5) == want
        assert cfg.first_kv_shared_layer_idx == n
        assert not any(cfg.is_kv_shared_layer(i) for i in range(n))
        assert all(
            cfg.get_layer_intermediate_size(i) == cfg.intermediate_size
            for i in range(n)
        )


def test_e_variant_layer_override(monkeypatch):
    """GEMMA4_NUM_LAYERS keeps PLE and counts KV sharing from the checkpoint's layer count."""
    hf = _hub("gemma-4-E4B-it")
    hf["text_config"]["layer_types"] = _hub_layer_types(42, 6)
    monkeypatch.setenv("GEMMA4_NUM_LAYERS", "30")
    cfg = cfgmod.Gemma4Config.from_configs(hf)
    assert cfg.num_hidden_layers == 30 and cfg.checkpoint_num_hidden_layers == 42
    assert cfg.hidden_size_per_layer_input == 256
    assert [i for i in range(30) if cfg.is_kv_shared_layer(i)] == list(range(24, 30))
    assert cfg.kv_source_layer(29) == 23 and cfg.kv_source_layer(28) == 22


def test_e_variant_weight_mappings():
    """KV-shared layers map q_proj only; the PLE weights are mapped; other layers are unchanged."""
    shared = [4, 5]
    got = ops.text_weight_mappings(
        6, "model.language_model.", per_layer_input=True, kv_shared_layers=shared
    )
    base = ops.text_weight_mappings(6, "model.language_model.")
    for i in range(6):
        t, p = (
            f"model.layers.{i}.self_attn",
            f"model.language_model.layers.{i}.self_attn",
        )
        if i in shared:
            assert got[f"{t}.q_proj_weight"] == f"{p}.q_proj.weight"
            assert f"{t}.qkv_proj_weight" not in got and f"{t}.k_norm.weight" not in got
        else:
            assert got[f"{t}.qkv_proj_weight"] == base[f"{t}.qkv_proj_weight"]
        for n in ("per_layer_input_gate_weight", "per_layer_projection_weight"):
            assert got[f"model.layers.{i}.{n}"].endswith(
                n.replace("_weight", ".weight")
            )
    assert got["model.per_layer_model_projection_weight"].endswith(
        "per_layer_model_projection.weight"
    )
    assert "model.embed_tokens_per_layer.weight" in got
    assert {k: v for k, v in got.items() if k in base and "self_attn" not in k} == {
        k: v for k, v in base.items() if "self_attn" not in k
    }
    assert "model.audio_tower." in ops.VISION_PREFIXES
