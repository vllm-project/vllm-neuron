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


_EXPECT = {
    "gemma-4-31B-it": None,
    "gemma-4-E2B-it": ["KV sharing", "per-layer input embeddings", "double-width MLP"],
    "gemma-4-E4B-it": ["KV sharing", "per-layer input embeddings"],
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
    """GEMMA4_NUM_LAYERS switches PLE off in the parsed config; the raw HF config still decides."""
    monkeypatch.setenv("GEMMA4_NUM_LAYERS", "2")
    with pytest.raises(ValueError, match="KV sharing"):
        factory.Gemma4ForConditionalGeneration._validate_config(
            _hub("gemma-4-E4B-it"), None
        )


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
