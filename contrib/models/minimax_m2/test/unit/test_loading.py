# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration, config, factory and weight-loading tests for MiniMax-M2 on CPU.

The tests need no checkpoint download. The config tests use the architecture
fields of the published ``config.json`` (``PUBLISHED_CONFIG``). The loading
tests write a seeded tiny FP8 checkpoint in the published layout and compare
the shards of the loaders in ``src/`` against the transformers FP8 dequant.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/minimax_m2/test/unit/test_loading.py -v
"""

import json
import pathlib
import re
import tomllib

import pytest
import torch
from minimax_m2_test_utils import (
    ARCHITECTURE,
    PUBLISHED_CONFIG,
    TinyDims,
    hf_dequant,
    hf_reference_config,
    load_hf_fp8_reference,
    load_hf_reference,
    tiny_config_dict,
    write_dequantized_checkpoint,
    write_tiny_checkpoint,
)

from _local_src import src_module, src_package

FOLDER = pathlib.Path(__file__).resolve().parents[2]
config_mod = src_module("config")
factory_mod = src_module("factory")
model_mod = src_module("model")
loaders = src_module("weight_loaders")

MiniMaxM2Config = config_mod.MiniMaxM2Config
Factory = factory_mod.MiniMaxM2ForCausalLM

DIMS = TinyDims()
SEED = 7


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    directory = str(tmp_path_factory.mktemp("tiny_minimax_m2_loading"))
    return write_tiny_checkpoint(directory, DIMS, SEED)


def _serving_config(**overrides) -> dict:
    """Return the published config as the engine sees it with the serve overrides."""
    cfg = dict(PUBLISHED_CONFIG)
    cfg["quantization_config"] = {}
    cfg.update(overrides)
    return cfg


# ── Registration ────────────────────────────────────────────────────────


def test_plugin_registers_lazy_factory_string(monkeypatch):
    """register() maps the architecture to the factory with the lazy string form."""
    from vllm import ModelRegistry

    plugin = src_module("plugin")
    assert PUBLISHED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is Factory
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    plugin.register()  # A second call is safe.
    assert (
        calls == [(ARCHITECTURE, "minimax_m2_neuron.factory:MiniMaxM2ForCausalLM")] * 2
    )


def test_registry_resolves_architecture_to_factory():
    """The registration replaces vLLM's own MiniMaxM2ForCausalLM with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models import registry

    assert registry._TEXT_GENERATION_MODELS[ARCHITECTURE] == (
        "minimax_m2",
        "MiniMaxM2ForCausalLM",
    )
    ModelRegistry.register_model(ARCHITECTURE, Factory)
    assert ARCHITECTURE in ModelRegistry.get_supported_archs()
    assert ModelRegistry.models[ARCHITECTURE].load_model_cls() is Factory


def test_pyproject_entry_point():
    """pyproject.toml declares a unique general-plugin entry point for src/."""
    with open(FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"minimax_m2_neuron": "minimax_m2_neuron.plugin:register"}
    setuptools = project["tool"]["setuptools"]
    assert setuptools["package-dir"] == {"minimax_m2_neuron": "src"}
    assert set(setuptools["packages"]) == {
        "minimax_m2_neuron",
        "minimax_m2_neuron.kernels",
    }


def test_checkpoint_is_pinned_revision():
    """The integration test and both READMEs pin the same 40-hex revision."""
    text = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    match = re.search(r'^REVISION = "([0-9a-f]+)"$', text, re.MULTILINE)
    assert match and len(match.group(1)) == 40
    revision = match.group(1)
    for readme in (FOLDER / "README.md", FOLDER / "src" / "README.md"):
        assert revision in readme.read_text(), readme


# ── Config ──────────────────────────────────────────────────────────────


def test_config_maps_published_config():
    """from_configs maps the published config.json fields."""
    cfg = MiniMaxM2Config.from_configs(PUBLISHED_CONFIG)
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size) == (
        62,
        3072,
        1536,
    )
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (
        48,
        8,
        128,
    )
    assert cfg.rotary_dim == 64
    assert (cfg.num_local_experts, cfg.num_experts_per_tok) == (256, 8)
    assert cfg.vocab_size == 200064
    assert cfg.rope_theta == 5_000_000
    assert cfg.q_heads_per_kv_group == 6
    assert cfg.num_padded_heads == 64
    assert config_mod.supported_tp_sizes(cfg) == (8, 16, 32, 64)


def test_config_from_transformers_config_keeps_partial_rope():
    """The transformers config keeps rotary_dim, and the partial factor also works."""
    from transformers import MiniMaxM2Config as HFMiniMaxM2Config

    native = HFMiniMaxM2Config(**PUBLISHED_CONFIG)
    assert MiniMaxM2Config.from_configs(native).rotary_dim == 64
    reference = hf_reference_config(PUBLISHED_CONFIG)
    assert reference.rope_parameters["partial_rotary_factor"] == 0.5
    no_dim = {k: v for k, v in PUBLISHED_CONFIG.items() if k != "rotary_dim"}
    no_dim["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 5_000_000,
        "partial_rotary_factor": 0.5,
    }
    cfg = MiniMaxM2Config.from_configs(no_dim)
    assert cfg.rotary_dim == 64
    assert cfg.rope_theta == 5_000_000


def test_config_padded_head_override():
    """The serve override gives the padded slot count to vLLM and keeps 48 heads."""
    cfg = MiniMaxM2Config.from_configs(
        _serving_config(num_attention_heads=64, unpadded_num_attention_heads=48)
    )
    assert cfg.num_attention_heads == 48
    assert cfg.num_padded_heads == 64
    with pytest.raises(ValueError, match="padded slot count 64"):
        MiniMaxM2Config.from_configs(
            _serving_config(num_attention_heads=56, unpadded_num_attention_heads=48)
        )


def test_head_layout_at_tp64():
    """TP 64: one slot and one KV head on each rank, 4 experts on each rank."""
    cfg = MiniMaxM2Config.from_configs(PUBLISHED_CONFIG)
    heads = [config_mod.rank_head_map(cfg, 64, r) for r in range(64)]
    assert all(len(h) == 1 for h in heads)
    real = [h[0] for h in heads if h[0] is not None]
    assert real == list(range(48))
    # Slots 6 and 7 of each KV group hold zero heads.
    assert [r for r in range(64) if heads[r][0] is None] == [
        g * 8 + j for g in range(8) for j in (6, 7)
    ]
    assert [config_mod.rank_kv_head(cfg, 64, r) for r in range(64)] == [
        r // 8 for r in range(64)
    ]
    experts = [e for r in range(64) for e in config_mod.rank_experts(cfg, 64, r)]
    assert experts == list(range(256))


# ── Factory ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "override, message",
    [
        (
            {"quantization_config": PUBLISHED_CONFIG["quantization_config"]},
            "quantization_config",
        ),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"scoring_func": "softmax"}, "sigmoid router"),
        ({"use_routing_bias": False}, "correction bias"),
        ({"shared_intermediate_size": 1536}, "shared expert"),
        ({"use_qk_norm": False}, "use_qk_norm"),
        ({"qk_norm_type": "per_head"}, "qk_norm_type"),
        ({"attention_bias": True}, "attention_bias"),
        ({"sliding_window": 4096}, "sliding_window"),
        ({"attn_type_list": [0] + [1] * 61}, "attn_type_list"),
        ({"rope_parameters": {"rope_type": "yarn", "factor": 4.0}}, "rope_type"),
        ({"head_dim": 64}, "head_dim"),
    ],
)
def test_factory_rejects_unsupported_config(override, message):
    """The factory stops a config that the implementation cannot run."""
    with pytest.raises(ValueError, match=message):
        Factory._validate_config(_serving_config(**override), None)


def test_factory_accepts_serving_config():
    """The published config with the serve overrides passes the checks.

    vLLM 0.32.0 turns the cleared ``quantization_config`` into
    ``{"quant_method": ""}``, which the factory also accepts.
    """
    for cleared in ({}, {"quant_method": ""}):
        Factory._validate_config(
            _serving_config(
                quantization_config=cleared,
                num_attention_heads=64,
                unpadded_num_attention_heads=48,
            ),
            None,
        )


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _vllm_config(tp=64, dtype=torch.bfloat16, cache_dtype="auto", batched=2048):
    return _Obj(
        parallel_config=_Obj(tensor_parallel_size=tp, decode_context_parallel_size=1),
        speculative_config=None,
        cache_config=_Obj(cache_dtype=cache_dtype),
        model_config=_Obj(dtype=dtype, max_model_len=2048),
        scheduler_config=_Obj(max_num_batched_tokens=batched),
    )


def test_factory_engine_checks():
    """TP, dtype, KV cache dtype and chunked prefill without segments are checked."""
    cfg = _serving_config(num_attention_heads=64, unpadded_num_attention_heads=48)
    check = Factory._validate_engine_config
    check(cfg, None, _vllm_config())
    check(cfg, None, None)
    with pytest.raises(ValueError, match="tensor_parallel_size=4"):
        check(cfg, None, _vllm_config(tp=4))
    with pytest.raises(ValueError, match="bfloat16"):
        check(cfg, None, _vllm_config(dtype=torch.float16))
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        check(cfg, None, _vllm_config(cache_dtype="fp8"))
    with pytest.raises(ValueError, match="segmented prefill"):
        check(cfg, None, _vllm_config(batched=1024))
    spec = _vllm_config()
    spec.speculative_config = object()
    with pytest.raises(ValueError, match="speculative decoding"):
        check(cfg, None, spec)
    dcp = _vllm_config()
    dcp.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="decode context parallelism"):
        check(cfg, None, dcp)


# ── Weight mappings and loaders ─────────────────────────────────────────


def test_weight_mappings_cover_published_layout():
    """At TP 64 the rank mappings use every expert once and the same shared keys."""
    cfg = MiniMaxM2Config.from_configs(PUBLISHED_CONFIG)
    owners: dict[str, int] = {}
    shared = None
    for rank in range(64):
        mapping = model_mod.build_weight_mappings(cfg, 64, rank)
        expert_keys = set()
        other = {}
        for name, value in mapping.items():
            if name.endswith(("gate_up_weight", "down_weight")):
                expert_keys.update(value)
            else:
                other[name] = value
        for key in expert_keys:
            assert key not in owners, f"{key} is on ranks {owners[key]} and {rank}"
            owners[key] = rank
        shared = shared or other
        assert other == shared
    # 62 layers x 256 experts x 3 projections x (weight, scale).
    assert len(owners) == 62 * 256 * 3 * 2
    assert shared["model.layers.0.self_attn.qkv_weight"] == [
        f"model.layers.0.self_attn.{p}_proj.{s}"
        for p in ("q", "k", "v")
        for s in ("weight", "weight_scale_inv")
    ]


def _slices(state: dict, keys: list[str]) -> list[torch.Tensor]:
    return [state[k] for k in keys]


@pytest.fixture(scope="module")
def tiny_state(tiny_checkpoint):
    from safetensors.torch import load_file

    return load_file(f"{tiny_checkpoint}/model.safetensors")


def test_fp8_dequant_matches_transformers(tiny_state):
    """The block dequant equals the transformers Fp8Dequantize, also for a region."""
    for key in (
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.1.block_sparse_moe.experts.3.w2",
    ):
        w, s = tiny_state[f"{key}.weight"], tiny_state[f"{key}.weight_scale_inv"]
        assert w.dtype == torch.float8_e4m3fn
        expected = hf_dequant(w, s, torch.float32)
        actual = loaders.dequant_fp8_block(w, s)
        assert torch.equal(actual, expected)
        assert torch.equal(actual.to(torch.bfloat16), hf_dequant(w, s, torch.bfloat16))
        region = loaders.dequant_fp8_block(w, s, rows=(128, 256), cols=(0, 128))
        assert torch.equal(region, expected[128:256, 0:128])
    with pytest.raises(ValueError, match="not aligned"):
        loaders.dequant_fp8_block(w, s, rows=(64, 128))


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"]
)
def test_hf_fp8_reference_matches_dequantized_copy(tiny_checkpoint, tmp_path, dtype):
    """The integration test's FP8 reference loader gives the dequantized weights.

    ``load_hf_fp8_reference`` loads the FP8 checkpoint without ``accelerate``.
    Every parameter must equal, bit for bit, the transformers model of the copy
    that ``Fp8Dequantize`` dequantized in float32, loaded in the same dtype.
    """
    ref_dir = write_dequantized_checkpoint(tiny_checkpoint, str(tmp_path / "ref"))
    expected = load_hf_reference(ref_dir, dtype).state_dict()
    with open(f"{tiny_checkpoint}/config.json") as f:
        config = hf_reference_config(json.load(f), attn_implementation="sdpa")
    actual = load_hf_fp8_reference(tiny_checkpoint, config, dtype).state_dict()
    assert config.quantization_config["quant_method"] == "fp8"
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype, name
        assert torch.equal(actual[name], value), name


@pytest.mark.parametrize("tp", [2, 4])
def test_qkv_and_o_shards_reconstruct_checkpoint(tiny_state, tp):
    """The padded Q, full K, rank V and padded O shards rebuild the checkpoint."""
    cfg = MiniMaxM2Config.from_configs(tiny_config_dict(DIMS))
    hd, h = cfg.head_dim, cfg.hidden_size
    p = "model.layers.0.self_attn"
    deq = {
        proj: hf_dequant(
            tiny_state[f"{p}.{proj}_proj.weight"],
            tiny_state[f"{p}.{proj}_proj.weight_scale_inv"],
            torch.float32,
        ).to(torch.bfloat16)
        for proj in ("q", "k", "v", "o")
    }
    q_keys = [
        f"{p}.{x}_proj.{s}" for x in "qkv" for s in ("weight", "weight_scale_inv")
    ]
    qkv = loaders.qkv_proj_loader(cfg, tp).transform
    o = loaders.o_proj_loader(cfg, tp).transform
    per_rank = config_mod.padded_heads_per_rank(cfg, tp)
    q_seen = torch.zeros(cfg.num_attention_heads, dtype=torch.bool)
    for rank in range(tp):
        fused = qkv(_slices(tiny_state, q_keys), rank)
        assert fused.shape == (h, per_rank * hd + cfg.num_key_value_heads * hd + hd)
        q_part, k_part, v_part = torch.split(
            fused, [per_rank * hd, cfg.num_key_value_heads * hd, hd], dim=1
        )
        o_part = o(
            _slices(tiny_state, [f"{p}.o_proj.weight", f"{p}.o_proj.weight_scale_inv"]),
            rank,
        )
        for slot, head in enumerate(config_mod.rank_head_map(cfg, tp, rank)):
            cols = slice(slot * hd, (slot + 1) * hd)
            if head is None:
                assert not q_part[:, cols].any() and not o_part[cols].any()
                continue
            rows = slice(head * hd, (head + 1) * hd)
            assert torch.equal(q_part[:, cols], deq["q"][rows].t())
            assert torch.equal(o_part[cols], deq["o"][:, rows].t())
            q_seen[head] = True
        assert torch.equal(k_part, deq["k"].t())
        kv = config_mod.rank_kv_head(cfg, tp, rank)
        assert torch.equal(v_part, deq["v"][kv * hd : (kv + 1) * hd].t())
    assert q_seen.all()


def test_q_norm_shard_zeroes_padded_slots(tiny_state):
    """The Q norm shard holds the real head weights and zeros for padded slots."""
    cfg = MiniMaxM2Config.from_configs(tiny_config_dict(DIMS))
    weight = tiny_state["model.layers.0.self_attn.q_norm.weight"]
    hd = cfg.head_dim
    transform = loaders.q_norm_loader(cfg, 4).transform
    for rank in range(4):
        shard = transform([weight], rank)
        for slot, head in enumerate(config_mod.rank_head_map(cfg, 4, rank)):
            part = shard[slot * hd : (slot + 1) * hd]
            if head is None:
                assert not part.any()
            else:
                assert torch.equal(part, weight[head * hd : (head + 1) * hd])


def test_expert_shards_reconstruct_checkpoint(tiny_state):
    """The fused gate/up and down expert shards hold the experts of each rank."""
    cfg = MiniMaxM2Config.from_configs(tiny_config_dict(DIMS))
    moe = "model.layers.1.block_sparse_moe"
    gate_up = loaders.gate_up_experts_loader(torch.bfloat16).transform
    down = loaders.experts_loader(torch.bfloat16).transform
    tp = 4
    for rank in range(tp):
        experts = config_mod.rank_experts(cfg, tp, rank)
        gu = gate_up(
            _slices(tiny_state, loaders.gate_up_expert_keys(moe, experts)), rank
        )
        dn = down(_slices(tiny_state, loaders.expert_keys(moe, "w2", experts)), rank)
        assert gu.shape == (len(experts), cfg.hidden_size, 2, cfg.intermediate_size)
        assert dn.shape == (len(experts), cfg.intermediate_size, cfg.hidden_size)
        for local, e in enumerate(experts):

            def ref(proj):
                base = f"{moe}.experts.{e}.{proj}"
                return hf_dequant(
                    tiny_state[f"{base}.weight"],
                    tiny_state[f"{base}.weight_scale_inv"],
                    torch.float32,
                ).to(torch.bfloat16)

            assert torch.equal(gu[local, :, 0], ref("w1").t())
            assert torch.equal(gu[local, :, 1], ref("w3").t())
            assert torch.equal(dn[local], ref("w2").t())
