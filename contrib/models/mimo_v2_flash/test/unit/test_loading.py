# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration, config, factory and weight-loading tests for MiMo-V2-Flash on CPU.

The tests need no checkpoint download. The config tests use the architecture
fields of the published ``config.json`` (``PUBLISHED_CONFIG``). The loading
tests write a seeded tiny FP8 checkpoint in the published layout and compare
the shards of the loaders in ``src/`` against ``reference_dequant`` and the
transformers FP8 dequantization.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/mimo_v2_flash/test/unit/test_loading.py -v
"""

import copy
import dataclasses
import pathlib
import re
import tomllib
import types

import pytest
import torch
from mimo_v2_flash_test_utils import (
    ARCHITECTURE,
    PUBLISHED_CONFIG,
    TINY_CONFIG,
    SingleLoadReference,
    dequantized_weight,
    load_hf_fp8_reference,
    quantize_fp8_block,
    read_tensor,
    reference_dequant,
    write_tiny_checkpoint,
)

from _local_src import src_module, src_package

FOLDER = pathlib.Path(__file__).resolve().parents[2]
config_mod = src_module("config")
factory_mod = src_module("factory")
model_mod = src_module("model")
attention_mod = src_module("attention")
weights_mod = src_module("weights")

MiMoV2FlashConfig = config_mod.MiMoV2FlashConfig
Factory = factory_mod.MiMoV2FlashForCausalLM
CHUNKS = TINY_CONFIG["num_key_value_heads"]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> str:
    return write_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_mimo_loading")))


def _serving_config(**overrides) -> dict:
    """Return the published config as the engine sees it with the serve override."""
    cfg = copy.deepcopy(PUBLISHED_CONFIG)
    cfg["quantization_config"] = {"quant_method": ""}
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
        calls
        == [(ARCHITECTURE, "mimo_v2_flash_neuron.factory:MiMoV2FlashForCausalLM")] * 2
    )


def test_registry_resolves_architecture_to_factory():
    """The registration replaces vLLM's own MiMoV2FlashForCausalLM with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models import registry

    assert registry._TEXT_GENERATION_MODELS[ARCHITECTURE] == (
        "mimo_v2",
        "MiMoV2FlashForCausalLM",
    )
    ModelRegistry.register_model(ARCHITECTURE, Factory)
    assert ARCHITECTURE in ModelRegistry.get_supported_archs()
    assert ModelRegistry.models[ARCHITECTURE].load_model_cls() is Factory


def test_pyproject_entry_point():
    """pyproject.toml declares a unique general-plugin entry point for src/."""
    with open(FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {
        "mimo_v2_flash_neuron": "mimo_v2_flash_neuron.plugin:register"
    }
    setuptools = project["tool"]["setuptools"]
    assert setuptools["package-dir"] == {"mimo_v2_flash_neuron": "src"}
    assert setuptools["packages"] == ["mimo_v2_flash_neuron"]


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
    """from_configs maps the remote-code keys of the published config.json."""
    cfg = MiMoV2FlashConfig.from_configs(PUBLISHED_CONFIG)
    assert cfg.num_hidden_layers == 48
    assert [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"] == [
        0,
        5,
        11,
        17,
        23,
        29,
        35,
        41,
        47,
    ]
    assert cfg.mlp_layer_types == ["dense"] + ["sparse"] * 47
    assert (cfg.head_dim, cfg.v_head_dim, cfg.rotary_dim) == (192, 128, 64)
    assert (cfg.num_key_value_heads, cfg.swa_num_key_value_heads) == (4, 8)
    assert (cfg.rope_theta, cfg.swa_rope_theta) == (5e6, 1e4)
    assert (cfg.n_routed_experts, cfg.num_experts_per_tok) == (256, 8)
    assert cfg.routed_scaling_factor == 1.0 and cfg.norm_topk_prob
    assert cfg.attention_value_scale == pytest.approx(0.707)
    assert cfg.sliding_window == 128 and cfg.rms_norm_eps == 1e-5
    assert cfg.torch_dtype == torch.bfloat16
    assert (cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size) == (
        152576,
        4096,
        16384,
    )


def test_config_from_transformers_config_matches_raw():
    """The transformers MiMoV2FlashConfig gives the same normalized config."""
    from transformers import MiMoV2FlashConfig as HFConfig

    hf_cfg = HFConfig(**PUBLISHED_CONFIG)
    assert MiMoV2FlashConfig.from_configs(hf_cfg) == MiMoV2FlashConfig.from_configs(
        PUBLISHED_CONFIG
    )


def test_head_and_expert_layout_at_tp64():
    """TP 64 gives 1 Q head, 1 KV head and 4 experts on each rank."""
    cfg = MiMoV2FlashConfig.from_configs(PUBLISHED_CONFIG)
    assert factory_mod.supported_tp_sizes(cfg) == [8, 16, 32, 64]
    for layer_idx, n_kv in ((0, 4), (1, 8)):
        attn = attention_mod.MiMoV2FlashAttention(cfg, layer_idx, tp_size=64)
        assert (attn.heads_per_rank, attn.kv_per_rank) == (1, 1)
        assert attn.total_kv_heads == n_kv
        assert tuple(attn.qkv_proj_weight.shape) == (4096, 3 * 256)
        kv_heads = [attn.shard_ranges(r)["kv_head"][0] for r in range(64)]
        assert kv_heads == [r * n_kv // 64 for r in range(64)]
    moe = src_module("moe").MiMoV2FlashMoE(cfg, tp_size=64)
    assert tuple(moe.gate_up_proj.shape) == (4, 4096, 2, 2048)
    assert [moe.expert_range(r) for r in (0, 63)] == [(0, 4), (252, 256)]


# ── Factory ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "override, message",
    [
        ({"quantization_config": PUBLISHED_CONFIG["quantization_config"]}, "FP8"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"scoring_func": "softmax"}, "sigmoid"),
        ({"n_group": 8, "topk_group": 4}, "Group routing"),
        ({"n_shared_experts": 1}, "shared expert"),
        ({"add_swa_attention_sink_bias": False}, "sinks"),
        ({"add_full_attention_sink_bias": True}, "sinks"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "RoPE"),
        ({"torch_dtype": "float16"}, "bfloat16"),
        ({"head_dim": 128}, "head_dim"),
    ],
)
def test_factory_rejects_unsupported_config(override, message):
    """The factory stops a config that the implementation cannot run."""
    with pytest.raises(ValueError, match=message):
        Factory._validate_config(_serving_config(**override), None, 64)


@pytest.mark.parametrize("tp_size", [1, 2, 3, 4, 128])
def test_factory_rejects_unsupported_tp(tp_size):
    """TP degrees that do not shard the heads, the KV heads or the experts fail."""
    with pytest.raises(ValueError):
        Factory._validate_config(_serving_config(), None, tp_size)


def test_factory_accepts_serving_config():
    """The serving config (cleared quantization_config) passes at TP 8 to 64."""
    for tp in (8, 16, 32, 64):
        Factory._validate_config(_serving_config(), None, tp)
    Factory._validate_config(_serving_config(quantization_config={}), None, 64)
    Factory._validate_config(
        _serving_config(), types.SimpleNamespace(quantization="bf16"), 64
    )
    with pytest.raises(ValueError, match="quantization"):
        Factory._validate_config(
            _serving_config(), types.SimpleNamespace(quantization="fp8"), 64
        )


def _vllm_config(dtype=torch.bfloat16, cache_dtype="auto", batched=2048):
    def ns(**kw):
        return types.SimpleNamespace(**kw)

    return ns(
        parallel_config=ns(tensor_parallel_size=64, decode_context_parallel_size=1),
        speculative_config=None,
        cache_config=ns(cache_dtype=cache_dtype),
        model_config=ns(dtype=dtype, max_model_len=2048),
        scheduler_config=ns(max_num_batched_tokens=batched),
    )


def test_factory_engine_checks():
    """dtype, KV cache dtype, chunked prefill without segments, DCP and spec decode."""
    check = Factory._validate_engine_config
    check(None, _vllm_config())
    check(None, None)
    with pytest.raises(ValueError, match="bfloat16"):
        check(None, _vllm_config(dtype=torch.float16))
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        check(None, _vllm_config(cache_dtype="fp8"))
    with pytest.raises(ValueError, match="segmented prefill"):
        check(None, _vllm_config(batched=1024))
    check(
        types.SimpleNamespace(kv_segment_size_buckets=[1024]),
        _vllm_config(batched=1024),
    )
    spec = _vllm_config()
    spec.speculative_config = object()
    with pytest.raises(ValueError, match="speculative decoding"):
        check(None, spec)
    dcp = _vllm_config()
    dcp.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="decode context parallelism"):
        check(None, dcp)


# ── FP8 dequantization ──────────────────────────────────────────────────


def test_fp8_dequant_matches_transformers():
    """The block dequantization equals the transformers FP8 dequantization."""
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize

    torch.manual_seed(0)
    q, scale = quantize_fp8_block(torch.randn(384, 256) * 0.05)
    hf = Fp8Dequantize(None)._dequantize_one
    for dtype in (torch.float32, torch.bfloat16):
        ours = weights_mod.dequantize_fp8_block(q, scale, dtype=dtype)
        assert torch.equal(ours, hf(q, scale, dtype))
        assert torch.equal(ours, reference_dequant(q, scale, dtype, 1))


def test_scale_row_index_of_a_chunk_grid():
    """A grid for each chunk maps the 192-row heads to 128 + 64 rows."""
    index = weights_mod.scale_row_index(torch.arange(768), 768, 8, 128, 4)
    head = torch.cat((torch.zeros(128), torch.ones(64))).long()
    expected = torch.cat([head + 2 * c for c in range(4)])
    assert torch.equal(index, expected)
    continuous = weights_mod.scale_row_index(torch.arange(1536), 1536, 12, 128, 4)
    assert torch.equal(continuous, torch.arange(1536) // 128)
    with pytest.raises(ValueError, match="scale"):
        weights_mod.scale_row_index(torch.arange(768), 768, 7, 128, 4)


def test_tiny_checkpoint_has_a_chunk_grid(tiny_dir):
    """The tiny full-layer k_proj has one grid for each chunk, as published."""
    k = read_tensor(tiny_dir, "model.layers.0.self_attn.k_proj.weight")
    s = read_tensor(tiny_dir, "model.layers.0.self_attn.k_proj.weight_scale_inv")
    assert tuple(k.shape) == (2 * 192, 256)
    assert tuple(s.shape) == (CHUNKS * 2, 2)  # 2 heads of 128 + 64 rows


def test_reader_slice_equals_full_dequant(tiny_dir):
    """A row and column slice that starts inside a block is exact."""
    reader = weights_mod.CheckpointReader(
        tiny_dir, dtype=torch.float32, scale_chunks=CHUNKS
    )
    for name, rows, cols in (
        ("model.layers.1.self_attn.q_proj", (192, 576), (64, 200)),
        ("model.layers.0.self_attn.k_proj", (100, 300), (0, 256)),
    ):
        full = reader.linear(name)
        assert torch.equal(
            full, dequantized_weight(tiny_dir, name, torch.float32, CHUNKS)
        )
        part = reader.linear(name, rows=rows, cols=cols)
        assert torch.equal(part, full[rows[0] : rows[1], cols[0] : cols[1]])
    o_name = "model.layers.1.self_attn.o_proj"
    assert f"{o_name}.weight_scale_inv" not in reader
    assert reader.linear(o_name, cols=(128, 256)).dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hf_fp8_reference_loader(tiny_dir, dtype):
    """The reference loader of the integration test gives the dequantized weights."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(tiny_dir)
    model = load_hf_fp8_reference(tiny_dir, config, dtype)
    params = dict(model.named_parameters())
    for name in (
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.2.self_attn.v_proj",
        "model.layers.0.mlp.down_proj",
    ):
        ref = dequantized_weight(tiny_dir, name, dtype, CHUNKS)
        assert torch.equal(params[f"{name}.weight"], ref), name
    experts = "model.layers.1.mlp.experts"
    gate = dequantized_weight(tiny_dir, f"{experts}.3.gate_proj", dtype, CHUNKS)
    up = dequantized_weight(tiny_dir, f"{experts}.3.up_proj", dtype, CHUNKS)
    down = dequantized_weight(tiny_dir, f"{experts}.3.down_proj", dtype, CHUNKS)
    assert torch.equal(params[f"{experts}.gate_up_proj"][3], torch.cat((gate, up)))
    assert torch.equal(params[f"{experts}.down_proj"][3], down)
    sinks = read_tensor(tiny_dir, "model.layers.1.self_attn.attention_sink_bias")
    assert torch.equal(params["model.layers.1.self_attn.sinks"], sinks.to(dtype))
    bias = dict(model.named_buffers())[
        "model.layers.1.mlp.gate.e_score_correction_bias"
    ]
    assert bias.dtype == torch.float32
    assert not any(k.startswith("model.mtp") for k in model.state_dict())


def test_single_load_reference_casts_like_a_bf16_load(tiny_dir):
    """The in-place cast of the fp32 reference gives the weights of a bf16 load."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(tiny_dir)
    loader = SingleLoadReference()
    fp32 = loader(tiny_dir, torch.float32, config=config)
    fp32_bias = fp32.model.layers[1].mlp.gate.e_score_correction_bias.clone()
    cast = loader(tiny_dir, torch.bfloat16, config=config)
    direct = load_hf_fp8_reference(tiny_dir, config, torch.bfloat16)
    cast_state, direct_state = cast.state_dict(), direct.state_dict()
    assert set(cast_state) == set(direct_state)
    for key, value in direct_state.items():
        assert cast_state[key].dtype == value.dtype, key
        assert torch.equal(cast_state[key], value), key
    bias = cast.model.layers[1].mlp.gate.e_score_correction_bias
    assert bias.dtype == torch.float32 and torch.equal(bias, fp32_bias)


# ── Rank shards ─────────────────────────────────────────────────────────


def _tiny_cfg(dtype=torch.float32):
    return dataclasses.replace(
        MiMoV2FlashConfig.from_configs(TINY_CONFIG), torch_dtype=dtype
    )


@pytest.mark.parametrize("tp", [1, 4])
def test_rank_shards_reconstruct_checkpoint(tiny_dir, tp):
    """Each rank holds its slices of every tensor, in the layouts of the NF ops."""
    cfg = _tiny_cfg()
    d, dv, h = cfg.head_dim, cfg.v_head_dim, cfg.hidden_size
    slot = attention_mod.padded_head_dim(d)
    index = attention_mod.qk_slot_index(d, cfg.rotary_dim, slot)

    def full(name):
        return dequantized_weight(tiny_dir, name, torch.float32, CHUNKS)

    for rank in range(tp):
        model = model_mod.MiMoV2FlashForCausalLM(cfg, tp_state=(None, tp, rank))
        model.load_weights(tiny_dir, "cpu", None)
        vpr = cfg.vocab_size // tp
        rows = slice(rank * vpr, (rank + 1) * vpr)
        assert torch.equal(model.model.embed_weight, full("model.embed_tokens")[rows])
        assert torch.equal(model.lm_head_weight, full("lm_head")[rows])
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            p = f"model.layers.{i}.self_attn"
            hp, kvp = attn.heads_per_rank, attn.kv_per_rank
            q, k, v = full(f"{p}.q_proj"), full(f"{p}.k_proj"), full(f"{p}.v_proj")
            qkv = attn.qkv_proj_weight.t().reshape(hp + 2 * kvp, slot, h)
            h0 = rank * hp
            kv0 = h0 // attn.q_per_kv
            for j in range(hp):
                head = q[(h0 + j) * d : (h0 + j + 1) * d]
                assert torch.equal(qkv[j, index], head)
            for j in range(kvp):
                kh = k[(kv0 + j) * d : (kv0 + j + 1) * d]
                vh = v[(kv0 + j) * dv : (kv0 + j + 1) * dv]
                assert torch.equal(qkv[hp + j, index], kh)
                assert torch.equal(qkv[hp + kvp + j, :dv], vh)
                assert not qkv[hp + kvp + j, dv:].any()
            free = torch.ones(slot, dtype=torch.bool)
            free[index] = False
            assert not qkv[: hp + kvp, free].any()
            o = full(f"{p}.o_proj")
            assert torch.equal(attn.o_proj_weight, o[:, h0 * dv : (h0 + hp) * dv].t())
            if attn.sinks is not None:
                sinks = read_tensor(tiny_dir, f"{p}.attention_sink_bias")
                assert torch.equal(attn.sinks, sinks[h0 : h0 + hp].float())
            mlp = layer.mlp
            m = f"model.layers.{i}.mlp"
            if layer.is_sparse:
                e0, e1 = mlp.expert_range(rank)
                assert e1 - e0 == cfg.n_routed_experts // tp
                for j, e in enumerate(range(e0, e1)):
                    g = full(f"{m}.experts.{e}.gate_proj")
                    u = full(f"{m}.experts.{e}.up_proj")
                    dn = full(f"{m}.experts.{e}.down_proj")
                    assert torch.equal(mlp.gate_up_proj[j, :, 0], g.t())
                    assert torch.equal(mlp.gate_up_proj[j, :, 1], u.t())
                    assert torch.equal(mlp.down_proj[j], dn.t())
                assert torch.equal(mlp.gate_weight, full(f"{m}.gate"))
                bias = read_tensor(tiny_dir, f"{m}.gate.e_score_correction_bias")
                assert mlp.e_score_correction_bias.dtype == torch.float32
                assert torch.equal(mlp.e_score_correction_bias, bias)
            else:
                n = mlp.inter_per_rank
                cols = slice(rank * n, (rank + 1) * n)
                assert torch.equal(
                    mlp.gate_proj_weight, full(f"{m}.gate_proj")[cols].t()
                )
                assert torch.equal(mlp.up_proj_weight, full(f"{m}.up_proj")[cols].t())
                assert torch.equal(
                    mlp.down_proj_weight, full(f"{m}.down_proj")[:, cols].t()
                )


def test_local_checkpoint_dir_keeps_a_local_directory(tiny_dir, monkeypatch):
    """A local directory is used as given, without a Hugging Face Hub call."""
    import huggingface_hub

    def no_hub_call(*args, **kwargs):
        raise AssertionError("snapshot_download was called for a local directory.")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", no_hub_call)
    assert weights_mod.local_checkpoint_dir(tiny_dir, "f" * 40, None) == tiny_dir


def test_load_weights_resolves_a_hub_id_at_the_engine_revision(tiny_dir, monkeypatch):
    """``vllm serve <Hub id> --revision R`` loads the snapshot of R.

    vLLM passes the Hub id to ``load_weights``. The model takes the revision
    from the vLLM config of the worker and the cache directory from the
    engine, and loads the same weights as from the local directory.
    """
    import huggingface_hub
    import vllm.config

    revision = "f" * 40
    calls = []

    def fake_snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return tiny_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    engine_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(revision=revision)
    )
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )

    hub_id = "example-org/example-checkpoint"
    model = model_mod.MiMoV2FlashForCausalLM(_tiny_cfg(), tp_state=(None, 1, 0))
    model.load_weights(hub_id, "cpu", "/hf-cache")
    assert calls == [
        (
            hub_id,
            {
                "revision": revision,
                "cache_dir": "/hf-cache",
                "allow_patterns": ["*.json", "*.safetensors"],
            },
        )
    ]
    local = model_mod.MiMoV2FlashForCausalLM(_tiny_cfg(), tp_state=(None, 1, 0))
    local.load_weights(tiny_dir, "cpu", None)
    assert len(calls) == 1
    expected = dict(local.named_parameters())
    for name, param in model.named_parameters():
        assert torch.equal(param, expected[name]), name


def test_kv_spec_and_bind(tiny_dir):
    """One full-length KV spec for each layer with the 256-channel head slot."""
    model = model_mod.MiMoV2FlashForCausalLM(_tiny_cfg(), tp_state=(None, 4, 0))
    spec = model.get_kv_spec()
    assert [layer.name for layer in spec.layers] == [
        f"layers.{i}.self_attn" for i in range(3)
    ]
    for layer in spec.layers:
        assert (layer.num_kv_heads, layer.head_size) == (1, 256)
        assert layer.sliding_window_size is None
    with pytest.raises(RuntimeError, match="KV cache"):
        model.bind_kv_cache({})
