# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration, config, factory and weight-loading tests for MiMo-V2 on CPU.

The tests need no checkpoint download. The config tests use the text decoder
fields of the published ``config.json`` (``PUBLISHED_CONFIG``). The loading
tests write a seeded tiny checkpoint in the published layout (fused FP8
``qkv_proj`` chunks, MXFP4 or FP8 experts) and compare the shards of the
loaders in ``src/`` against the conversion in ``mimo_v2_test_utils``.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/mimo_v2/test/unit/test_loading.py -v
"""

import copy
import dataclasses
import json
import pathlib
import re
import tomllib
import types

import pytest
import torch
from mimo_v2_test_utils import (
    ARCHITECTURE,
    PUBLISHED_CONFIG,
    TINY_CONFIG,
    SingleLoadReference,
    dequantized_weight,
    load_reference,
    quantize_fp8_block,
    read_tensor,
    reference_dequant,
    reference_mxfp4,
    reference_qkv,
    reference_weights,
    split_fused_qkv,
    write_tiny_checkpoint,
)
from transformers import PretrainedConfig

from _local_src import src_module, src_package

FOLDER = pathlib.Path(__file__).resolve().parents[2]
config_mod = src_module("config")
factory_mod = src_module("factory")
model_mod = src_module("model")
attention_mod = src_module("attention")
weights_mod = src_module("weights")

MiMoV2Config = config_mod.MiMoV2Config
Factory = factory_mod.MiMoV2ForCausalLM
CHUNKS = TINY_CONFIG["num_key_value_heads"]
TINY_SHARDS = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> str:
    return write_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_mimo_loading")))


@pytest.fixture(scope="module")
def tiny_fp8_dir(tmp_path_factory) -> str:
    return write_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_mimo_fp8_experts")), expert_format="fp8"
    )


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
    assert calls == [(ARCHITECTURE, "mimo_v2_neuron.factory:MiMoV2ForCausalLM")] * 2


def test_registry_resolves_architecture_to_factory():
    """The registration replaces vLLM's own MiMoV2ForCausalLM with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models import registry

    assert registry._VLLM_MODELS[ARCHITECTURE] == ("mimo_v2", "MiMoV2ForCausalLM")
    ModelRegistry.register_model(ARCHITECTURE, Factory)
    assert ARCHITECTURE in ModelRegistry.get_supported_archs()
    assert ModelRegistry.models[ARCHITECTURE].load_model_cls() is Factory


def test_vllm_needs_the_vision_override_to_keep_the_architecture():
    """vLLM resolves a mimo_v2 config with a vision_config to its Omni class.

    The serve override ``"vision_config": null`` keeps ``MiMoV2ForCausalLM``.
    """
    from vllm.transformers_utils.model_arch_config_convertor import (
        MimoV2ModelArchConfigConvertor,
    )

    with_vision = PretrainedConfig(
        architectures=[ARCHITECTURE], vision_config={"depth": 28}
    )
    MimoV2ModelArchConfigConvertor(with_vision, with_vision)
    assert with_vision.architectures == ["MiMoV2OmniForCausalLM"]
    overridden = PretrainedConfig(architectures=[ARCHITECTURE], vision_config=None)
    MimoV2ModelArchConfigConvertor(overridden, overridden)
    assert overridden.architectures == [ARCHITECTURE]


def test_pyproject_entry_point():
    """pyproject.toml declares a unique general-plugin entry point for src/."""
    with open(FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"mimo_v2_neuron": "mimo_v2_neuron.plugin:register"}
    setuptools = project["tool"]["setuptools"]
    assert setuptools["package-dir"] == {"mimo_v2_neuron": "src"}
    assert setuptools["packages"] == ["mimo_v2_neuron"]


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
    cfg = MiMoV2Config.from_configs(PUBLISHED_CONFIG)
    assert cfg.num_hidden_layers == 48
    full = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    assert full == [0, 5, 11, 17, 23, 29, 35, 41, 47]
    assert cfg.mlp_layer_types == ["dense"] + ["sparse"] * 47
    assert (cfg.head_dim, cfg.v_head_dim, cfg.rotary_dim) == (192, 128, 64)
    assert (cfg.num_key_value_heads, cfg.swa_num_key_value_heads) == (4, 8)
    assert (cfg.rope_theta, cfg.swa_rope_theta) == (1e7, 1e4)
    assert (cfg.n_routed_experts, cfg.num_experts_per_tok) == (256, 8)
    assert cfg.routed_scaling_factor == 1.0 and cfg.norm_topk_prob
    assert cfg.attention_value_scale == pytest.approx(0.707)
    assert cfg.sliding_window == 128 and cfg.rms_norm_eps == 1e-6
    assert cfg.torch_dtype == torch.bfloat16
    assert (cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size) == (
        152576,
        4096,
        16384,
    )


def test_config_from_config_object_and_layer_type_rope_match_raw():
    """A config object, and RoPE parameters keyed by layer type, map the same."""
    raw = MiMoV2Config.from_configs(PUBLISHED_CONFIG)
    obj = PretrainedConfig(**copy.deepcopy(PUBLISHED_CONFIG))
    assert MiMoV2Config.from_configs(obj) == raw
    keyed = copy.deepcopy(PUBLISHED_CONFIG)
    for key in ("rope_theta", "swa_rope_theta", "partial_rotary_factor"):
        keyed.pop(key)
    keyed["rope_parameters"] = {
        "full_attention": {
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.334,
        },
        "sliding_attention": {
            "rope_type": "default",
            "rope_theta": 1e4,
            "partial_rotary_factor": 0.334,
        },
    }
    assert MiMoV2Config.from_configs(keyed) == raw


def test_head_and_expert_layout_at_tp64():
    """TP 64 gives 1 Q head, 1 KV head and 4 experts on each rank."""
    cfg = MiMoV2Config.from_configs(PUBLISHED_CONFIG)
    assert factory_mod.supported_tp_sizes(cfg) == [8, 16, 32, 64]
    for layer_idx, n_kv in ((0, 4), (1, 8)):
        attn = attention_mod.MiMoV2Attention(cfg, layer_idx, tp_size=64)
        assert (attn.heads_per_rank, attn.kv_per_rank) == (1, 1)
        assert (attn.total_heads, attn.total_kv_heads) == (64, n_kv)
        assert tuple(attn.qkv_proj_weight.shape) == (4096, 3 * 256)
        kv_heads = [attn.shard_ranges(r)["kv_head"][0] for r in range(64)]
        assert kv_heads == [r * n_kv // 64 for r in range(64)]
    moe = src_module("moe").MiMoV2MoE(cfg, tp_size=64)
    assert tuple(moe.gate_up_proj.shape) == (4, 4096, 2, 2048)
    assert [moe.expert_range(r) for r in (0, 63)] == [(0, 4), (252, 256)]


# ── Factory ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "override, message",
    [
        ({"quantization_config": PUBLISHED_CONFIG["quantization_config"]}, "MXFP4"),
        ({"attention_projection_layout": "split"}, "fused_qkv"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"scoring_func": "softmax"}, "sigmoid"),
        ({"n_group": 8, "topk_group": 4}, "Group routing"),
        ({"n_shared_experts": 1}, "shared expert"),
        ({"add_swa_attention_sink_bias": False}, "sinks"),
        ({"add_full_attention_sink_bias": True}, "sinks"),
        (
            {
                "rope_parameters": {
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "rope_theta": 1e7,
                }
            },
            "RoPE",
        ),
        ({"dtype": "float16"}, "bfloat16"),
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


def test_factory_takes_the_multimodal_signature(monkeypatch):
    """The runner's text_neuron_config is the neuron config; the encoder one is unused."""
    seen = []
    monkeypatch.setattr(
        Factory,
        "_select_implementation",
        classmethod(lambda cls, hf, nc: seen.append(nc) or "model"),
    )
    text_nc, encoder_nc = object(), object()
    assert (
        Factory.from_configs(
            {}, text_neuron_config=text_nc, encoder_neuron_config=encoder_nc
        )
        == "model"
    )
    assert Factory.from_configs({}, text_nc) == "model"
    assert seen == [text_nc, text_nc]
    with pytest.raises(ValueError, match="Give only one"):
        Factory.from_configs({}, text_nc, text_neuron_config=text_nc)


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


# ── Dequantization ──────────────────────────────────────────────────────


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


def test_mxfp4_dequant_matches_bit_fields_and_plugin_helper():
    """MXFP4 dequantization is exact against the E2M1 bit fields and the plugin helper."""
    from vllm_neuron.model.gpt_oss.weight_loaders_bf16 import (
        _dequantize_mxfp4_to_bf16,
    )

    gen = torch.Generator().manual_seed(0)
    packed = torch.arange(256, dtype=torch.int32).to(torch.uint8).repeat(8, 1)
    packed = packed[:, torch.randperm(256, generator=gen)]
    scales = torch.randint(110, 140, (8, 16), generator=gen).to(torch.uint8)
    for dtype in (torch.float32, torch.bfloat16):
        ours = weights_mod.dequantize_mxfp4(packed, scales, dtype)
        assert ours.shape == (8, 512)
        assert torch.equal(ours, reference_mxfp4(packed, scales, dtype))
    plugin = _dequantize_mxfp4_to_bf16(packed.view(8, 16, 16), scales)
    assert torch.equal(weights_mod.dequantize_mxfp4(packed, scales), plugin)
    with pytest.raises(ValueError, match="do not match"):
        weights_mod.dequantize_mxfp4(packed, scales[:, :8])


def test_scale_row_index_of_the_fused_qkv_grids():
    """The full-layer fused qkv_proj has a grid for each of its 4 chunks."""
    index = weights_mod.scale_row_index(torch.arange(13568), 13568, 108, 128, 4)
    rows = torch.arange(13568)
    assert torch.equal(index, (rows // 3392) * 27 + (rows % 3392) // 128)
    assert index[3391] == 26 and index[3392] == 27
    swa = weights_mod.scale_row_index(torch.arange(14848), 14848, 116, 128, 4)
    assert torch.equal(swa, torch.arange(14848) // 128)
    with pytest.raises(ValueError, match="scale"):
        weights_mod.scale_row_index(torch.arange(768), 768, 7, 128, 4)


@pytest.mark.parametrize("layer, n_kv", [(0, 4), (1, 8)], ids=["full", "sliding"])
def test_fused_qkv_rows_of_each_rank(layer, n_kv):
    """At TP 64 each rank reads its Q head and its KV head from the published layout."""
    d, dv, chunks = 192, 128, 4
    total = 64 * d + n_kv * (d + dv)
    rows = torch.arange(total).float()[:, None]
    q, k, v = split_fused_qkv(rows, 64, n_kv, d, dv, chunks)
    q, k, v = q[:, 0].long(), k[:, 0].long(), v[:, 0].long()
    cfg = MiMoV2Config.from_configs(PUBLISHED_CONFIG)
    attn = attention_mod.MiMoV2Attention(cfg, layer, tp_size=64)
    for rank in range(64):
        r = attn.shard_ranges(rank)
        got = weights_mod.fused_qkv_rows(
            64, n_kv, d, dv, chunks, range(*r["heads"]), range(*r["kv_head"])
        )
        (h0, h1), (kv0, kv1) = r["heads"], r["kv_head"]
        assert torch.equal(got[0], q[h0 * d : h1 * d])
        assert torch.equal(got[1], k[kv0 * d : kv1 * d])
        assert torch.equal(got[2], v[kv0 * dv : kv1 * dv])


def test_tiny_checkpoint_has_the_published_grids(tiny_dir):
    """The tiny fused qkv_proj has a grid for each chunk in the full layer."""
    full = read_tensor(tiny_dir, "model.layers.0.self_attn.qkv_proj.weight")
    full_s = read_tensor(tiny_dir, "model.layers.0.self_attn.qkv_proj.weight_scale_inv")
    assert tuple(full.shape) == (2 * 704, 256)
    assert tuple(full_s.shape) == (2 * 6, 2)  # 704 rows: 5.5 blocks for each chunk
    swa = read_tensor(tiny_dir, "model.layers.1.self_attn.qkv_proj.weight")
    swa_s = read_tensor(tiny_dir, "model.layers.1.self_attn.qkv_proj.weight_scale_inv")
    assert tuple(swa.shape) == (2048, 256) and tuple(swa_s.shape) == (16, 2)
    gate = read_tensor(tiny_dir, "model.layers.1.mlp.experts.0.gate_proj.weight")
    gate_s = read_tensor(
        tiny_dir, "model.layers.1.mlp.experts.0.gate_proj.weight_scale"
    )
    assert gate.dtype == torch.uint8 and tuple(gate.shape) == (128, 128)
    assert gate_s.dtype == torch.uint8 and tuple(gate_s.shape) == (128, 8)


def test_reader_slice_equals_full_dequant(tiny_dir):
    """FP8 and MXFP4 slices, and row-index reads, are exact."""
    reader = weights_mod.CheckpointReader(
        tiny_dir, dtype=torch.float32, scale_chunks=CHUNKS
    )
    for name, rows, cols in (
        ("model.layers.0.self_attn.qkv_proj", (650, 900), (64, 200)),
        ("model.layers.1.self_attn.qkv_proj", (100, 300), (0, 256)),
        ("model.layers.2.mlp.experts.5.down_proj", (17, 200), (32, 96)),
    ):
        full = reader.linear(name)
        assert torch.equal(
            full, dequantized_weight(tiny_dir, name, torch.float32, CHUNKS)
        )
        part = reader.linear(name, rows=rows, cols=cols)
        assert torch.equal(part, full[rows[0] : rows[1], cols[0] : cols[1]])
    name = "model.layers.0.self_attn.qkv_proj"
    index = torch.cat((torch.arange(600, 704), torch.arange(1000, 1100)))
    assert torch.equal(reader.linear_rows(name, index), reader.linear(name)[index])
    with pytest.raises(ValueError, match="group"):
        reader.linear("model.layers.1.mlp.experts.0.up_proj", cols=(16, 64))
    o_name = "model.layers.1.self_attn.o_proj"
    assert reader.linear(o_name, cols=(128, 256)).dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reference_weights(tiny_dir, dtype):
    """The reference reads the plain q, k and v and the exact MXFP4 experts."""
    w = reference_weights(tiny_dir, dtype)
    for layer in range(3):
        q, k, v = reference_qkv(tiny_dir, layer, TINY_CONFIG, dtype)
        p = f"model.layers.{layer}.self_attn"
        assert torch.equal(w[f"{p}.q_proj.weight"], q)
        assert torch.equal(w[f"{p}.k_proj.weight"], k)
        assert torch.equal(w[f"{p}.v_proj.weight"], v)
        assert f"{p}.qkv_proj.weight" not in w
    gate = w["model.layers.2.mlp.experts.3.gate_proj.weight"]
    assert gate.dtype == torch.bfloat16
    ref = dequantized_weight(
        tiny_dir, "model.layers.2.mlp.experts.3.gate_proj", torch.float32, CHUNKS
    )
    assert torch.equal(gate.float(), ref)
    dense = dequantized_weight(tiny_dir, "model.layers.0.mlp.down_proj", dtype, CHUNKS)
    assert torch.equal(w["model.layers.0.mlp.down_proj.weight"], dense)
    assert w["model.layers.1.mlp.gate.e_score_correction_bias"].dtype == dtype
    assert not any(k.startswith(("model.mtp", "visual", "audio", "speech")) for k in w)


def test_single_load_reference_casts_like_a_bf16_load(tiny_dir):
    """The in-place cast of the fp32 reference gives the weights of a bf16 load."""
    loader = SingleLoadReference()
    fp32 = loader(tiny_dir, torch.float32)
    assert fp32.w["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32
    cast = loader(tiny_dir, torch.bfloat16)
    assert cast is fp32
    direct = load_reference(tiny_dir, torch.bfloat16)
    assert set(cast.w) == set(direct.w)
    for key, value in direct.w.items():
        assert cast.w[key].dtype == value.dtype, key
        assert torch.equal(cast.w[key], value), key


# ── Rank shards ─────────────────────────────────────────────────────────


def _tiny_cfg(dtype=torch.float32):
    return dataclasses.replace(
        MiMoV2Config.from_configs(TINY_CONFIG), torch_dtype=dtype
    )


@pytest.mark.parametrize("experts", ["mxfp4", "fp8"])
@pytest.mark.parametrize("tp", [1, 4])
def test_rank_shards_reconstruct_checkpoint(tiny_dir, tiny_fp8_dir, tp, experts):
    """Each rank holds its slices of every tensor, in the layouts of the NF ops."""
    ckpt = tiny_dir if experts == "mxfp4" else tiny_fp8_dir
    cfg = _tiny_cfg()
    d, dv, h = cfg.head_dim, cfg.v_head_dim, cfg.hidden_size
    slot = attention_mod.padded_head_dim(d)
    index = attention_mod.qk_slot_index(d, cfg.rotary_dim, slot)

    def full(name):
        return dequantized_weight(ckpt, name, torch.float32, CHUNKS)

    for rank in range(tp):
        model = model_mod.MiMoV2ForCausalLM(cfg, tp_state=(None, tp, rank))
        model.load_weights(ckpt, "cpu", None)
        vpr = cfg.vocab_size // tp
        rows = slice(rank * vpr, (rank + 1) * vpr)
        assert torch.equal(model.model.embed_weight, full("model.embed_tokens")[rows])
        assert torch.equal(model.lm_head_weight, full("lm_head")[rows])
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            p = f"model.layers.{i}.self_attn"
            hp, kvp = attn.heads_per_rank, attn.kv_per_rank
            q, k, v = reference_qkv(ckpt, i, TINY_CONFIG, torch.float32)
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
                sinks = read_tensor(ckpt, f"{p}.attention_sink_bias")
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
                bias = read_tensor(ckpt, f"{m}.gate.e_score_correction_bias")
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


def test_local_checkpoint_dir_downloads_only_text_decoder_shards(tmp_path, monkeypatch):
    """A Hub id downloads the JSON files and the shards with text decoder tensors."""
    import huggingface_hub

    weight_map = {
        "model.layers.0.input_layernorm.weight": "model_a.safetensors",
        "lm_head.weight": "model_b.safetensors",
        "visual.patch_embed.proj.weight": "model_a.safetensors",
        "model.mtp.layers.0.enorm.weight": "model_mtp.safetensors",
        "audio_encoder.projection.mlp.0.weight": "audio.safetensors",
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    calls = []

    def fake_snapshot_download(repo_id, **kwargs):
        calls.append(kwargs["allow_patterns"])
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert weights_mod.local_checkpoint_dir("org/ckpt", "f" * 40) == str(tmp_path)
    assert calls == [
        ["*.json"],
        ["*.json", "model_a.safetensors", "model_b.safetensors"],
    ]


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
    model = model_mod.MiMoV2ForCausalLM(_tiny_cfg(), tp_state=(None, 1, 0))
    model.load_weights(hub_id, "cpu", "/hf-cache")
    common = {"revision": revision, "cache_dir": "/hf-cache"}
    assert calls == [
        (hub_id, {**common, "allow_patterns": ["*.json"]}),
        (hub_id, {**common, "allow_patterns": ["*.json", *TINY_SHARDS]}),
    ]
    local = model_mod.MiMoV2ForCausalLM(_tiny_cfg(), tp_state=(None, 1, 0))
    local.load_weights(tiny_dir, "cpu", None)
    assert len(calls) == 2
    expected = dict(local.named_parameters())
    for name, param in model.named_parameters():
        assert torch.equal(param, expected[name]), name


def test_kv_spec_and_bind(tiny_dir):
    """One full-length KV spec for each layer with the 256-channel head slot."""
    model = model_mod.MiMoV2ForCausalLM(_tiny_cfg(), tp_state=(None, 4, 0))
    spec = model.get_kv_spec()
    assert [layer.name for layer in spec.layers] == [
        f"layers.{i}.self_attn" for i in range(3)
    ]
    for layer in spec.layers:
        assert (layer.num_kv_heads, layer.head_size) == (1, 256)
        assert layer.sliding_window_size is None
    with pytest.raises(RuntimeError, match="KV cache"):
        model.bind_kv_cache({})
