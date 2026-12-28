# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""AliceAI registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a hybrid text generation model.
2. ``test_config_parse``: the ``AliceAIConfig`` of the pinned ``config.json``.
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, and
   the serving setups that it does not cover (prefix caching, speculative
   decoding, segmented prefill, a prefill in more than one step, a dtype or a
   KV cache dtype other than BF16, a TP size that does not divide the heads).
4. ``test_rank_geometry``: the heads, the experts and the KV head copy that
   each rank holds at TP 16.
5. ``test_kv_spec_and_state_binding``: one K/V cache for each attention layer
   and one recurrent state (conv history and delta-rule state, float32) for
   each KDA layer at TP 16, the same state page in the class hook that sizes
   the attention block, and ``bind_kv_cache`` on state views carved the way
   the runner carves them.
6. ``test_pinned_checkpoint_layout``: the key layout and the tensor shapes of
   the pinned checkpoint, and the TP 16 parameter shape that each loader
   gives from them.
7. ``test_weight_shards_reconstruct_checkpoint``: each tensor of the tiny
   layout maps to a parameter, and the TP 2 shards of the two ranks rebuild
   each checkpoint tensor.
8. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint through ``load_weights`` in two worker processes, checked
   against the tensors of the safetensors file.
9. ``test_integration_test_pins_the_revision``: the integration test and the
   READMEs pin the same 40-character checkpoint revision.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/alice_ai/test/unit/test_loading.py -v
"""

import dataclasses
import os
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.weight_loader import get_weight_loader

from _local_src import src_module, src_package
from alice_ai_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    HF_REVISION,
    PINNED_ATTENTION_SHAPES,
    PINNED_CONFIG,
    PINNED_GLOBAL_SHAPES,
    PINNED_KDA_SHAPES,
    PINNED_MLP_SHAPES,
    PINNED_RESIDUAL_SHAPES,
    TINY_CONFIG,
    TINY_TP,
    checkpoint_shapes,
    make_tiny_checkpoint,
    tiny_state_dict,
)

_FOLDER = Path(__file__).resolve().parents[2]
COLLECT_TIMEOUT_S = 1800.0


class _MockSlice:
    """The ``safe_open`` slice interface for an in-memory tensor."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def __getitem__(self, index):
        return self._tensor[index]

    def get_shape(self):
        return list(self._tensor.shape)


class FakeTPGroup:
    """The ``get_tp_group()`` fields that the model reads, for one rank."""

    def __init__(self, world_size: int, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp_group(monkeypatch, world_size: int, rank: int = 0) -> None:
    """Give the model code, the embedding and the LM head one TP size and rank."""
    import vllm_neuron.nn.cpl as cpl
    import vllm_neuron.nn.embedding as embedding

    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: FakeTPGroup(world_size, rank)
    )
    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda group=None: world_size,
        get_rank=lambda group=None: rank,
        group=SimpleNamespace(WORLD=None),
        ReduceOp=SimpleNamespace(SUM=None),
    )
    monkeypatch.setattr(cpl, "dist", fake_dist)
    monkeypatch.setattr(embedding, "dist", fake_dist)


def _src_config(source=None):
    source = dict(PINNED_CONFIG) if source is None else source
    return src_module("config").AliceAIConfig.from_configs(source, NeuronConfig())


def _build(monkeypatch, tp_size: int, config=None, rank: int = 0):
    _patch_tp_group(monkeypatch, tp_size, rank)
    with torch.device("meta"):
        return src_module("model").AliceAIForCausalLM(config or _src_config())


def _vllm_config_stub(hf_config, tp_size: int) -> SimpleNamespace:
    """Return the ``vllm_config`` fields that the factory state hooks read."""
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
    )


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_alice_ai")))


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import has_inner_state, is_hybrid
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_package().AliceAIForCausalLM
    plugin = src_module("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls

    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [(ARCHITECTURE, "alice_ai_neuron.factory:AliceAIForCausalLM")]
    pyproject = (_FOLDER / "pyproject.toml").read_text()
    assert 'alice_ai_neuron = "alice_ai_neuron.plugin:register"' in pyproject
    assert '"alice_ai_neuron" = "src"' in pyproject

    # vLLM checks the model protocol, and reads the hybrid interface from the
    # class to give the KDA layers their state pages.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    assert is_hybrid(factory_cls)
    assert has_inner_state(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


def test_config_parse():
    """The AliceAIConfig of the pinned config.json has the real geometry."""
    config = _src_config()
    assert config.vocab_size == 129024
    assert config.hidden_size == 2048
    assert config.num_hidden_layers == 48
    assert (config.num_attention_heads, config.num_key_value_heads) == (16, 2)
    assert config.head_dim == 256 and config.rotary_dim == 64
    assert config.rope_theta == 1000000.0
    assert config.linear_num_key_heads == config.linear_num_value_heads == 32
    assert config.linear_key_head_dim == config.linear_value_head_dim == 128
    assert config.linear_conv_kernel_dim == 4
    assert (config.num_experts, config.num_experts_per_tok) == (512, 10)
    assert config.moe_intermediate_size == 512
    assert config.shared_expert_intermediate_size == 512
    assert config.router_bias_correction is True
    assert config.block_attn_res_block_size == 4
    assert config.layer_types.count("full_attention") == 12
    assert [i for i, t in enumerate(config.layer_types) if t == "full_attention"] == [
        4 * b + 3 for b in range(12)
    ]
    assert config.torch_dtype == torch.bfloat16

    # The same values through the HF config class of the tiny checkpoint.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "alice_ai_test_hf_config", _FOLDER / "test/configuration_alice_ai.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hf_config = module.AliceAIConfig(**PINNED_CONFIG)
    # NeuronConfig holds objects without value equality; compare the rest.
    parsed = dataclasses.replace(_src_config(hf_config), neuron_config=None)
    assert parsed == dataclasses.replace(config, neuron_config=None)


# =============================================================================
# 3. Factory checks
# =============================================================================


def _factory():
    return src_package().AliceAIForCausalLM


@pytest.mark.parametrize(
    "override, message",
    [
        ({"torch_dtype": "float16"}, "dtype"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"layer_types": ["linear_attention"] * 3}, "layer_types list has 3"),
        (
            {"layer_types": ["linear_attention"] * 47 + ["sliding_attention"]},
            "unknown",
        ),
        ({"layer_types": ["linear_attention"] * 48}, "no full_attention"),
        ({"layer_types": ["full_attention"] * 48}, "no linear_attention"),
        ({"linear_num_value_heads": 64}, "KDA key heads"),
        ({"router_score_function": "softmax"}, "Router score function"),
        ({"hidden_act": "gelu"}, "Activation"),
        ({"partial_rotary_factor": 0.2}, "rotary dimension"),
    ],
)
def test_factory_refuses_unsupported_config(override, message):
    with pytest.raises(ValueError, match=message):
        _factory()._validate_config({**PINNED_CONFIG, **override}, None)


def test_factory_accepts_the_pinned_config():
    _factory()._validate_config(dict(PINNED_CONFIG), None)
    _factory()._validate_config(dict(PINNED_CONFIG), NeuronConfig())


def test_factory_refuses_neuron_config_quantization():
    with pytest.raises(ValueError, match="quantization"):
        _factory()._validate_config(
            dict(PINNED_CONFIG), SimpleNamespace(quantization="fp8")
        )


def _engine(**overrides) -> SimpleNamespace:
    """Return the engine config fields that the factory reads."""
    fields = {
        "cache_config": SimpleNamespace(
            cache_dtype="auto", enable_prefix_caching=False
        ),
        "speculative_config": None,
        "model_config": SimpleNamespace(
            dtype=torch.bfloat16, max_model_len=256, hf_config=dict(PINNED_CONFIG)
        ),
        "parallel_config": SimpleNamespace(tensor_parallel_size=DEVICE_TP),
        "scheduler_config": SimpleNamespace(max_num_batched_tokens=256),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "engine, message",
    [
        (
            _engine(
                cache_config=SimpleNamespace(
                    cache_dtype="fp8", enable_prefix_caching=False
                )
            ),
            "kv-cache-dtype",
        ),
        (
            _engine(
                cache_config=SimpleNamespace(
                    cache_dtype="auto", enable_prefix_caching=True
                )
            ),
            "prefix caching",
        ),
        (_engine(speculative_config=SimpleNamespace()), "speculative"),
        (
            _engine(
                model_config=SimpleNamespace(
                    dtype=torch.float16,
                    max_model_len=256,
                    hf_config=dict(PINNED_CONFIG),
                )
            ),
            "bfloat16",
        ),
        (
            _engine(scheduler_config=SimpleNamespace(max_num_batched_tokens=128)),
            "one step",
        ),
        (
            _engine(parallel_config=SimpleNamespace(tensor_parallel_size=3)),
            "tensor parallel size 3",
        ),
    ],
)
def test_factory_refuses_engine_config(engine, message):
    with pytest.raises(ValueError, match=message):
        _factory()._validate_engine_config(NeuronConfig(), engine)


def test_factory_accepts_the_engine_config():
    _factory()._validate_engine_config(NeuronConfig(), _engine())
    # Outside an engine (no config) and in a CPU worker (no model config).
    _factory()._validate_engine_config(None, None)
    _factory()._validate_engine_config(None, SimpleNamespace(cache_config=None))


def test_factory_refuses_segmented_prefill():
    neuron_config = NeuronConfig()
    neuron_config.kv_segment_size_buckets = [512]
    with pytest.raises(ValueError, match="segmented prefill"):
        _factory()._validate_engine_config(neuron_config, _engine())


# =============================================================================
# 4. TP geometry
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_tp_sizes_that_divide_the_heads(tp_size: int):
    src_module("factory").check_tp_size(_src_config(), tp_size)


@pytest.mark.parametrize("tp_size", [3, 32, 64])
def test_tp_sizes_refused(tp_size: int):
    with pytest.raises(ValueError, match="does not divide"):
        src_module("factory").check_tp_size(_src_config(), tp_size)


def test_rank_geometry():
    """TP 16: 1 query head, a copy of its KV head, 2 KDA heads and 32 experts."""
    rank_geometry = src_module("config").rank_geometry
    config = _src_config()
    for rank in range(DEVICE_TP):
        g = rank_geometry(config, DEVICE_TP, rank)
        assert (g.q_heads, g.kv_heads, g.kda_heads) == (1, 1, 2)
        # Query heads 0-7 use KV head 0, heads 8-15 use KV head 1.
        assert g.kv_head_start == rank // 8
        assert (g.local_experts, g.shared_size, g.vocab_per_rank) == (32, 32, 8064)
    g = rank_geometry(config, 2, 1)
    assert (g.q_heads, g.kv_heads, g.kv_head_start, g.kda_heads) == (8, 1, 1, 16)
    g = rank_geometry(config, 1, 0)
    assert (g.q_heads, g.kv_heads, g.kv_head_start, g.kda_heads) == (16, 2, 0, 32)


# =============================================================================
# 5. KV spec and state binding
# =============================================================================


def test_kv_spec_and_state_binding(monkeypatch):
    """TP 16: K/V caches, float32 state pages and the class hook agree."""
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum, MambaSpec

    from vllm_neuron.model.kv_cache import (
        LayerSpec,
        RecurrentLayerSpec,
        carve_mamba_state_views,
    )

    model = _build(monkeypatch, DEVICE_TP, rank=9)
    spec = model.get_kv_spec()
    assert len(spec.layers) == 48
    for i, layer in enumerate(spec.layers):
        if (i + 1) % 4 == 0:
            assert type(layer) is LayerSpec
            assert layer.name == f"layers.{i}.self_attn"
            assert (layer.num_kv_heads, layer.head_size) == (1, 256)
            assert layer.dtype == torch.bfloat16
        else:
            assert isinstance(layer, RecurrentLayerSpec)
            assert layer.name == f"layers.{i}.linear_attn"
            assert layer.state_shapes == ((3, 768), (2, 128, 128))
            assert layer.state_dtypes == (torch.float32, torch.float32)
            assert layer.state_names == ("conv", "recurrent")
            assert layer.state_backend_type == MambaAttentionBackendEnum.GDN_ATTN

    # The class hook that sizes the attention block gives the same page.
    factory_cls = _factory()
    stub = _vllm_config_stub(dict(PINNED_CONFIG), DEVICE_TP)
    hooks = factory_cls.get_mamba_specs_from_config(stub)
    assert len(hooks) == 36
    recurrent = [s for s in spec.layers if isinstance(s, RecurrentLayerSpec)]
    for hook, layer in zip(hooks, recurrent, strict=True):
        assert hook.shapes == layer.state_shapes
        assert hook.dtypes == layer.state_dtypes
        assert hook.mamba_type == layer.state_backend_type
    # A page holds 3 x 768 + 2 x 128 x 128 float32 values.
    assert hooks[0].page_size_bytes == (3 * 768 + 2 * 128 * 128) * 4
    assert factory_cls.get_mamba_state_shape_from_config(stub) == (
        (3, 768),
        (2, 128, 128),
    )
    assert factory_cls.get_mamba_state_dtype_from_config(stub) == (
        torch.float32,
        torch.float32,
    )

    # Bind caches as the runner does: dense K/V per attention layer and state
    # views carved from one raw buffer per KDA layer.
    num_pages = 3
    kv_caches = {}
    for layer in spec.layers:
        if isinstance(layer, RecurrentLayerSpec):
            mamba_spec = MambaSpec(
                block_size=1, shapes=layer.state_shapes, dtypes=layer.state_dtypes
            )
            raw = torch.zeros(num_pages * mamba_spec.page_size_bytes, dtype=torch.int8)
            kv_caches[layer.name] = carve_mamba_state_views(raw, mamba_spec)
        else:
            kv_caches[layer.name] = [
                torch.zeros(num_pages, 1, 160, 256, dtype=torch.bfloat16)
                for _ in range(2)
            ]
    model.bind_kv_cache(kv_caches)
    attn = model.model.layers[3].self_attn
    assert attn.k_cache is kv_caches[attn.layer_name][0]
    assert attn.v_cache is kv_caches[attn.layer_name][1]
    kda = model.model.layers[0].linear_attn
    assert len(kda.state_cache_bases) == 1 and kda.state_cache_layout is not None

    # Wrong caches stop with a clear error.
    bad = dict(kv_caches)
    bad["layers.0.linear_attn"] = [torch.zeros(num_pages, 3, 384)] * 2
    with pytest.raises(ValueError, match="needs"):
        model.bind_kv_cache(bad)
    bad = dict(kv_caches)
    bad[attn.layer_name] = [t.float() for t in kv_caches[attn.layer_name]]
    with pytest.raises(ValueError, match="--kv-cache-dtype"):
        model.bind_kv_cache(bad)
    bad = dict(kv_caches)
    del bad["layers.1.linear_attn"]
    with pytest.raises(KeyError, match="layers.1.linear_attn"):
        model.bind_kv_cache(bad)


# =============================================================================
# 6. Pinned checkpoint layout
# =============================================================================


def test_pinned_checkpoint_layout(monkeypatch):
    """The key layout of the pinned checkpoint, and the TP 16 loader shapes."""
    shapes = checkpoint_shapes(PINNED_CONFIG)
    # 36 KDA layers with 27 tensors, 12 attention layers with 18 tensors, the
    # residual inputs of layers 1-47 and 5 global tensors. The MTP head is
    # left out.
    assert len(shapes) == 36 * 27 + 12 * 18 + 47 * 2 + 5
    expected = dict(PINNED_GLOBAL_SHAPES)
    for name, shape in {**PINNED_MLP_SHAPES, **PINNED_KDA_SHAPES}.items():
        expected[f"model.layers.0.{name}"] = shape
    for name, shape in {
        **PINNED_MLP_SHAPES,
        **PINNED_ATTENTION_SHAPES,
        **PINNED_RESIDUAL_SHAPES,
    }.items():
        expected[f"model.layers.3.{name}"] = shape
    for name, shape in expected.items():
        assert shapes[name] == shape, name
    assert not any(k.startswith("model.layers.0.attn_res") for k in shapes)

    # Each parameter of a TP 16 rank maps to pinned tensors, every pinned
    # tensor is used, and each loader gives the parameter shape.
    model = _build(monkeypatch, DEVICE_TP, rank=9)
    mappings = model.checkpoint_mappings()
    used = set()
    for name, param in model.named_parameters():
        keys = mappings.get(name, name)
        keys = keys if isinstance(keys, list) else [keys]
        assert set(keys) <= set(shapes), f"{name} -> {keys}"
        used.update(keys)
        slices = [_MockSlice(torch.empty(shapes[k], device="meta")) for k in keys]
        tensor = get_weight_loader(param).load(slices, 9)
        assert tuple(tensor.shape) == tuple(param.shape), name
    assert used == set(shapes), sorted(set(shapes) - used)[:5]


# =============================================================================
# 7. Weight mapping and TP shards
# =============================================================================


def test_weight_shards_reconstruct_checkpoint(monkeypatch):
    """Each tensor maps to a parameter, and the TP 2 shards rebuild each tensor."""
    cfg = TINY_CONFIG
    hf = tiny_state_dict(cfg)
    src_cfg = _src_config(dict(cfg))
    shards = []
    used = set()
    for rank in range(TINY_TP):
        rank_model = _build(monkeypatch, TINY_TP, src_cfg, rank)
        maps = rank_model.checkpoint_mappings()
        loaded = {}
        for name, param in rank_model.named_parameters():
            keys = maps.get(name, name)
            keys = keys if isinstance(keys, list) else [keys]
            used.update(keys)
            tensor = get_weight_loader(param).load(
                [_MockSlice(hf[k]) for k in keys], rank
            )
            assert tuple(tensor.shape) == tuple(param.shape), name
            loaded[name] = tensor
        shards.append(loaded)
    assert used == set(hf), sorted(set(hf) - used)[:5]

    def cat(name, dim=0):
        return torch.cat([s[name] for s in shards], dim=dim)

    # Full attention: the [query | gate] rows of the query head of each rank,
    # the one KV head copied on both ranks, and the o_proj columns.
    a = "model.layers.3.self_attn"
    assert torch.equal(cat(f"{a}.q_weight"), hf[f"{a}.q_proj.weight"])
    for s in shards:
        assert torch.equal(s[f"{a}.k_weight"], hf[f"{a}.k_proj.weight"])
        assert torch.equal(s[f"{a}.v_weight"], hf[f"{a}.v_proj.weight"])
        assert torch.equal(s[f"{a}.q_norm_weight"], hf[f"{a}.q_norm.weight"])
    assert torch.equal(cat(f"{a}.o_weight", 1), hf[f"{a}.o_proj.weight"])

    # KDA: the fused [q | k | v] rows and conv taps of the heads of each rank.
    k = "model.layers.0.linear_attn"
    heads = cfg["linear_num_key_heads"] // TINY_TP
    width = heads * cfg["linear_key_head_dim"]
    for part, name in enumerate(("q", "k", "v")):
        rows = slice(part * width, (part + 1) * width)
        assert torch.equal(
            torch.cat([s[f"{k}.qkv_weight"][rows] for s in shards]),
            hf[f"{k}.{name}_proj.weight"],
        )
        assert torch.equal(
            torch.cat([s[f"{k}.conv_weight"][rows] for s in shards]),
            hf[f"{k}.{name}_conv1d.weight"].squeeze(1),
        )
    for ours, theirs in (
        ("f_b_weight", "f_b_proj.weight"),
        ("g_b_weight", "g_b_proj.weight"),
        ("b_weight", "b_proj.weight"),
        ("a_log_bias", "a_log_bias"),
        ("dt_bias", "dt_bias"),
    ):
        assert torch.equal(cat(f"{k}.{ours}"), hf[f"{k}.{theirs}"]), ours
    for ours, theirs in (
        ("f_a_weight", "f_a_proj.weight"),
        ("g_a_weight", "g_a_proj.weight"),
        ("o_norm_weight", "o_norm.weight"),
    ):
        for s in shards:
            assert torch.equal(s[f"{k}.{ours}"], hf[f"{k}.{theirs}"]), ours
    assert torch.equal(cat(f"{k}.o_weight", 1), hf[f"{k}.o_proj.weight"])

    # MoE: the experts of each rank and a slice of the shared expert. The
    # router and the correction bias are on each rank.
    m = "model.layers.5.mlp"
    assert torch.equal(cat(f"{m}.gate_up_proj"), hf[f"{m}.experts.gate_up_proj"])
    assert torch.equal(cat(f"{m}.down_proj"), hf[f"{m}.experts.down_proj"])
    assert torch.equal(
        cat(f"{m}.shared_gate_weight"), hf[f"{m}.shared_expert.gate_proj.weight"]
    )
    assert torch.equal(
        cat(f"{m}.shared_up_weight"), hf[f"{m}.shared_expert.up_proj.weight"]
    )
    assert torch.equal(
        cat(f"{m}.shared_down_weight", 1), hf[f"{m}.shared_expert.down_proj.weight"]
    )
    for s in shards:
        assert torch.equal(s[f"{m}.gate_weight"], hf[f"{m}.gate.weight"])
        assert torch.equal(
            s[f"{m}.e_score_correction_bias"], hf[f"{m}.gate.e_score_correction_bias"]
        )
    # LM head and embedding: the vocabulary rows of each rank.
    assert torch.equal(cat("lm_head.weight"), hf["lm_head.weight"])
    assert torch.equal(
        cat("model.embed_tokens.weight"), hf["model.embed_tokens.weight"]
    )


# =============================================================================
# 8. Full model load
# =============================================================================


def _check_full_model_load(checkpoint: str) -> torch.Tensor:
    """Build one TP rank on CPU, load it, and check it against the file.

    Runs in an ``MPExecutor`` worker, which has the TP process group.
    """
    from safetensors.torch import load_file
    from vllm.distributed.parallel_state import get_tp_group

    rank = get_tp_group().rank_in_group
    with torch.device("meta"):
        model = src_module("model").AliceAIForCausalLM(_src_config(dict(TINY_CONFIG)))
    model.load_weights(checkpoint, torch.device("cpu"), None)
    params = dict(model.named_parameters())
    on_meta = [n for n, p in params.items() if p.is_meta]
    if on_meta:
        raise AssertionError(f"Rank {rank}: parameters on meta: {on_meta[:5]}")
    if any(p.dtype != torch.bfloat16 for p in params.values()):
        raise AssertionError(f"Rank {rank}: a parameter is not bfloat16.")

    hf = load_file(os.path.join(checkpoint, "model.safetensors"))
    vocab = TINY_CONFIG["vocab_size"] // TINY_TP
    experts = TINY_CONFIG["num_experts"] // TINY_TP
    heads = TINY_CONFIG["linear_num_key_heads"] // TINY_TP
    expected = {
        "lm_head": hf["lm_head.weight"][rank * vocab : (rank + 1) * vocab],
        "embed": hf["model.embed_tokens.weight"][rank * vocab : (rank + 1) * vocab],
        "final_norm": hf["model.norm.weight"],
        "a_log_bias": hf["model.layers.4.linear_attn.a_log_bias"][
            rank * heads : (rank + 1) * heads
        ],
        "k_proj": hf["model.layers.7.self_attn.k_proj.weight"],
        "experts": hf["model.layers.6.mlp.experts.down_proj"][
            rank * experts : (rank + 1) * experts
        ],
        "router": hf["model.layers.2.mlp.gate.weight"],
    }
    actual = {
        "lm_head": model.lm_head.weight,
        "embed": model.model.embed_tokens.weight,
        "final_norm": model.model.norm_weight,
        "a_log_bias": model.model.layers[4].linear_attn.a_log_bias,
        "k_proj": model.model.layers[7].self_attn.k_weight,
        "experts": model.model.layers[6].mlp.down_proj,
        "router": model.model.layers[2].mlp.gate_weight,
    }
    for name, want in expected.items():
        got = actual[name].detach().cpu()
        if got.shape != want.shape or not torch.equal(got, want):
            raise AssertionError(
                f"Rank {rank}: {name} does not match the checkpoint "
                f"({tuple(got.shape)} vs {tuple(want.shape)})."
            )
    return torch.tensor([len(hf), len(params)], dtype=torch.int64)


class _LoadReport(torch.nn.Module):
    """Load the model at construction. Return the counts at each call."""

    def __init__(self, checkpoint: str):
        super().__init__()
        self.error = None
        self.counts = None
        try:
            self.counts = _check_full_model_load(checkpoint)
        except Exception as exc:  # noqa: BLE001 - report at the RUN step
            self.error = exc

    def forward(self):
        if self.error is not None:
            raise self.error
        return self.counts


def _full_model_load(checkpoint: str) -> torch.nn.Module:
    """Top-level picklable model load for the full-checkpoint test."""
    return _LoadReport(checkpoint)


@pytest.mark.usefixtures("dist_cleanup")
def test_full_model_load(tiny_checkpoint):
    """Load every layer of the tiny checkpoint at TP 2 through load_weights."""
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint),
        device="cpu",
    )
    executor.dispatch()
    counts = executor.collect(timeout=COLLECT_TIMEOUT_S)

    # 6 KDA layers with 27 tensors, 2 attention layers with 18 tensors, the
    # residual inputs of layers 1-7 and 5 global tensors.
    num_keys = len(checkpoint_shapes(TINY_CONFIG))
    assert num_keys == 6 * 27 + 2 * 18 + 7 * 2 + 5
    # Without its residual inputs, a KDA layer has 23 parameters: the q, k and
    # v projections fill one fused parameter, and so do the three conv
    # weights. An attention layer has 18. Layers 1-7 add their residual
    # inputs, and the model adds the embedding, the final residual pair, the
    # final norm and the LM head.
    num_params = 6 * 23 + 2 * 18 + 7 * 2 + 5
    assert len(counts) == TINY_TP
    for rank_counts in counts:
        assert rank_counts.tolist() == [num_keys, num_params]


# =============================================================================
# 9. Pinned revision
# =============================================================================


def test_integration_test_pins_the_revision():
    """The integration test and both READMEs pin the same 40-hex revision."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    test_text = (_FOLDER / "test/integration/test_model.py").read_text()
    assert f'REVISION = "{HF_REVISION}"' in test_text
    for readme in ("README.md", "src/README.md"):
        assert HF_REVISION in (_FOLDER / readme).read_text(), readme
