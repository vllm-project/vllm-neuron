# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Arcee (AFM-4.5B) registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model.
2. ``test_config_parse``: the ``ArceeConfig`` of the pinned ``config.json``
   (read through transformers, and read as raw JSON), YaRN fields included.
3. ``test_factory_refuses_unsupported_config``: the factory refuses the
   options that this implementation does not have.
   ``test_factory_refuses_chunked_prefill_without_segments``: the factory
   refuses a prefill in more than one step when segmented prefill is off.
   ``test_factory_refuses_fp8_kv_cache``: the factory refuses a KV cache dtype
   other than BF16. ``test_factory_reads_the_engine_config``: the factory reads
   those settings from the engine config when the model runner builds it.
4. ``test_tp_size_checks``: the TP sizes that divide the heads and the
   intermediate dim build. Other TP sizes stop with a clear error.
5. ``test_mlp_chunking``: the intermediate dim of each rank splits into equal
   chunks that the prefill MLP kernel accepts.
6. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings use each tensor of the HF model. The HF tensor names come
   from an HF model built on the meta device, so the test needs no download.
7. ``test_chunked_loader_transform``: the MLP chunk loaders rebuild the TP
   shard of each rank. The test uses mock slices.
8. ``test_full_model_load``: a TP 2 and a TP 4 CPU load of a tiny random-weight
   checkpoint through ``load_weights``, checked against slices that the test
   reads from the safetensors file.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/arcee/test/unit/test_loading.py -v
"""

import copy
import json
import math
import os
from functools import partial

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from arcee_test_utils import (
    ARCHITECTURE,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    PINNED_CONFIG,
    TENSORS_PER_LAYER,
    TINY_OVERRIDES,
    TINY_TP,
    TOP_LEVEL_TENSORS,
    checkpoint_weight_map,
    load_hf_config,
    make_tiny_checkpoint,
    read_checkpoint_tensors,
    write_pinned_config,
)


class MockSlice:
    """Mock checkpoint slice with __getitem__ and get_shape."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return self.tensor.shape


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp_group(monkeypatch, world_size: int, rank: int = 0) -> None:
    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_pinned_config(str(tmp_path_factory.mktemp("arcee_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_arcee")))


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_package().ArceeForCausalLM
    plugin = src_module("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls, (
        f"src/__init__.py must export {ARCHITECTURE}."
    )

    # The entry point registers "<package>.factory:<class>". The package name
    # comes from pyproject.toml, so check the module path and the class name.
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [(ARCHITECTURE, "arcee_neuron.factory:ArceeForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'arcee_neuron = "arcee_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"arcee_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================

_GEOMETRY_FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "max_position_embeddings",
    "rms_norm_eps",
    "hidden_act",
    "tie_word_embeddings",
)


def test_config_parse(pinned_config_dir):
    """The ArceeConfig of the pinned config.json has the real geometry and YaRN."""
    config_cls = src_module("config").ArceeConfig
    rotary_cls = src_module("model").ArceeRotaryEmbedding

    raw_rope = PINNED_CONFIG["rope_scaling"]
    from_hf = config_cls.from_configs(load_hf_config(pinned_config_dir), NeuronConfig())
    from_json = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"), NeuronConfig()
    )
    for config in (from_hf, from_json):
        for field in _GEOMETRY_FIELDS:
            assert getattr(config, field) == PINNED_CONFIG[field], field
        assert config.torch_dtype == torch.bfloat16
        assert config.neuron_config is not None
        assert config.rope_theta == pytest.approx(PINNED_CONFIG["rope_theta"])
        assert config.rope_type == "yarn"
        for key in ("factor", "original_max_position_embeddings", "beta_fast"):
            assert config.rope_scaling[key] == raw_rope[key], key

        rotary = rotary_cls(config)
        assert rotary.factor == raw_rope["factor"]
        # No attention_factor and no mscale_all_dim: 0.1 * ln(factor) + 1.
        expected_af = 0.1 * math.log(raw_rope["factor"]) + 1.0
        assert rotary.attention_factor == pytest.approx(expected_af, rel=1e-12)

    # transformers >= 5 moves rope_theta and the scaling into
    # rope_parameters. The config must find both there.
    nested = {
        k: v
        for k, v in PINNED_CONFIG.items()
        if k not in ("rope_theta", "rope_scaling")
    }
    nested["rope_parameters"] = {**raw_rope, "rope_theta": 500.0}
    config = config_cls.from_configs(nested, None)
    assert config.rope_theta == pytest.approx(500.0)
    assert config.rope_type == "yarn"
    assert config.rope_scaling["factor"] == raw_rope["factor"]


# =============================================================================
# 3. Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"hidden_act": "silu"}, "hidden_act"),
        ({"mlp_bias": True}, "mlp_bias"),
        ({"attention_bias": True}, "attention_bias"),
        ({"torch_dtype": torch.float16}, "bfloat16"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
    ],
)
def test_factory_refuses_unsupported_config(pinned_config_dir, override, message):
    factory_cls = src_package().ArceeForCausalLM

    factory_cls._validate_config(load_hf_config(pinned_config_dir), NeuronConfig())

    cfg = copy.deepcopy(load_hf_config(pinned_config_dir))
    for k, v in override.items():
        setattr(cfg, k, v)
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(cfg, NeuronConfig())


def test_factory_refuses_neuron_config_quantization(pinned_config_dir):
    factory_cls = src_package().ArceeForCausalLM
    hf_config = load_hf_config(pinned_config_dir)

    factory_cls._validate_config(hf_config, NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match="quantization"):
        factory_cls._validate_config(hf_config, NeuronConfig(quantization="fp8"))


def test_factory_refuses_unsupported_rope_type():
    factory_cls = src_package().ArceeForCausalLM

    bad = {k: v for k, v in PINNED_CONFIG.items() if k != "rope_scaling"}
    bad["rope_scaling"] = {"rope_type": "linear", "factor": 2.0}
    with pytest.raises(ValueError, match="rope_type"):
        factory_cls._validate_config(bad, NeuronConfig())


@pytest.mark.parametrize(
    "segments, max_num_batched_tokens, max_model_len, refused",
    [
        (None, 4096, 9216, True),
        ([], 4096, 9216, True),
        ([4096], 4096, 9216, False),
        (None, 9216, 9216, False),
        (None, 128, 128, False),
    ],
)
def test_factory_refuses_chunked_prefill_without_segments(
    segments, max_num_batched_tokens: int, max_model_len: int, refused: bool
):
    factory_cls = src_package().ArceeForCausalLM
    neuron_config = NeuronConfig(kv_segment_size_buckets=segments)
    if refused:
        with pytest.raises(ValueError, match="segmented prefill"):
            factory_cls._validate_prefill_config(
                neuron_config, max_num_batched_tokens, max_model_len
            )
    else:
        factory_cls._validate_prefill_config(
            neuron_config, max_num_batched_tokens, max_model_len
        )


def _engine_config(cache_dtype: str = "auto"):
    """The parts of a vLLM engine config that the factory reads."""
    from types import SimpleNamespace

    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        model_config=SimpleNamespace(max_model_len=9216),
    )


def test_factory_reads_the_engine_config(monkeypatch, pinned_config_dir):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().ArceeForCausalLM
    engine_config = _engine_config()
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=4096"):
        factory_cls.from_configs(load_hf_config(pinned_config_dir), NeuronConfig())


@pytest.mark.parametrize(
    "cache_dtype, refused", [("auto", False), ("bfloat16", False), ("fp8", True)]
)
def test_factory_refuses_fp8_kv_cache(cache_dtype: str, refused: bool):
    factory_cls = src_package().ArceeForCausalLM
    neuron_config = NeuronConfig(kv_segment_size_buckets=[4096])
    engine_config = _engine_config(cache_dtype)
    if refused:
        with pytest.raises(ValueError, match="kv_cache_dtype"):
            factory_cls._validate_engine_config(neuron_config, engine_config)
    else:
        factory_cls._validate_engine_config(neuron_config, engine_config)
    # Outside an engine there is nothing to check.
    factory_cls._validate_engine_config(neuron_config, None)


# =============================================================================
# 4. and 5. TP sizes and MLP chunks
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_tp_size_checks(monkeypatch, pinned_config_dir, tp_size: int):
    """TP 1, 2 and 4 divide 20 heads and 18432 MLP columns and build."""
    model_module = src_module("model")
    config = src_module("config").ArceeConfig.from_configs(
        load_hf_config(pinned_config_dir), NeuronConfig()
    )
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        layer = model_module.ArceeDecoderLayer(config, layer_idx=0)
    attn = layer.self_attn
    assert attn.num_attention_heads_per_rank == 20 // tp_size
    assert attn.num_key_value_heads_per_rank == max(1, 4 // tp_size)
    assert attn.qkv_proj_weight.shape == (
        2560,
        (attn.num_attention_heads_per_rank + 2 * attn.num_key_value_heads_per_rank)
        * 128,
    )


@pytest.mark.parametrize("tp_size", [3, 8, 16])
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int):
    """TP 3, 8 and 16 do not divide the 20 attention heads."""
    config = src_module("config").ArceeConfig.from_configs(
        load_hf_config(pinned_config_dir), NeuronConfig()
    )
    _patch_tp_group(monkeypatch, tp_size)
    with pytest.raises(ValueError, match="num_attention_heads"):
        with torch.device("meta"):
            src_module("model").ArceeAttention(config, layer_idx=0)


@pytest.mark.parametrize("tp_size", [5, 10])
def test_tp_size_refused_kv_heads(monkeypatch, pinned_config_dir, tp_size: int):
    """TP 5 and 10 divide the 20 attention heads, but not the 4 KV heads."""
    config = src_module("config").ArceeConfig.from_configs(
        load_hf_config(pinned_config_dir), NeuronConfig()
    )
    _patch_tp_group(monkeypatch, tp_size)
    with pytest.raises(ValueError, match="num_key_value_heads"):
        with torch.device("meta"):
            src_module("model").ArceeAttention(config, layer_idx=0)


@pytest.mark.parametrize(
    "tp_size, num_chunks, chunk_size",
    [(1, 6, 3072), (2, 3, 3072), (4, 2, 2304)],
)
def test_mlp_chunking(monkeypatch, pinned_config_dir, tp_size, num_chunks, chunk_size):
    """The intermediate dim of each rank splits into equal kernel-sized chunks."""
    model_module = src_module("model")
    config = src_module("config").ArceeConfig.from_configs(
        load_hf_config(pinned_config_dir), NeuronConfig()
    )
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        mlp = model_module.ArceeMLP(config)
    assert (mlp.num_chunks, mlp.chunk_size) == (num_chunks, chunk_size)
    assert num_chunks * chunk_size * tp_size == PINNED_CONFIG["intermediate_size"]
    assert chunk_size <= model_module.MLP_MAX_INTERMEDIATE_CHUNK
    for up_name, down_name in mlp.chunk_param_names():
        assert getattr(mlp, up_name).shape == (2560, chunk_size)
        assert getattr(mlp, down_name).shape == (chunk_size, 2560)


# =============================================================================
# 6. Checkpoint mapping coverage
# =============================================================================


# (TP size, MLP chunks per rank) of AFM-4.5B.
@pytest.mark.parametrize("tp_size, mlp_chunks", [(2, 3), (DEVICE_TP, 2)])
def test_checkpoint_mapping_coverage(
    monkeypatch, pinned_config_dir, tp_size: int, mlp_chunks: int
):
    """Each parameter maps to HF tensors. Each HF tensor is used."""
    from transformers import AutoModelForCausalLM

    model_cls = src_module("model").ArceeForCausalLM
    config = src_module("config").ArceeConfig.from_configs(
        load_hf_config(pinned_config_dir), NeuronConfig()
    )
    num_layers = PINNED_CONFIG["num_hidden_layers"]

    # The HF model on meta gives the checkpoint tensor names.
    with torch.device("meta"):
        hf_model = AutoModelForCausalLM.from_config(load_hf_config(pinned_config_dir))
    hf_keys = set(hf_model.state_dict())
    assert len(hf_keys) == TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * num_layers
    assert "lm_head.weight" in hf_keys, "AFM-4.5B has an untied lm_head."

    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        model = model_cls(config)
    mappings = model.weight_mappings()
    param_names = {name for name, _ in model.named_parameters()}

    # The parameters without a mapping load from the key with the same name.
    passthrough = param_names - set(mappings)
    assert passthrough == {
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    }
    assert set(mappings) <= param_names, sorted(set(mappings) - param_names)[:5]

    used = set(passthrough)
    for value in mappings.values():
        used |= set(value if isinstance(value, list) else [value])
    assert used == hf_keys, (
        f"not mapped: {sorted(hf_keys - used)[:5]}, "
        f"not in checkpoint: {sorted(used - hf_keys)[:5]}"
    )

    # Each MLP chunk of a layer reads the same up_proj and down_proj tensor.
    mlp = model.model.layers[0].mlp
    assert mlp.num_chunks == mlp_chunks
    for up_name, down_name in mlp.chunk_param_names():
        assert mappings[f"model.layers.0.mlp.{up_name}"] == (
            "model.layers.0.mlp.up_proj.weight"
        )
        assert mappings[f"model.layers.0.mlp.{down_name}"] == (
            "model.layers.0.mlp.down_proj.weight"
        )


# =============================================================================
# 7. MLP chunk loaders
# =============================================================================


@pytest.mark.parametrize("tp_size, num_chunks", [(2, 3), (4, 2)])
def test_chunked_loader_transform(tp_size: int, num_chunks: int):
    """The chunks of a rank, concatenated, are the TP shard of that rank."""
    loader_fn = src_module("model")._chunked_sharding_weight_loader

    torch.manual_seed(42)
    hidden, inter = 64, 48 * tp_size * num_chunks
    up = torch.randn(inter, hidden, dtype=torch.bfloat16)  # HF [I, H]
    down = torch.randn(hidden, inter, dtype=torch.bfloat16)  # HF [H, I]
    per_rank = inter // tp_size
    chunk = per_rank // num_chunks

    for rank in range(tp_size):
        ups = [
            loader_fn(1, chunk, num_chunks, c, tp_size).load([MockSlice(up)], rank)
            for c in range(num_chunks)
        ]
        downs = [
            loader_fn(0, chunk, num_chunks, c, tp_size).load([MockSlice(down)], rank)
            for c in range(num_chunks)
        ]
        rows = slice(rank * per_rank, (rank + 1) * per_rank)
        torch.testing.assert_close(torch.cat(ups, dim=1), up[rows].t(), rtol=0, atol=0)
        torch.testing.assert_close(
            torch.cat(downs, dim=0), down[:, rows].t(), rtol=0, atol=0
        )


# =============================================================================
# 8. Full-model TP 2 and TP 4 load of the tiny checkpoint
# =============================================================================


def _check_full_model_load(checkpoint: str, device: str) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the counts [checkpoint keys, layers, loaded parameters].
    """
    factory_cls = src_package().ArceeForCausalLM

    rank = dist.get_rank()
    ws = dist.get_world_size()
    hf_config = load_hf_config(checkpoint)
    # The model runner builds the model inside a meta device context and then
    # calls load_weights.
    with torch.device("meta"):
        model = factory_cls.from_configs(hf_config, NeuronConfig())
    model.load_weights(checkpoint, torch.device(device), None)

    params = dict(model.named_parameters())
    problems = {
        "on_meta": [n for n, p in params.items() if p.is_meta],
        "non_bf16": [n for n, p in params.items() if p.dtype != torch.bfloat16],
        "non_finite": [
            n for n, p in params.items() if not torch.isfinite(p.float()).all().item()
        ],
    }
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        raise AssertionError(f"Rank {rank}: the weight load has problems: {problems}")

    # Independent checks: slice the HF tensors here, without the src/ loaders.
    head_dim = hf_config.head_dim
    q_rows = hf_config.num_attention_heads // ws * head_dim
    nkv = hf_config.num_key_value_heads
    if ws >= nkv:
        kv_idx, kv_rows = rank // (ws // nkv), head_dim
    else:
        kv_idx, kv_rows = rank, nkv // ws * head_dim
    inter = hf_config.intermediate_size // ws
    vocab = math.ceil(hf_config.vocab_size / ws)
    prefix = "model.layers.1"
    hf = read_checkpoint_tensors(
        checkpoint,
        [
            f"{prefix}.self_attn.q_proj.weight",
            f"{prefix}.self_attn.k_proj.weight",
            f"{prefix}.self_attn.v_proj.weight",
            f"{prefix}.self_attn.o_proj.weight",
            f"{prefix}.mlp.up_proj.weight",
            f"{prefix}.mlp.down_proj.weight",
            f"{prefix}.input_layernorm.weight",
            f"{prefix}.post_attention_layernorm.weight",
            "model.norm.weight",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ],
    )

    def kv_slice(w: torch.Tensor) -> torch.Tensor:
        return w[kv_idx * kv_rows : (kv_idx + 1) * kv_rows]

    def vocab_slice(w: torch.Tensor) -> torch.Tensor:
        rows = w[rank * vocab : (rank + 1) * vocab]
        # The last rank holds zero padding rows past the vocab.
        return torch.nn.functional.pad(rows, (0, 0, 0, vocab - rows.shape[0]))

    layer = model.model.layers[1]
    mlp = layer.mlp
    expected = {
        "qkv": torch.cat(
            [
                hf[f"{prefix}.self_attn.q_proj.weight"][
                    rank * q_rows : (rank + 1) * q_rows
                ],
                kv_slice(hf[f"{prefix}.self_attn.k_proj.weight"]),
                kv_slice(hf[f"{prefix}.self_attn.v_proj.weight"]),
            ],
            dim=0,
        ).t(),
        "o": hf[f"{prefix}.self_attn.o_proj.weight"][
            :, rank * q_rows : (rank + 1) * q_rows
        ].t(),
        "up": hf[f"{prefix}.mlp.up_proj.weight"][rank * inter : (rank + 1) * inter].t(),
        "down": hf[f"{prefix}.mlp.down_proj.weight"][
            :, rank * inter : (rank + 1) * inter
        ].t(),
        "input_norm": hf[f"{prefix}.input_layernorm.weight"],
        "post_norm": hf[f"{prefix}.post_attention_layernorm.weight"],
        "norm": hf["model.norm.weight"],
        "embed": vocab_slice(hf["model.embed_tokens.weight"]),
        "lm_head": vocab_slice(hf["lm_head.weight"]),
    }
    actual = {
        "qkv": layer.self_attn.qkv_proj_weight,
        "o": layer.self_attn.o_proj_weight,
        "up": torch.cat([getattr(mlp, u) for u, _ in mlp.chunk_param_names()], dim=1),
        "down": torch.cat([getattr(mlp, d) for _, d in mlp.chunk_param_names()], dim=0),
        "input_norm": layer.input_layernorm.weight,
        "post_norm": layer.post_attention_layernorm.weight,
        "norm": model.model.norm.weight,
        "embed": model.model.embed_tokens.weight,
        "lm_head": model.lm_head.weight,
    }
    for name, want in expected.items():
        got = actual[name].detach().cpu()
        if got.shape != want.shape or not torch.equal(got, want):
            raise AssertionError(
                f"Rank {rank}: {name} does not match the checkpoint "
                f"({tuple(got.shape)} vs {tuple(want.shape)})."
            )

    return torch.tensor(
        [len(checkpoint_weight_map(checkpoint)), len(model.model.layers), len(params)],
        dtype=torch.int64,
    )


class _LoadReport(torch.nn.Module):
    """Load the model at construction. Return the counts at each call."""

    def __init__(self, checkpoint: str, device: str):
        super().__init__()
        self.error = None
        self.counts = None
        try:
            self.counts = _check_full_model_load(checkpoint, device)
        except Exception as exc:  # noqa: BLE001 - report at the RUN step
            self.error = exc

    def forward(self):
        if self.error is not None:
            raise self.error
        return self.counts


def _full_model_load(checkpoint: str, device: str) -> torch.nn.Module:
    """Top-level picklable model load for the full-checkpoint test."""
    return _LoadReport(checkpoint, device)


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize(
    "world_size, mlp_chunks",
    [pytest.param(TINY_TP, 2, id="tp2"), pytest.param(DEVICE_TP, 1, id="tp4")],
)
def test_full_model_load(tiny_checkpoint, world_size: int, mlp_chunks: int):
    """Load every layer of the tiny checkpoint at TP 2 and TP 4 through load_weights."""
    from vllm_neuron.utils.executor import MPExecutor

    with open(os.path.join(tiny_checkpoint, "config.json")) as f:
        assert json.load(f)["architectures"] == [ARCHITECTURE]

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint, device="cpu"),
        device="cpu",
    )
    executor.dispatch()
    counts = executor.collect(timeout=COLLECT_TIMEOUT_S)

    num_layers = TINY_OVERRIDES["num_hidden_layers"]
    num_keys = TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * num_layers
    # The fused QKV parameter takes 3 checkpoint keys. The MLP has 2 chunks at
    # TP 2 and 1 at TP 4, and each chunk has an up_proj and a down_proj part.
    params_per_layer = TENSORS_PER_LAYER - 2 + 2 * (mlp_chunks - 1)
    num_params = TOP_LEVEL_TENSORS + params_per_layer * num_layers
    assert len(counts) == world_size
    for rank, c in enumerate(counts):
        c = torch.as_tensor(c).tolist()
        assert c == [num_keys, num_layers, num_params], f"rank {rank}: counts {c}"
