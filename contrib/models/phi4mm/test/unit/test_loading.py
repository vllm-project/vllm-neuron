# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Phi-4-multimodal text decoder: registration, configuration and loading (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint with the factory, and the factory
   satisfies vLLM's protocol for a text generation model (not a multimodal
   one).
2. ``test_config_parse``: the ``Phi4MMConfig`` of the pinned ``config.json``
   fields, and of the transformers 5 ``rope_parameters`` layout.
3. Factory checks: the factory refuses the options that this implementation
   does not have, a chunked prefill without segmented prefill and a KV cache
   dtype other than BF16, and it selects the LongRoPE factor set from the
   engine's ``max_model_len``.
4. ``test_tp_size_checks`` and ``test_tp_size_refused``: TP 1, 2, 4 and 8
   build; a TP size that splits the heads or the KV heads unevenly stops with
   a clear error.
5. ``test_checkpoint_mapping_coverage``: at TP 8, each parameter maps to a
   key of the pinned ``model.safetensors.index.json``, and the only keys left
   unread are the LoRA adapters and the image and audio encoders.
6. ``test_fused_qkv_permuted_loader`` and ``test_fused_gate_up_loader``: the
   fused loaders rebuild the TP shard of each rank, and a loader built under
   ``torch.device("meta")`` gives CPU data.
7. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint in the real key layout through ``load_weights``, checked
   against slices that the test reads from the safetensors file.

``test_checkpoint_mapping_coverage`` reads the pinned index file (about
200 KB, downloaded once, or read from ``PHI4MM_CHECKPOINT_PATH``). The other
tests need no download. Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/phi4mm/test/unit/test_loading.py -v
"""

import copy
import json
import math
import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from phi4mm_test_utils import (
    ARCHITECTURE,
    BASE_TENSORS_PER_LAYER,
    DEVICE_TP,
    PARAMS_PER_LAYER,
    PINNED_TEXT_CONFIG,
    TINY_OVERRIDES,
    TINY_TP,
    UNMAPPED_KEY_MARKERS,
    checkpoint_tensors,
    make_tiny_checkpoint,
    reference_config,
    resolve_index_file,
)

COLLECT_TIMEOUT_S = 3600.0
HEAD_DIM = 128
ROTARY_DIM = 96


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


def _src_config(**overrides):
    config = dict(PINNED_TEXT_CONFIG)
    config.update(overrides)
    return src_module("config").Phi4MMConfig.from_configs(config, NeuronConfig())


def _hf_config(**overrides) -> SimpleNamespace:
    """The pinned config as an attribute object, as vLLM gives it."""
    values = copy.deepcopy(PINNED_TEXT_CONFIG)
    values["torch_dtype"] = torch.bfloat16
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_phi4mm")))


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_package().Phi4MMForCausalLM
    plugin = src_module("plugin")

    assert PINNED_TEXT_CONFIG["architectures"] == [ARCHITECTURE]
    assert plugin.ARCHITECTURE == ARCHITECTURE
    assert getattr(src_package(), ARCHITECTURE) is factory_cls

    # The entry point registers "<package>.factory:<class>", the lazy string
    # form. The package name comes from pyproject.toml.
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    plugin.register()
    assert calls == [(ARCHITECTURE, "phi4mm_neuron.factory:Phi4MMForCausalLM")] * 2
    pyproject = os.path.join(os.path.dirname(__file__), "..", "..", "pyproject.toml")
    with open(pyproject) as f:
        text = f.read()
    assert 'phi4mm_neuron = "phi4mm_neuron.plugin:register"' in text
    assert 'package-dir = {"phi4mm_neuron" = "src"}' in text
    assert '[project.entry-points."vllm.general_plugins"]' in text

    # vLLM checks the model protocol when the class is registered. The class
    # takes text input only, so vLLM serves it as a text model.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    assert not supports_multimodal(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


def _check_geometry(config) -> None:
    assert (config.hidden_size, config.intermediate_size) == (3072, 8192)
    assert config.num_hidden_layers == 32
    assert (config.num_attention_heads, config.num_key_value_heads) == (24, 8)
    assert (config.head_dim, config.rotary_dim) == (HEAD_DIM, ROTARY_DIM)
    assert config.vocab_size == 200064
    assert config.tie_word_embeddings is True
    assert config.torch_dtype == torch.bfloat16
    assert config.rope_theta == pytest.approx(10000.0)
    assert config.rms_norm_eps == pytest.approx(1e-5)
    assert config.original_max_position_embeddings == 4096
    assert config.max_position_embeddings == 131072
    assert config.rope_type == "longrope"
    scaling = PINNED_TEXT_CONFIG["rope_scaling"]
    assert config.short_factor == [float(x) for x in scaling["short_factor"]]
    assert config.long_factor == [float(x) for x in scaling["long_factor"]]
    # sqrt(1 + ln(131072 / 4096) / ln(4096)) = sqrt(1 + 5 / 12)
    assert config.rope_mscale == pytest.approx(math.sqrt(1 + 5 / 12), rel=1e-12)


def test_config_parse():
    """The Phi4MMConfig of the pinned config.json fields has the real geometry."""
    config_cls = src_module("config").Phi4MMConfig

    from_dict = config_cls.from_configs(PINNED_TEXT_CONFIG, NeuronConfig())
    _check_geometry(from_dict)
    assert from_dict.neuron_config is not None
    assert from_dict.use_long_rope is False
    assert from_dict.rope_factors == from_dict.short_factor
    long = config_cls.from_configs(PINNED_TEXT_CONFIG, None, use_long_rope=True)
    assert long.rope_factors == long.long_factor

    # transformers >= 5 moves the RoPE settings, the partial rotary factor and
    # the original length under rope_parameters, and writes "dtype". The
    # transformers Phi3 config of the same fields has that layout.
    nested = reference_config(PINNED_TEXT_CONFIG).to_dict()
    assert "rope_parameters" in nested
    nested.pop("rope_scaling", None)
    nested.pop("partial_rotary_factor", None)
    nested.pop("original_max_position_embeddings", None)
    nested.pop("rope_theta", None)
    nested.pop("torch_dtype", None)
    nested["dtype"] = "bfloat16"
    _check_geometry(config_cls.from_configs(nested, None))


# =============================================================================
# 3. Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"torch_dtype": torch.float32}, "bfloat16"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ({"attention_bias": True}, "attention_bias"),
        ({"mlp_bias": True}, "mlp_bias"),
        ({"lm_head_bias": True}, "lm_head_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"tie_word_embeddings": False}, "tie_word_embeddings"),
        ({"sliding_window": 2048}, "sliding_window"),
        (
            {"rope_scaling": {"type": "yarn", "factor": 4.0}},
            "rope_type",
        ),
    ],
)
def test_factory_refuses_unsupported_config(override, message):
    factory_cls = src_package().Phi4MMForCausalLM

    factory_cls._validate_config(_hf_config(), NeuronConfig())
    factory_cls._validate_config(dict(PINNED_TEXT_CONFIG), NeuronConfig())
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(_hf_config(**override), NeuronConfig())


def test_factory_refuses_neuron_config_quantization():
    factory_cls = src_package().Phi4MMForCausalLM

    factory_cls._validate_config(_hf_config(), NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match="quantization"):
        factory_cls._validate_config(_hf_config(), NeuronConfig(quantization="fp8"))


@pytest.mark.parametrize(
    "segments, max_num_batched_tokens, max_model_len, refused",
    [
        (None, 2048, 4096, True),
        ([], 2048, 4096, True),
        ([2048], 2048, 4096, False),
        (None, 4096, 4096, False),
        (None, 128, 128, False),
    ],
)
def test_factory_refuses_chunked_prefill_without_segments(
    segments, max_num_batched_tokens: int, max_model_len: int, refused: bool
):
    factory_cls = src_package().Phi4MMForCausalLM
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


def _engine_config(
    cache_dtype: str = "auto",
    max_num_batched_tokens: int = 4096,
    max_model_len: int = 4096,
):
    """The parts of a vLLM engine config that the factory reads."""
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )


@pytest.mark.parametrize(
    "cache_dtype, refused", [("auto", False), ("bfloat16", False), ("fp8", True)]
)
def test_factory_refuses_fp8_kv_cache(cache_dtype: str, refused: bool):
    factory_cls = src_package().Phi4MMForCausalLM
    neuron_config = NeuronConfig()
    engine_config = _engine_config(cache_dtype)
    if refused:
        with pytest.raises(ValueError, match="kv_cache_dtype"):
            factory_cls._validate_engine_config(neuron_config, engine_config)
    else:
        factory_cls._validate_engine_config(neuron_config, engine_config)
    # Outside an engine there is nothing to check.
    factory_cls._validate_engine_config(neuron_config, None)


@pytest.mark.parametrize(
    "max_model_len, use_long_rope", [(None, False), (4096, False), (8192, True)]
)
def test_factory_selects_long_rope_from_engine(
    monkeypatch, max_model_len, use_long_rope: bool
):
    """The factory reads max_model_len from the engine config context."""
    import vllm.config

    factory_cls = src_package().Phi4MMForCausalLM
    engine_config = (
        None
        if max_model_len is None
        else _engine_config(
            max_num_batched_tokens=max_model_len, max_model_len=max_model_len
        )
    )
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = factory_cls.from_configs(_hf_config(), NeuronConfig())
    assert model.config.use_long_rope is use_long_rope
    expected = model.config.long_factor if use_long_rope else model.config.short_factor
    assert model.model.rotary_emb.factors == expected


def test_factory_refuses_chunked_prefill_in_engine(monkeypatch):
    """Inside the engine config context, the factory checks the prefill config."""
    import vllm.config

    factory_cls = src_package().Phi4MMForCausalLM
    engine_config = _engine_config(max_num_batched_tokens=2048)
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=2048"):
        factory_cls.from_configs(_hf_config(), NeuronConfig())


def test_select_long_rope():
    select = src_module("factory").select_long_rope
    assert select({"original_max_position_embeddings": 4096}, 4096) is False
    assert select({"original_max_position_embeddings": 4096}, 4097) is True
    assert select({"original_max_position_embeddings": 4096}, None) is False
    nested = {"rope_parameters": {"original_max_position_embeddings": 4096}}
    assert select(nested, 8192) is True
    assert select({}, 8192) is False


# =============================================================================
# 4. TP sizes
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_tp_size_checks(monkeypatch, tp_size: int):
    """TP 1, 2, 4 and 8 divide 24 Q heads, 8 KV heads, 8192 MLP columns."""
    model_module = src_module("model")
    config = _src_config()
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        layer = model_module.Phi4MMDecoderLayer(config, layer_idx=0)
    attn = layer.self_attn
    assert attn.num_attention_heads_per_rank == 24 // tp_size
    assert attn.num_key_value_heads_per_rank == 8 // tp_size
    qkv_size = (24 // tp_size + 2 * (8 // tp_size)) * HEAD_DIM
    assert attn.qkv_proj_weight.shape == (3072, qkv_size)
    assert attn.o_proj_weight.shape == (24 // tp_size * HEAD_DIM, 3072)
    mlp = layer.mlp
    assert mlp.gate_proj_weight.shape == (3072, 8192 // tp_size)
    assert mlp.up_proj_weight.shape == (3072, 8192 // tp_size)
    assert mlp.down_proj_weight.shape == (8192 // tp_size, 3072)


@pytest.mark.parametrize(
    "tp_size, message",
    [
        (3, "num_key_value_heads"),
        (6, "num_key_value_heads"),
        (12, "num_key_value_heads"),
        (5, "num_attention_heads"),
        (16, "num_attention_heads"),
    ],
)
def test_tp_size_refused(monkeypatch, tp_size: int, message: str):
    """A TP size must divide the Q heads, and divide or be a multiple of the KV heads."""
    config = _src_config()
    _patch_tp_group(monkeypatch, tp_size)
    with pytest.raises(ValueError, match=message):
        with torch.device("meta"):
            src_module("model").Phi4MMAttention(config, layer_idx=0)


def test_kv_head_replicas(monkeypatch):
    """A TP larger than the KV heads gives each rank one replica of a KV head."""
    config = _src_config(
        num_attention_heads=32, num_key_value_heads=4, hidden_size=4096
    )
    _patch_tp_group(monkeypatch, 8)
    with torch.device("meta"):
        attn = src_module("model").Phi4MMAttention(config, layer_idx=0)
    assert attn.num_key_value_heads_per_rank == 1
    assert attn.num_kv_replicas == 2


def test_tp_size_refused_mlp_and_vocab(monkeypatch):
    """The MLP columns and the vocabulary must divide by the TP size."""
    model_module = src_module("model")
    _patch_tp_group(monkeypatch, 8)
    with pytest.raises(ValueError, match="intermediate_size"):
        with torch.device("meta"):
            model_module.Phi4MMMLP(_src_config(intermediate_size=8196))
    with pytest.raises(ValueError, match="vocab_size"):
        with torch.device("meta"):
            model_module.Phi4MMForCausalLM(_src_config(vocab_size=200065))


# =============================================================================
# 5. Checkpoint mapping coverage
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch):
    """At TP 8, each parameter maps to a checkpoint key, and each base key is read."""
    model_cls = src_module("model").Phi4MMForCausalLM
    num_layers = PINNED_TEXT_CONFIG["num_hidden_layers"]

    with open(resolve_index_file()) as f:
        index_keys = set(json.load(f)["weight_map"])

    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = model_cls(_src_config())
    mappings = model.weight_mappings()
    params = dict(model.named_parameters())

    assert len(params) == PARAMS_PER_LAYER * num_layers + 3
    assert set(mappings) == set(params), (
        f"no mapping: {sorted(set(params) - set(mappings))[:5]}, "
        f"no parameter: {sorted(set(mappings) - set(params))[:5]}"
    )
    used = set(mappings.values())
    assert used <= index_keys, f"not in checkpoint: {sorted(used - index_keys)[:5]}"
    assert len(used) == BASE_TENSORS_PER_LAYER * num_layers + 2
    unread = index_keys - used
    assert all(any(m in key for m in UNMAPPED_KEY_MARKERS) for key in unread), (
        f"unread keys that are not adapter or encoder keys: "
        f"{sorted(k for k in unread if not any(m in k for m in UNMAPPED_KEY_MARKERS))[:5]}"
    )
    # The tied LM head reads the embedding, as the checkpoint has no lm_head.
    assert "lm_head.weight" not in index_keys
    assert mappings["lm_head.weight"] == "model.embed_tokens.weight"

    # The per-rank shapes of the TP 8 decoder shards. The embedding and the
    # LM head read the TP group of the process, which this test does not
    # start; test_full_model_load checks their shards at TP 2.
    expected_shapes = {
        "qkv_proj_weight": (3072, (3 + 2) * HEAD_DIM),
        "o_proj_weight": (3 * HEAD_DIM, 3072),
        "gate_proj_weight": (3072, 1024),
        "up_proj_weight": (3072, 1024),
        "down_proj_weight": (1024, 3072),
    }
    for name, param in params.items():
        for suffix, shape in expected_shapes.items():
            if name.endswith(suffix):
                assert tuple(param.shape) == shape, (name, tuple(param.shape))


# =============================================================================
# 6. Fused loaders
# =============================================================================


def _reference_qkv_shard(qkv, rank, tp, num_heads, num_kv_heads, perm):
    """Slice and permute the fused QKV weight of one rank, without src/ code."""
    q_rows = num_heads // tp * HEAD_DIM
    if tp >= num_kv_heads:
        kv_idx, kv_rows = rank // (tp // num_kv_heads), HEAD_DIM
    else:
        kv_idx, kv_rows = rank, num_kv_heads // tp * HEAD_DIM
    q_total = num_heads * HEAD_DIM
    kv_total = num_kv_heads * HEAD_DIM
    q = qkv[rank * q_rows : (rank + 1) * q_rows]
    k = qkv[q_total + kv_idx * kv_rows : q_total + (kv_idx + 1) * kv_rows]
    v = qkv[q_total + kv_total + kv_idx * kv_rows :][:kv_rows]

    def permute_heads(w):
        return w.view(-1, HEAD_DIM, w.shape[-1])[:, perm].reshape(w.shape)

    return torch.cat([permute_heads(q), permute_heads(k), v], dim=0).t()


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_fused_qkv_permuted_loader(tp_size: int):
    """Each rank gets its Q heads and its KV head, in the kernel RoPE layout."""
    model_module = src_module("model")
    num_heads, num_kv_heads, hidden = 24, 8, 16
    perm = model_module.rope_head_permutation(HEAD_DIM, ROTARY_DIM)
    assert sorted(perm) == list(range(HEAD_DIM))

    torch.manual_seed(0)
    qkv = torch.randn((num_heads + 2 * num_kv_heads) * HEAD_DIM, hidden)
    loader = model_module.fused_qkv_permuted_loader(
        num_heads, num_kv_heads, HEAD_DIM, ROTARY_DIM, tp_size
    )
    shards = []
    for rank in range(tp_size):
        got = loader.load([MockSlice(qkv)], rank)
        want = _reference_qkv_shard(qkv, rank, tp_size, num_heads, num_kv_heads, perm)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        shards.append(got)

    # The Q blocks of all ranks hold every Q row of the checkpoint once.
    q_rows = num_heads // tp_size * HEAD_DIM
    inverse = torch.argsort(torch.tensor(perm))
    q_all = torch.cat([s[:, :q_rows].t() for s in shards], dim=0)
    q_all = q_all.view(num_heads, HEAD_DIM, hidden)[:, inverse].reshape(-1, hidden)
    torch.testing.assert_close(q_all, qkv[: num_heads * HEAD_DIM], rtol=0, atol=0)


@pytest.mark.parametrize("tp_size", [1, 2, 8])
def test_fused_gate_up_loader(tp_size: int):
    """Gate is the first half of gate_up_proj, up the second half."""
    model_module = src_module("model")
    inter, hidden = 64, 16
    torch.manual_seed(1)
    gate_up = torch.randn(2 * inter, hidden)
    gate_loader = model_module.fused_gate_up_loader(inter, tp_size, part=0)
    up_loader = model_module.fused_gate_up_loader(inter, tp_size, part=1)
    shard = inter // tp_size
    for rank in range(tp_size):
        rows = slice(rank * shard, (rank + 1) * shard)
        torch.testing.assert_close(
            gate_loader.load([MockSlice(gate_up)], rank),
            gate_up[:inter][rows].t(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            up_loader.load([MockSlice(gate_up)], rank),
            gate_up[inter:][rows].t(),
            rtol=0,
            atol=0,
        )


def test_loaders_built_on_meta_give_cpu_data():
    """A loader built under torch.device("meta") gives the same CPU shard.

    The model runner builds the model, and so its weight loaders, under
    torch.device("meta"). A tensor that a loader made at build time would be
    a meta tensor, and the loaded weight would have no data.
    """
    model_module = src_module("model")
    torch.manual_seed(2)
    qkv = torch.randn((24 + 16) * HEAD_DIM, 16, dtype=torch.bfloat16)
    gate_up = torch.randn(2 * 64, 16, dtype=torch.bfloat16)

    def build():
        return (
            model_module.fused_qkv_permuted_loader(24, 8, HEAD_DIM, ROTARY_DIM, 8),
            model_module.fused_gate_up_loader(64, 8, part=1),
        )

    with torch.device("meta"):
        meta_loaders = build()
    cpu_loaders = build()
    for meta_loader, cpu_loader, weight in zip(
        meta_loaders, cpu_loaders, (qkv, gate_up)
    ):
        for rank in range(8):
            shard = meta_loader.load([MockSlice(weight)], rank)
            assert not shard.is_meta
            assert shard.device.type == "cpu"
            assert torch.isfinite(shard.float()).all()
            torch.testing.assert_close(
                shard, cpu_loader.load([MockSlice(weight)], rank), rtol=0, atol=0
            )


# =============================================================================
# 7. Full-model TP 2 load of the tiny checkpoint
# =============================================================================


def _check_full_model_load(checkpoint: str, device: str) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the counts [checkpoint keys, layers, loaded parameters].
    """
    factory_cls = src_package().Phi4MMForCausalLM
    model_module = src_module("model")

    rank = dist.get_rank()
    ws = dist.get_world_size()
    with open(os.path.join(checkpoint, "config.json")) as f:
        config = json.load(f)
    # The model runner builds the model inside a meta device context and then
    # calls load_weights.
    with torch.device("meta"):
        model = factory_cls.from_configs(config, NeuronConfig())
    model.load_weights(checkpoint, torch.device(device), None)

    params = dict(model.named_parameters())
    problems = {
        "on_meta": [n for n, p in params.items() if p.is_meta],
        "non_bf16": [n for n, p in params.items() if p.dtype != torch.bfloat16],
        "non_finite": [
            n for n, p in params.items() if not torch.isfinite(p.float()).all().item()
        ],
    }
    rotary = model.model.rotary_emb
    if rotary.inv_freq.is_meta or not torch.isfinite(rotary.inv_freq).all():
        problems["rope_inv_freq"] = [str(rotary.inv_freq.device)]
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        raise AssertionError(f"Rank {rank}: the weight load has problems: {problems}")

    # Independent checks: slice the checkpoint tensors here.
    ckpt = checkpoint_tensors(checkpoint)
    n_heads = config["num_attention_heads"]
    n_kv = config["num_key_value_heads"]
    perm = model_module.rope_head_permutation(HEAD_DIM, ROTARY_DIM)
    inter = config["intermediate_size"]
    i_rank = inter // ws
    vocab = config["vocab_size"] // ws
    q_rows = n_heads // ws * HEAD_DIM
    prefix = "model.layers.1"
    gate_up = ckpt[f"{prefix}.mlp.gate_up_proj.base_layer.weight"]
    expected = {
        "qkv": _reference_qkv_shard(
            ckpt[f"{prefix}.self_attn.qkv_proj.base_layer.weight"],
            rank,
            ws,
            n_heads,
            n_kv,
            perm,
        ),
        "o": ckpt[f"{prefix}.self_attn.o_proj.base_layer.weight"][
            :, rank * q_rows : (rank + 1) * q_rows
        ].t(),
        "gate": gate_up[rank * i_rank : (rank + 1) * i_rank].t(),
        "up": gate_up[inter + rank * i_rank : inter + (rank + 1) * i_rank].t(),
        "down": ckpt[f"{prefix}.mlp.down_proj.base_layer.weight"][
            :, rank * i_rank : (rank + 1) * i_rank
        ].t(),
        "input_norm": ckpt[f"{prefix}.input_layernorm.weight"],
        "post_norm": ckpt[f"{prefix}.post_attention_layernorm.weight"],
        "norm": ckpt["model.norm.weight"],
        "embed": ckpt["model.embed_tokens.weight"][rank * vocab : (rank + 1) * vocab],
        "lm_head": ckpt["model.embed_tokens.weight"][rank * vocab : (rank + 1) * vocab],
    }
    layer = model.model.layers[1]
    actual = {
        "qkv": layer.self_attn.qkv_proj_weight,
        "o": layer.self_attn.o_proj_weight,
        "gate": layer.mlp.gate_proj_weight,
        "up": layer.mlp.up_proj_weight,
        "down": layer.mlp.down_proj_weight,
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
        [len(ckpt), len(model.model.layers), len(params)], dtype=torch.int64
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


def test_full_model_load(tiny_checkpoint):
    """Load every layer of the tiny checkpoint at TP 2 through load_weights."""
    from vllm_neuron.utils.executor import MPExecutor

    with open(os.path.join(tiny_checkpoint, "config.json")) as f:
        assert json.load(f)["architectures"] == [ARCHITECTURE]

    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint, device="cpu"),
        device="cpu",
    )
    executor.dispatch()
    counts = executor.collect(timeout=COLLECT_TIMEOUT_S)

    num_layers = TINY_OVERRIDES["num_hidden_layers"]
    # Per layer: 4 base projections with 4 LoRA tensors each, and 2 norms.
    # Plus the embedding, the final norm and one encoder tensor.
    num_keys = (4 * 5 + 2) * num_layers + 3
    num_params = PARAMS_PER_LAYER * num_layers + 3
    assert len(counts) == TINY_TP
    for rank, c in enumerate(counts):
        c = torch.as_tensor(c).tolist()
        assert c == [num_keys, num_layers, num_params], f"rank {rank}: counts {c}"
