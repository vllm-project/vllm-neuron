# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen2 (Qwen2-7B-Instruct) registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model.
2. ``test_config_parse``: the ``Qwen2Config`` of the pinned ``config.json``
   (read through transformers, and read as raw JSON), and a transformers 5
   ``rope_parameters`` layout.
3. ``test_factory_refuses_unsupported_config``: the factory refuses the
   options that this implementation does not have.
   ``test_factory_refuses_chunked_prefill_without_segments``: the factory
   refuses a prefill in more than one step when segmented prefill is off.
   ``test_factory_refuses_fp8_kv_cache``: the factory refuses a KV cache dtype
   other than BF16. ``test_factory_reads_the_engine_config``: the factory reads
   those settings from the engine config when the model runner builds it.
4. ``test_tp_size_checks``: the TP sizes that divide the heads, the
   intermediate dim and the vocabulary build. Other TP sizes stop with a
   clear error.
5. ``test_mlp_chunking``: the intermediate dim of each rank splits into
   aligned chunks that the prefill MLP kernel accepts.
6. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings use each tensor of the HF model. The HF tensor names come
   from an HF model built on the meta device, so the test needs no download.
7. ``test_fused_qkv_bias_loader`` and ``test_mlp_chunk_loader``: the bias and
   MLP chunk loaders rebuild the TP shard of each rank. The tests use mock
   slices.
8. ``test_full_model_load``: a TP 2 and a TP 4 CPU load of a tiny random-weight
   checkpoint through ``load_weights``, checked against slices that the test
   reads from the safetensors file.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/qwen2/test/unit/test_loading.py -v
"""

import copy
import json
import os
from functools import partial

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from qwen2_test_utils import (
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
    return write_pinned_config(str(tmp_path_factory.mktemp("qwen2_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_qwen2")))


def _src_config(pinned_config_dir: str):
    return src_module("config").Qwen2Config.from_configs(
        load_hf_config(pinned_config_dir), NeuronConfig()
    )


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

    factory_cls = src_package().Qwen2ForCausalLM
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
    assert calls == [(ARCHITECTURE, "qwen2_neuron.factory:Qwen2ForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'qwen2_neuron = "qwen2_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"qwen2_neuron" = "src"}' in pyproject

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
    "max_position_embeddings",
    "rms_norm_eps",
    "hidden_act",
    "tie_word_embeddings",
    "use_sliding_window",
)


def test_config_parse(pinned_config_dir):
    """The Qwen2Config of the pinned config.json has the real geometry."""
    config_cls = src_module("config").Qwen2Config

    from_hf = config_cls.from_configs(load_hf_config(pinned_config_dir), NeuronConfig())
    from_json = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"), NeuronConfig()
    )
    for config in (from_hf, from_json):
        for field in _GEOMETRY_FIELDS:
            assert getattr(config, field) == PINNED_CONFIG[field], field
        assert config.head_dim == 128
        assert config.torch_dtype == torch.bfloat16
        assert config.neuron_config is not None
        assert config.rope_theta == pytest.approx(PINNED_CONFIG["rope_theta"])
        assert config.rope_type == "default"

    # transformers >= 5 moves rope_theta into rope_parameters and writes
    # "dtype". The config must find both there.
    nested = {
        k: v for k, v in PINNED_CONFIG.items() if k not in ("rope_theta", "torch_dtype")
    }
    nested["rope_parameters"] = {"rope_type": "default", "rope_theta": 500.0}
    nested["dtype"] = "bfloat16"
    config = config_cls.from_configs(nested, None)
    assert config.rope_theta == pytest.approx(500.0)
    assert config.rope_type == "default"
    assert config.torch_dtype == torch.bfloat16


# =============================================================================
# 3. Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"torch_dtype": torch.float16}, "bfloat16"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"use_sliding_window": True}, "sliding window"),
        ({"layer_types": ["sliding_attention"] * 28}, "sliding window"),
        ({"tie_word_embeddings": True}, "tied word embeddings"),
        (
            {"rope_parameters": {"rope_type": "yarn", "factor": 4.0}},
            "rope_type",
        ),
    ],
)
def test_factory_refuses_unsupported_config(pinned_config_dir, override, message):
    factory_cls = src_package().Qwen2ForCausalLM

    factory_cls._validate_config(load_hf_config(pinned_config_dir), NeuronConfig())

    cfg = copy.deepcopy(load_hf_config(pinned_config_dir))
    for k, v in override.items():
        setattr(cfg, k, v)
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(cfg, NeuronConfig())


def test_factory_refuses_rope_scaling_in_raw_config():
    """A raw config.json with a YaRN ``rope_scaling`` entry is refused."""
    factory_cls = src_package().Qwen2ForCausalLM

    bad = dict(PINNED_CONFIG)
    bad["rope_scaling"] = {
        "type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 32768,
    }
    with pytest.raises(ValueError, match="rope_type"):
        factory_cls._validate_config(bad, NeuronConfig())


def test_factory_refuses_neuron_config_quantization(pinned_config_dir):
    factory_cls = src_package().Qwen2ForCausalLM
    hf_config = load_hf_config(pinned_config_dir)

    factory_cls._validate_config(hf_config, NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match="quantization"):
        factory_cls._validate_config(hf_config, NeuronConfig(quantization="fp8"))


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
    factory_cls = src_package().Qwen2ForCausalLM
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


def _engine_config(cache_dtype: str = "auto", max_num_batched_tokens: int = 9216):
    """The parts of a vLLM engine config that the factory reads."""
    from types import SimpleNamespace

    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        model_config=SimpleNamespace(max_model_len=9216),
    )


def test_factory_reads_the_engine_config(monkeypatch, pinned_config_dir):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().Qwen2ForCausalLM
    engine_config = _engine_config(max_num_batched_tokens=4096)
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=4096"):
        factory_cls.from_configs(load_hf_config(pinned_config_dir), NeuronConfig())


@pytest.mark.parametrize(
    "cache_dtype, refused", [("auto", False), ("bfloat16", False), ("fp8", True)]
)
def test_factory_refuses_fp8_kv_cache(cache_dtype: str, refused: bool):
    factory_cls = src_package().Qwen2ForCausalLM
    neuron_config = NeuronConfig()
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
    """TP 1, 2 and 4 divide 28 Q heads, 4 KV heads and 18944 MLP columns."""
    model_module = src_module("model")
    config = _src_config(pinned_config_dir)
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        layer = model_module.Qwen2DecoderLayer(config, layer_idx=0)
    attn = layer.self_attn
    assert attn.num_attention_heads_per_rank == 28 // tp_size
    assert attn.num_key_value_heads_per_rank == max(1, 4 // tp_size)
    qkv_size = (
        attn.num_attention_heads_per_rank + 2 * attn.num_key_value_heads_per_rank
    ) * 128
    assert attn.qkv_proj_weight.shape == (3584, qkv_size)
    assert attn.qkv_proj_bias.shape == (qkv_size,)
    assert attn.o_proj_weight.shape == (28 // tp_size * 128, 3584)


@pytest.mark.parametrize("tp_size", [3, 8, 16])
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int):
    """TP 3, 8 and 16 do not divide the 28 attention heads."""
    config = _src_config(pinned_config_dir)
    _patch_tp_group(monkeypatch, tp_size)
    with pytest.raises(ValueError, match="num_attention_heads"):
        with torch.device("meta"):
            src_module("model").Qwen2Attention(config, layer_idx=0)


@pytest.mark.parametrize("tp_size", [7, 14])
def test_tp_size_refused_kv_heads(monkeypatch, pinned_config_dir, tp_size: int):
    """TP 7 and 14 divide the 28 attention heads, but not the 4 KV heads."""
    config = _src_config(pinned_config_dir)
    _patch_tp_group(monkeypatch, tp_size)
    with pytest.raises(ValueError, match="num_key_value_heads"):
        with torch.device("meta"):
            src_module("model").Qwen2Attention(config, layer_idx=0)


def test_tp_size_refused_mlp(monkeypatch, pinned_config_dir):
    """TP 28 splits the heads, but not the 18944 MLP columns."""
    config = _src_config(pinned_config_dir)
    _patch_tp_group(monkeypatch, 28)
    with pytest.raises(ValueError, match="intermediate_size"):
        with torch.device("meta"):
            src_module("model").Qwen2MLP(config)


def test_vocab_not_divisible_refused(monkeypatch, pinned_config_dir):
    """A vocabulary that is not a multiple of the TP size is refused."""
    config = _src_config(pinned_config_dir)
    config.vocab_size = 151646
    _patch_tp_group(monkeypatch, 4)
    with pytest.raises(ValueError, match="vocabulary size"):
        with torch.device("meta"):
            src_module("model").Qwen2ForCausalLM(config)


@pytest.mark.parametrize(
    "tp_size, chunks",
    [
        (1, [3840, 3840, 3840, 3712, 3712]),
        (2, [3200, 3200, 3072]),
        (4, [2432, 2304]),
    ],
)
def test_mlp_chunking(monkeypatch, pinned_config_dir, tp_size, chunks):
    """The intermediate dim of each rank splits into aligned kernel-sized chunks."""
    model_module = src_module("model")
    config = _src_config(pinned_config_dir)
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        mlp = model_module.Qwen2MLP(config)
    assert mlp.chunk_sizes == chunks
    assert sum(chunks) * tp_size == PINNED_CONFIG["intermediate_size"]
    for i, size in enumerate(chunks):
        assert size <= model_module.MLP_MAX_CHUNK_SIZE
        assert size % model_module.MLP_CHUNK_ALIGN == 0
        assert mlp.gate_proj_weights[i].shape == (3584, size)
        assert mlp.up_proj_weights[i].shape == (3584, size)
        assert mlp.down_proj_weights[i].shape == (size, 3584)


def test_mlp_chunk_sizes_refuse_unaligned():
    with pytest.raises(ValueError, match="multiple of 128"):
        src_module("model").mlp_chunk_sizes(4736 + 64)


# =============================================================================
# 6. Checkpoint mapping coverage
# =============================================================================


# (TP size, MLP chunks per rank) of Qwen2-7B-Instruct.
@pytest.mark.parametrize("tp_size, mlp_chunks", [(2, 3), (DEVICE_TP, 2)])
def test_checkpoint_mapping_coverage(
    monkeypatch, pinned_config_dir, tp_size: int, mlp_chunks: int
):
    """Each parameter maps to HF tensors. Each HF tensor is used."""
    from transformers import AutoModelForCausalLM

    model_cls = src_module("model").Qwen2ForCausalLM
    config = _src_config(pinned_config_dir)
    num_layers = PINNED_CONFIG["num_hidden_layers"]

    # The HF model on meta gives the checkpoint tensor names.
    with torch.device("meta"):
        hf_model = AutoModelForCausalLM.from_config(load_hf_config(pinned_config_dir))
    hf_keys = set(hf_model.state_dict())
    assert len(hf_keys) == TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * num_layers
    assert "lm_head.weight" in hf_keys, "Qwen2-7B-Instruct has an untied lm_head."
    assert "model.layers.0.self_attn.q_proj.bias" in hf_keys

    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        model = model_cls(config)
    mappings = model.weight_mappings()
    param_names = {name for name, _ in model.named_parameters()}

    assert set(mappings) == param_names, (
        f"no mapping: {sorted(param_names - set(mappings))[:5]}, "
        f"no parameter: {sorted(set(mappings) - param_names)[:5]}"
    )
    used = set()
    for value in mappings.values():
        used |= set(value if isinstance(value, list) else [value])
    assert used == hf_keys, (
        f"not mapped: {sorted(hf_keys - used)[:5]}, "
        f"not in checkpoint: {sorted(used - hf_keys)[:5]}"
    )

    # Each MLP chunk of a layer reads the same gate, up and down tensors.
    mlp = model.model.layers[0].mlp
    assert len(mlp.chunk_sizes) == mlp_chunks
    for i in range(mlp_chunks):
        for proj in ("gate", "up", "down"):
            assert mappings[f"model.layers.0.mlp.{proj}_proj_weights.{i}"] == (
                f"model.layers.0.mlp.{proj}_proj.weight"
            )
    assert mappings["model.layers.0.self_attn.qkv_proj_bias"] == [
        "model.layers.0.self_attn.q_proj.bias",
        "model.layers.0.self_attn.k_proj.bias",
        "model.layers.0.self_attn.v_proj.bias",
    ]


# =============================================================================
# 7. Bias and MLP chunk loaders
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, num_kv_heads", [(4, 4), (2, 4), (8, 4)], ids=["tp4", "tp2", "tp8"]
)
def test_fused_qkv_bias_loader(tp_size: int, num_kv_heads: int):
    """Each rank gets its Q bias and the bias of the KV head that it holds."""
    loader_fn = src_module("model").fused_qkv_bias_loader

    head_dim, num_heads = 4, 8
    q = torch.arange(num_heads * head_dim, dtype=torch.float32)
    k = 1000 + torch.arange(num_kv_heads * head_dim, dtype=torch.float32)
    v = 2000 + torch.arange(num_kv_heads * head_dim, dtype=torch.float32)
    q_size = num_heads // tp_size * head_dim
    kv_heads_per_rank = max(1, num_kv_heads // tp_size)
    kv_size = kv_heads_per_rank * head_dim
    replicas = max(1, tp_size // num_kv_heads)
    loader = loader_fn(q_size, kv_size, tp_size, num_kv_replicas=replicas)

    for rank in range(tp_size):
        got = loader.load([MockSlice(q), MockSlice(k), MockSlice(v)], rank)
        kv_rank = rank // replicas
        want = torch.cat(
            [
                q[rank * q_size : (rank + 1) * q_size],
                k[kv_rank * kv_size : (kv_rank + 1) * kv_size],
                v[kv_rank * kv_size : (kv_rank + 1) * kv_size],
            ]
        )
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_mlp_chunk_loader(tp_size: int):
    """The chunks of a rank, concatenated, are the TP shard of that rank."""
    model_module = src_module("model")

    torch.manual_seed(42)
    hidden = 64
    per_rank = 4736  # Qwen2-7B at TP 4: chunks of 2432 and 2304.
    inter = per_rank * tp_size
    chunks = model_module.mlp_chunk_sizes(per_rank)
    gate = torch.randn(inter, hidden, dtype=torch.bfloat16)  # HF [I, H]
    down = torch.randn(hidden, inter, dtype=torch.bfloat16)  # HF [H, I]

    for rank in range(tp_size):
        gates, downs, offset = [], [], 0
        for size in chunks:
            gates.append(
                model_module.mlp_chunk_loader(1, per_rank, offset, size, tp_size).load(
                    [MockSlice(gate)], rank
                )
            )
            downs.append(
                model_module.mlp_chunk_loader(0, per_rank, offset, size, tp_size).load(
                    [MockSlice(down)], rank
                )
            )
            offset += size
        rows = slice(rank * per_rank, (rank + 1) * per_rank)
        torch.testing.assert_close(
            torch.cat(gates, dim=1), gate[rows].t(), rtol=0, atol=0
        )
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
    factory_cls = src_package().Qwen2ForCausalLM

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
    head_dim = hf_config.hidden_size // hf_config.num_attention_heads
    q_rows = hf_config.num_attention_heads // ws * head_dim
    nkv = hf_config.num_key_value_heads
    if ws >= nkv:
        kv_idx, kv_rows = rank // (ws // nkv), head_dim
    else:
        kv_idx, kv_rows = rank, nkv // ws * head_dim
    inter = hf_config.intermediate_size // ws
    vocab = hf_config.vocab_size // ws
    prefix = "model.layers.1"
    names = [
        f"{prefix}.self_attn.{proj}_proj.{kind}"
        for proj in ("q", "k", "v")
        for kind in ("weight", "bias")
    ] + [
        f"{prefix}.self_attn.o_proj.weight",
        f"{prefix}.mlp.gate_proj.weight",
        f"{prefix}.mlp.up_proj.weight",
        f"{prefix}.mlp.down_proj.weight",
        f"{prefix}.input_layernorm.weight",
        f"{prefix}.post_attention_layernorm.weight",
        "model.norm.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
    ]
    hf = read_checkpoint_tensors(checkpoint, names)

    def kv_slice(w: torch.Tensor) -> torch.Tensor:
        return w[kv_idx * kv_rows : (kv_idx + 1) * kv_rows]

    def q_slice(w: torch.Tensor) -> torch.Tensor:
        return w[rank * q_rows : (rank + 1) * q_rows]

    layer = model.model.layers[1]
    mlp = layer.mlp
    attn = f"{prefix}.self_attn"
    expected = {
        "qkv": torch.cat(
            [
                q_slice(hf[f"{attn}.q_proj.weight"]),
                kv_slice(hf[f"{attn}.k_proj.weight"]),
                kv_slice(hf[f"{attn}.v_proj.weight"]),
            ],
            dim=0,
        ).t(),
        "qkv_bias": torch.cat(
            [
                q_slice(hf[f"{attn}.q_proj.bias"]),
                kv_slice(hf[f"{attn}.k_proj.bias"]),
                kv_slice(hf[f"{attn}.v_proj.bias"]),
            ]
        ),
        "o": hf[f"{attn}.o_proj.weight"][:, rank * q_rows : (rank + 1) * q_rows].t(),
        "gate": hf[f"{prefix}.mlp.gate_proj.weight"][
            rank * inter : (rank + 1) * inter
        ].t(),
        "up": hf[f"{prefix}.mlp.up_proj.weight"][rank * inter : (rank + 1) * inter].t(),
        "down": hf[f"{prefix}.mlp.down_proj.weight"][
            :, rank * inter : (rank + 1) * inter
        ].t(),
        "input_norm": hf[f"{prefix}.input_layernorm.weight"],
        "post_norm": hf[f"{prefix}.post_attention_layernorm.weight"],
        "norm": hf["model.norm.weight"],
        "embed": hf["model.embed_tokens.weight"][rank * vocab : (rank + 1) * vocab],
        "lm_head": hf["lm_head.weight"][rank * vocab : (rank + 1) * vocab],
    }
    actual = {
        "qkv": layer.self_attn.qkv_proj_weight,
        "qkv_bias": layer.self_attn.qkv_proj_bias,
        "o": layer.self_attn.o_proj_weight,
        "gate": torch.cat(list(mlp.gate_proj_weights), dim=1),
        "up": torch.cat(list(mlp.up_proj_weights), dim=1),
        "down": torch.cat(list(mlp.down_proj_weights), dim=0),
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
    [pytest.param(TINY_TP, 3, id="tp2"), pytest.param(DEVICE_TP, 2, id="tp4")],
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
    # Per layer: the fused QKV weight and the fused QKV bias take 3 checkpoint
    # keys each, the O projection and the 2 RMSNorms 1 each, and the MLP has 3
    # parameters (gate, up, down) for each chunk: 3 at TP 2 and 2 at TP 4.
    params_per_layer = 2 + 1 + 2 + 3 * mlp_chunks
    num_params = TOP_LEVEL_TENSORS + params_per_layer * num_layers
    assert len(counts) == world_size
    for rank, c in enumerate(counts):
        c = torch.as_tensor(c).tolist()
        assert c == [num_keys, num_layers, num_params], f"rank {rank}: counts {c}"
