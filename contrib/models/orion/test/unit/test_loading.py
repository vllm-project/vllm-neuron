# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Orion registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model.
2. ``test_checkpoint_is_pinned_revision``: the metadata of the pinned
   revision has the ``config.json`` that the tests copy, and the weight index
   has the expected tensors in two ``.bin`` shards.
   ``test_tokenizer_loads_with_remote_code``: the remote tokenizer code runs on
   the installed transformers, and it decodes every id that the model scores.
3. ``test_config_parse``: the ``OrionConfig`` of the pinned config, read as
   raw JSON, as a dict and through the remote config code (transformers 5
   writes the plain RoPE as a settings dict).
4. ``test_factory_refuses_unsupported_config`` and the engine-config tests:
   the factory refuses the options that this implementation does not have,
   among them a prefill in more than one step without segmented prefill.
5. ``test_attention_head_split`` and the TP size tests: the TP sizes that
   divide the heads, the intermediate dim and the vocabulary and leave 2 or
   more KV heads on each rank build. Other TP sizes stop with a clear error.
6. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings use each tensor of the pinned weight index except the
   RoPE inv_freq buffers.
7. ``test_bin_checkpoint_reader``: the ``.bin`` reader of ``src/`` reads a
   sharded checkpoint by its index, gives slices of the stored tensors, and
   reports missing and unused keys.
8. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint through ``load_weights``, checked against slices that the test
   reads from the ``.bin`` files with ``torch.load``.

The tests read the metadata of the pinned revision (about 3 MB, downloaded
from the HuggingFace hub unless ``ORION_CHECKPOINT_PATH`` is set). No Neuron
hardware is needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/orion/test/unit/test_loading.py -v
"""

import copy
import json
import os
import re
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from orion_test_utils import (
    ARCHITECTURE,
    BIN_INDEX,
    CHECKPOINT_TOTAL_SIZE,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    HF_REVISION,
    INV_FREQ_SUFFIX,
    PINNED_CONFIG,
    TENSORS_PER_LAYER,
    TINY_OVERRIDES,
    TINY_TP,
    TOP_LEVEL_TENSORS,
    load_remote_config,
    load_tokenizer,
    make_tiny_checkpoint,
    metadata_path,
    read_checkpoint_tensors,
    read_raw_config,
    read_weight_index,
)

NUM_LAYERS = PINNED_CONFIG["num_hidden_layers"]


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
def metadata_dir() -> str:
    return metadata_path()


@pytest.fixture(scope="module")
def remote_config(metadata_dir):
    return load_remote_config(metadata_dir)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_orion")))


def _src_config():
    return src_module("config").OrionConfig.from_configs(
        copy.deepcopy(PINNED_CONFIG), NeuronConfig()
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

    factory_cls = src_package().OrionForCausalLM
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
    assert calls == [(ARCHITECTURE, "orion_neuron.factory:OrionForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'orion_neuron = "orion_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"orion_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


# =============================================================================
# 2. Pinned checkpoint and tokenizer
# =============================================================================


def test_checkpoint_is_pinned_revision(metadata_dir):
    """The pinned revision has the config and the tensors that the tests expect."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    assert read_raw_config(metadata_dir) == PINNED_CONFIG

    index = read_weight_index(metadata_dir)
    assert index["metadata"]["total_size"] == CHECKPOINT_TOTAL_SIZE
    weight_map = index["weight_map"]
    assert len(weight_map) == TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * NUM_LAYERS
    assert sorted(set(weight_map.values())) == [
        "pytorch_model-00001-of-00002.bin",
        "pytorch_model-00002-of-00002.bin",
    ]
    keys = set(weight_map)
    assert "lm_head.weight" in keys, "The checkpoint has an untied lm_head."
    assert {"model.norm.weight", "model.norm.bias"} <= keys
    biases = {k for k in keys if k.endswith(".bias")}
    assert all("layernorm" in k or k == "model.norm.bias" for k in biases), (
        "Only the LayerNorms have a bias."
    )

    # The integration test pins the same revision.
    with open(os.path.join(os.path.dirname(__file__), "../orion_test_utils.py")) as f:
        assert f'HF_REVISION = "{HF_REVISION}"' in f.read()


def test_tokenizer_loads_with_remote_code(metadata_dir):
    """The remote tokenizer runs on the installed transformers.

    It decodes all ``vocab_size`` ids that the model scores, and it adds no
    BOS token (``add_bos_token`` is False in the tokenizer config).
    """
    tokenizer = load_tokenizer(metadata_dir)
    assert type(tokenizer).__name__ == "OrionTokenizer"
    assert len(tokenizer) == PINNED_CONFIG["vocab_size"]
    assert tokenizer.vocab_size == PINNED_CONFIG["vocab_size"]

    ids = tokenizer("The color of the sky is")["input_ids"]
    assert PINNED_CONFIG["bos_token_id"] not in ids
    assert tokenizer.decode(ids, skip_special_tokens=True) == "The color of the sky is"


# =============================================================================
# 3. Config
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
    "pretraining_tp",
    "tie_word_embeddings",
)


def test_config_parse(metadata_dir, remote_config):
    """The OrionConfig of the pinned config has the real geometry."""
    config_cls = src_module("config").OrionConfig

    from_json = config_cls.from_configs(
        os.path.join(metadata_dir, "config.json"), NeuronConfig()
    )
    from_dict = config_cls.from_configs(copy.deepcopy(PINNED_CONFIG), NeuronConfig())
    from_remote = config_cls.from_configs(remote_config, NeuronConfig())
    for config in (from_json, from_dict, from_remote):
        for field in _GEOMETRY_FIELDS:
            assert getattr(config, field) == PINNED_CONFIG[field], field
        assert config.head_dim == 128
        assert config.torch_dtype == torch.bfloat16
        assert config.neuron_config is not None
        assert config.rope_theta == pytest.approx(10000.0)
        assert config.rope_scaling is None
        assert config.attention_bias is False

    # transformers 5 writes the plain RoPE as a settings dict, under
    # rope_scaling and rope_parameters, and the dtype as "dtype".
    assert remote_config.rope_scaling == {"rope_theta": 10000.0, "rope_type": "default"}
    nested = {
        k: v
        for k, v in PINNED_CONFIG.items()
        if k not in ("rope_theta", "rope_scaling", "torch_dtype")
    }
    nested["rope_parameters"] = {"rope_type": "default", "rope_theta": 20000.0}
    nested["dtype"] = "bfloat16"
    config = config_cls.from_configs(nested, None)
    assert config.rope_theta == pytest.approx(20000.0)
    assert config.rope_scaling is None
    assert config.torch_dtype == torch.bfloat16

    # A real scaling stays, so that the factory can refuse it.
    scaled = dict(nested)
    scaled["rope_parameters"] = {
        "rope_type": "dynamic",
        "factor": 2.0,
        "rope_theta": 10000.0,
    }
    config = config_cls.from_configs(scaled, None)
    assert config.rope_scaling == {"rope_type": "dynamic", "factor": 2.0}


# =============================================================================
# 4. Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"torch_dtype": torch.float16}, "bfloat16"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"tie_word_embeddings": True}, "untied"),
        ({"pretraining_tp": 2}, "pretraining_tp"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "rope_scaling"),
        ({"rope_scaling": {"rope_type": "dynamic", "factor": 2.0}}, "rope_scaling"),
        ({"rope_scaling": {"rope_type": "default", "factor": 2.0}}, "rope_scaling"),
    ],
)
def test_factory_refuses_unsupported_config(remote_config, override, message):
    factory_cls = src_package().OrionForCausalLM

    factory_cls._validate_config(remote_config, NeuronConfig())

    cfg = copy.deepcopy(remote_config)
    for k, v in override.items():
        setattr(cfg, k, v)
    if "rope_scaling" in override:
        # transformers 5 reads RoPE from rope_parameters.
        cfg.rope_parameters = {**override["rope_scaling"], "rope_theta": 10000.0}
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(cfg, NeuronConfig())

    # The raw config.json form gives the same answer.
    raw = copy.deepcopy(PINNED_CONFIG)
    raw.update(
        {
            k: (str(v).split(".")[-1] if k == "torch_dtype" else v)
            for k, v in override.items()
        }
    )
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(raw, NeuronConfig())


def test_factory_accepts_plain_rope_forms(remote_config):
    """The plain RoPE forms of transformers 4 and 5 pass the factory."""
    factory_cls = src_package().OrionForCausalLM
    for rope in (
        None,
        {"rope_type": "default", "rope_theta": 10000.0},
        {"type": "default"},
    ):
        raw = {**copy.deepcopy(PINNED_CONFIG), "rope_scaling": rope}
        factory_cls._validate_config(raw, NeuronConfig())
    cfg = copy.deepcopy(remote_config)
    cfg.rope_scaling = None
    cfg.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
    factory_cls._validate_config(cfg, NeuronConfig())


@pytest.mark.parametrize(
    "neuron_config, message",
    [
        (NeuronConfig(quantization="fp8"), "quantization"),
        (NeuronConfig(attention_dp_size=2), "attention_dp_size"),
        (NeuronConfig(mlp_dp_size=2), "mlp_dp_size"),
        (NeuronConfig(embedding_dp_size=2), "embedding_dp_size"),
        (NeuronConfig(lm_head_dp_size=2), "lm_head_dp_size"),
        (NeuronConfig(fp8_packed_kv=True), "fp8_packed_kv"),
    ],
)
def test_factory_refuses_neuron_config(remote_config, neuron_config, message):
    factory_cls = src_package().OrionForCausalLM

    factory_cls._validate_config(remote_config, NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(remote_config, neuron_config)


def _engine_config(
    cache_dtype: str = "auto",
    max_num_batched_tokens: int = 4096,
    max_model_len: int = 4096,
    dcp_size: int = 1,
):
    """The parts of a vLLM engine config that the factory reads."""
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp_size),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )


@pytest.mark.parametrize(
    "engine_kwargs, message",
    [
        ({}, None),
        ({"cache_dtype": "bfloat16"}, None),
        ({"cache_dtype": "fp8"}, "kv_cache_dtype"),
        ({"dcp_size": 2}, "decode context parallelism"),
        ({"max_model_len": 4096, "max_num_batched_tokens": 2048}, "segmented prefill"),
    ],
)
def test_factory_checks_engine_config(engine_kwargs, message):
    """The factory checks the KV cache dtype, DCP and the prefill steps."""
    factory_cls = src_package().OrionForCausalLM
    engine_config = _engine_config(**engine_kwargs)
    if message is None:
        factory_cls._validate_engine_config(NeuronConfig(), engine_config)
    else:
        with pytest.raises(ValueError, match=message):
            factory_cls._validate_engine_config(NeuronConfig(), engine_config)
    # Outside an engine there is nothing to check.
    factory_cls._validate_engine_config(NeuronConfig(), None)


@pytest.mark.parametrize(
    "segments, max_num_batched_tokens, max_model_len, refused",
    [
        (None, 2048, 4096, True),
        ([], 2048, 4096, True),
        ([2048], 2048, 4096, False),
        (None, 4096, 4096, False),
    ],
)
def test_factory_refuses_chunked_prefill_without_segments(
    segments, max_num_batched_tokens: int, max_model_len: int, refused: bool
):
    factory_cls = src_package().OrionForCausalLM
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


def test_factory_reads_the_engine_config(monkeypatch, remote_config):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().OrionForCausalLM
    engine_config = _engine_config(max_model_len=4096, max_num_batched_tokens=2048)
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=2048"):
        factory_cls.from_configs(remote_config, NeuronConfig())


# =============================================================================
# 5. TP sizes
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, expected",
    [(1, (40, 40)), (2, (20, 20)), (4, (10, 10)), (8, (5, 5)), (20, (2, 2))],
)
def test_attention_head_split(tp_size: int, expected: tuple[int, int]):
    """40 query heads and 40 KV heads: (Q heads per rank, KV heads per rank)."""
    assert src_module("model").attention_head_split(40, 40, tp_size) == expected


@pytest.mark.parametrize(
    "tp_size, message",
    [
        (3, "num_attention_heads"),
        (16, "num_attention_heads"),
        (40, "2 or more"),
    ],
)
def test_attention_head_split_refused(tp_size: int, message: str):
    with pytest.raises(ValueError, match=message):
        src_module("model").attention_head_split(40, 40, tp_size)


@pytest.mark.parametrize("tp_size", [2, 4, DEVICE_TP])
def test_tp_size_checks(monkeypatch, tp_size: int):
    """TP 2, 4 and 8 build a decoder layer with the expected weight shapes."""
    model_module = src_module("model")
    config = _src_config()
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        layer = model_module.OrionDecoderLayer(config, layer_idx=0)
    attn = layer.self_attn
    heads = 40 // tp_size
    assert attn.num_attention_heads_per_rank == heads
    assert attn.num_key_value_heads_per_rank == heads
    assert attn.num_key_value_groups == 1
    assert attn.qkv_proj_weight.shape == (5120, 3 * heads * 128)
    assert attn.o_proj_weight.shape == (heads * 128, 5120)
    inter = 15360 // tp_size
    assert layer.mlp.gate_proj_weight.shape == (5120, inter)
    assert layer.mlp.up_proj_weight.shape == (5120, inter)
    assert layer.mlp.down_proj_weight.shape == (inter, 5120)
    for norm in (layer.input_layernorm, layer.post_attention_layernorm):
        assert norm.weight.shape == norm.bias.shape == (5120,)


def test_tp_size_refused_mlp(monkeypatch):
    """An intermediate size that the TP size does not divide is refused."""
    config = _src_config()
    config.intermediate_size = 15360 + 2
    _patch_tp_group(monkeypatch, 4)
    with pytest.raises(ValueError, match="intermediate_size"):
        with torch.device("meta"):
            src_module("model").OrionMLP(config)


def test_vocab_not_divisible_refused(monkeypatch):
    """TP 5 divides the heads, but not the 84608-entry vocabulary."""
    config = _src_config()
    _patch_tp_group(monkeypatch, 5)
    with pytest.raises(ValueError, match="vocab_size"):
        with torch.device("meta"):
            src_module("model").OrionForCausalLM(config)


# =============================================================================
# 6. Checkpoint mapping coverage
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch, metadata_dir):
    """Each parameter maps to checkpoint tensors. Each checkpoint tensor is used."""
    model_cls = src_module("model").OrionForCausalLM
    checkpoint_keys = set(read_weight_index(metadata_dir)["weight_map"])

    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = model_cls(_src_config())
    mappings = model.checkpoint_mappings()
    param_names = {name for name, _ in model.named_parameters()}

    # Parameters without a mapping load from the checkpoint key of the same name.
    direct = param_names - set(mappings)
    norms = {
        f"model.layers.{i}.{norm}.{p}"
        for i in range(NUM_LAYERS)
        for norm in ("input_layernorm", "post_attention_layernorm")
        for p in ("weight", "bias")
    }
    assert (
        direct
        == {
            "model.embed_tokens.weight",
            "model.norm.weight",
            "model.norm.bias",
            "lm_head.weight",
        }
        | norms
    )
    assert set(mappings) <= param_names, sorted(set(mappings) - param_names)[:5]

    used = set(direct)
    for value in mappings.values():
        used |= set(value if isinstance(value, list) else [value])
    inv_freq = {k for k in checkpoint_keys if k.endswith(INV_FREQ_SUFFIX)}
    assert len(inv_freq) == NUM_LAYERS
    assert used == checkpoint_keys - inv_freq, (
        f"not mapped: {sorted(checkpoint_keys - inv_freq - used)[:5]}, "
        f"not in checkpoint: {sorted(used - checkpoint_keys)[:5]}"
    )
    assert len(model.model.layers) == NUM_LAYERS


# =============================================================================
# 7. The .bin reader
# =============================================================================


def test_bin_checkpoint_reader(tmp_path):
    """TorchBinCheckpoint reads a sharded .bin checkpoint by its index."""
    from vllm_neuron.utils.weight_loader import (
        set_weight_loader,
        sharding_weight_loader,
    )

    bin_checkpoint = src_module("bin_checkpoint")
    torch.manual_seed(42)
    shard1 = {
        "a.weight": torch.randn(16, 8, dtype=torch.bfloat16),
        "b.bias": torch.randn(8, dtype=torch.bfloat16),
    }
    shard2 = {
        "c.weight": torch.randn(16, 8, dtype=torch.bfloat16),
        "x.rotary_emb.inv_freq": torch.ones(4),
    }
    names = ["pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"]
    torch.save(shard1, tmp_path / names[0])
    torch.save(shard2, tmp_path / names[1])
    weight_map = {k: names[0] for k in shard1} | {k: names[1] for k in shard2}
    (tmp_path / BIN_INDEX).write_text(json.dumps({"weight_map": weight_map}))
    # A training file next to the weights is not a weight shard.
    (tmp_path / "training_args.bin").write_bytes(b"not a state dict")

    assert bin_checkpoint.bin_file_names(str(tmp_path)) == names
    assert bin_checkpoint.resolve_checkpoint_dir(str(tmp_path), None, None) == str(
        tmp_path
    )
    ckpt = bin_checkpoint.TorchBinCheckpoint(str(tmp_path))
    assert ckpt.get_tensor_names() == set(weight_map)
    sl = ckpt.get_slice("a.weight")
    assert sl.get_shape() == [16, 8]
    assert torch.equal(sl[4:8, :], shard1["a.weight"][4:8, :])

    # rank 1 of 2 gets rows 8..15 of the mapped tensor.
    model = torch.nn.Module()
    model.w = torch.nn.Parameter(torch.empty(8, 8, dtype=torch.bfloat16))
    model.b = torch.nn.Parameter(torch.empty(8, dtype=torch.bfloat16))
    set_weight_loader(
        model.w,
        sharding_weight_loader(
            shard_dim=0, shard_size=8, num_shards=2, is_storage_transposed=False
        ),
    )
    result = ckpt.load_sharded(1, model, {"w": "c.weight", "b": "b.bias"}, "cpu")
    assert torch.equal(result.state_dict["w"], shard2["c.weight"][8:16])
    assert torch.equal(result.state_dict["b"], shard1["b.bias"])
    assert result.missing_keys == []
    assert result.unexpected_keys == ["a.weight", "x.rotary_emb.inv_freq"]

    with pytest.raises(RuntimeError, match="not found"):
        ckpt.load_sharded(0, model, {"w": "missing.weight", "b": "b.bias"}, "cpu")
    result = ckpt.load_sharded(
        0, model, {"w": "missing.weight", "b": "b.bias"}, "cpu", strict=False
    )
    assert result.missing_keys == ["w"]

    # Without an index, the reader takes every pytorch_model*.bin file.
    (tmp_path / BIN_INDEX).unlink()
    assert bin_checkpoint.bin_file_names(str(tmp_path)) == names
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="pytorch_model"):
        bin_checkpoint.TorchBinCheckpoint(str(empty))


# =============================================================================
# 8. Full-model TP 2 load of the tiny checkpoint
# =============================================================================


def _check_full_model_load(checkpoint: str, device: str) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the counts [checkpoint keys, layers, loaded parameters].
    """
    factory_cls = src_package().OrionForCausalLM

    rank = dist.get_rank()
    ws = dist.get_world_size()
    raw = read_raw_config(checkpoint)
    # The model runner builds the model inside a meta device context and then
    # calls load_weights.
    with torch.device("meta"):
        model = factory_cls.from_configs(
            os.path.join(checkpoint, "config.json"), NeuronConfig()
        )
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
    head_dim = raw["hidden_size"] // raw["num_attention_heads"]
    q_rows = raw["num_attention_heads"] // ws * head_dim
    kv_rows = raw["num_key_value_heads"] // ws * head_dim
    inter = raw["intermediate_size"] // ws
    vocab = raw["vocab_size"] // ws
    prefix = "model.layers.1"
    norms = [
        f"{prefix}.{norm}.{p}"
        for norm in ("input_layernorm", "post_attention_layernorm")
        for p in ("weight", "bias")
    ]
    names = (
        [f"{prefix}.self_attn.{proj}_proj.weight" for proj in ("q", "k", "v", "o")]
        + [
            f"{prefix}.mlp.gate_proj.weight",
            f"{prefix}.mlp.up_proj.weight",
            f"{prefix}.mlp.down_proj.weight",
        ]
        + norms
        + [
            "model.norm.weight",
            "model.norm.bias",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ]
    )
    hf = read_checkpoint_tensors(checkpoint, names)

    def rows(w: torch.Tensor, n: int) -> torch.Tensor:
        return w[rank * n : (rank + 1) * n]

    layer = model.model.layers[1]
    attn = f"{prefix}.self_attn"
    expected = {
        "qkv": torch.cat(
            [
                rows(hf[f"{attn}.q_proj.weight"], q_rows),
                rows(hf[f"{attn}.k_proj.weight"], kv_rows),
                rows(hf[f"{attn}.v_proj.weight"], kv_rows),
            ],
            dim=0,
        ).t(),
        "o": hf[f"{attn}.o_proj.weight"][:, rank * q_rows : (rank + 1) * q_rows].t(),
        "gate": rows(hf[f"{prefix}.mlp.gate_proj.weight"], inter).t(),
        "up": rows(hf[f"{prefix}.mlp.up_proj.weight"], inter).t(),
        "down": hf[f"{prefix}.mlp.down_proj.weight"][
            :, rank * inter : (rank + 1) * inter
        ].t(),
        "input_norm_w": hf[norms[0]],
        "input_norm_b": hf[norms[1]],
        "post_norm_w": hf[norms[2]],
        "post_norm_b": hf[norms[3]],
        "norm_w": hf["model.norm.weight"],
        "norm_b": hf["model.norm.bias"],
        "embed": rows(hf["model.embed_tokens.weight"], vocab),
        "lm_head": rows(hf["lm_head.weight"], vocab),
    }
    actual = {
        "qkv": layer.self_attn.qkv_proj_weight,
        "o": layer.self_attn.o_proj_weight,
        "gate": layer.mlp.gate_proj_weight,
        "up": layer.mlp.up_proj_weight,
        "down": layer.mlp.down_proj_weight,
        "input_norm_w": layer.input_layernorm.weight,
        "input_norm_b": layer.input_layernorm.bias,
        "post_norm_w": layer.post_attention_layernorm.weight,
        "post_norm_b": layer.post_attention_layernorm.bias,
        "norm_w": model.model.norm.weight,
        "norm_b": model.model.norm.bias,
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
        [
            len(read_weight_index(checkpoint)["weight_map"]),
            len(model.model.layers),
            len(params),
        ],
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
    num_keys = TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * num_layers
    # Per layer: the fused QKV weight, the O projection, the gate, up and down
    # projections and the weight and bias of 2 LayerNorms. Outside the layers:
    # the embedding, the final LayerNorm weight and bias and the LM head.
    num_params = TOP_LEVEL_TENSORS + 9 * num_layers
    assert len(counts) == TINY_TP
    for rank, c in enumerate(counts):
        c = torch.as_tensor(c).tolist()
        assert c == [num_keys, num_layers, num_params], f"rank {rank}: counts {c}"
