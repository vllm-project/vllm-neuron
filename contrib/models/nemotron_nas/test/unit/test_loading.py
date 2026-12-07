# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Nemotron-NAS registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model.
2. ``test_config_parse``: the ``NemotronNasConfig`` of the pinned
   ``config.json`` (as a dict, as a JSON file, in the transformers 5
   ``rope_parameters`` layout, and with ``BlockConfig``-style dataclasses) has
   the per-layer geometry of ``block_configs`` and the Llama-3 RoPE fields.
3. The factory checks: ``test_factory_refuses_unsupported_config`` (dtype,
   quantization, activation, biases, RoPE type and the block features that the
   implementation does not have), ``test_factory_refuses_neuron_config_quantization``,
   ``test_factory_refuses_chunked_prefill_without_segments``,
   ``test_factory_refuses_fp8_kv_cache`` and
   ``test_factory_reads_the_engine_config``.
4. ``test_construction_and_kv_spec``: the full model on the meta device at TP
   8, 16, 32 and 64: the per-rank shapes, the KV head replicas and the KV spec
   (one cache per attention layer). ``test_tp_size_refused``: TP sizes that
   give more than one KV head per rank, or that do not divide the heads, stop
   with a clear error.
5. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings use each tensor of the 568-tensor checkpoint once.
6. ``test_full_model_load``: a TP 2 and a TP 4 CPU load of a tiny random-weight
   checkpoint through ``load_weights``, checked against slices that the test
   reads from the safetensors file. ``test_load_weights_refuses_unused_layer_tensor``:
   a checkpoint tensor that no parameter uses stops the load.
7. ``test_checkpoint_revision_is_pinned``: the tests and the README pin the
   same 40-character revision.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/nemotron_nas/test/unit/test_loading.py -v
"""

import copy
import dataclasses
import os
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from nemotron_nas_test_utils import (
    ARCHITECTURE,
    CHECKPOINT_TENSORS,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    HF_REVISION,
    NO_OP_ATTENTION_LAYERS,
    NUM_ATTENTION_LAYERS,
    PINNED_CONFIG,
    PINNED_INTERMEDIATE_SIZES,
    TINY_CONFIG,
    CheckpointReader,
    expected_rank_shards,
    hf_tensor_names,
    load_config_dict,
    make_tiny_checkpoint,
    reference_layer_geometry,
    write_pinned_config,
)

FOLDER = Path(__file__).resolve().parents[2]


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


def _config(hf_config=None):
    config_cls = src_module("config").NemotronNasConfig
    return config_cls.from_configs(
        PINNED_CONFIG if hf_config is None else hf_config, NeuronConfig()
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

    factory_cls = src_package().DeciLMForCausalLM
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
    assert calls == [(ARCHITECTURE, "nemotron_nas_neuron.factory:DeciLMForCausalLM")]
    pyproject = (FOLDER / "pyproject.toml").read_text()
    assert 'nemotron_nas_neuron = "nemotron_nas_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"nemotron_nas_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


@dataclasses.dataclass
class _AttentionBlock:
    """The attention fields of the checkpoint's ``BlockConfig`` dataclass."""

    n_heads_in_group: int | None = None
    no_op: bool = False
    num_sink_tokens: int | None = None
    replace_with_linear: bool = False
    sparsify: list | None = None
    unshifted_sink: bool = False
    use_prefill_window_in_sink_attention: bool = False
    window_length: int | None = None


@dataclasses.dataclass
class _FFNBlock:
    ffn_mult: float | None = None
    no_op: bool = False
    replace_with_linear: bool = False
    sparsify: list | None = None


@dataclasses.dataclass
class _Block:
    attention: _AttentionBlock
    ffn: _FFNBlock


def _config_forms(tmp_path) -> dict:
    """Return the pinned config in each form that the config class accepts."""
    json_path = os.path.join(write_pinned_config(str(tmp_path)), "config.json")
    # transformers >= 5 keeps rope_theta and the scaling under rope_parameters.
    nested = {
        k: v
        for k, v in PINNED_CONFIG.items()
        if k not in ("rope_theta", "rope_scaling")
    }
    nested["rope_parameters"] = {
        **PINNED_CONFIG["rope_scaling"],
        "rope_theta": PINNED_CONFIG["rope_theta"],
    }
    nested["dtype"] = nested.pop("torch_dtype")
    # The checkpoint's DeciLMConfig holds BlockConfig dataclasses.
    dataclass_blocks = dict(PINNED_CONFIG)
    dataclass_blocks["block_configs"] = [
        _Block(_AttentionBlock(**b["attention"]), _FFNBlock(**b["ffn"]))
        for b in PINNED_CONFIG["block_configs"]
    ]
    return {
        "dict": PINNED_CONFIG,
        "json": json_path,
        "rope_parameters": nested,
        "dataclass_blocks": dataclass_blocks,
    }


@pytest.mark.parametrize(
    "form", ["dict", "json", "rope_parameters", "dataclass_blocks"]
)
def test_config_parse(tmp_path, form: str):
    """The config of every form has the pinned per-layer geometry and RoPE."""
    config = _config(_config_forms(tmp_path)[form])
    expected = reference_layer_geometry(PINNED_CONFIG)

    assert config.num_hidden_layers == 80
    assert config.hidden_size == 8192
    assert config.num_attention_heads == 64
    assert config.head_dim == 128
    assert config.vocab_size == 128256
    assert config.torch_dtype == torch.bfloat16
    assert config.tie_word_embeddings is False
    assert config.neuron_config is not None
    assert {i for i, no_op in enumerate(config.attention_no_op) if no_op} == (
        NO_OP_ATTENTION_LAYERS
    )
    assert len(config.attention_layer_indices) == NUM_ATTENTION_LAYERS
    assert config.num_key_value_heads_per_layer == [g["num_kv_heads"] for g in expected]
    assert config.intermediate_size_per_layer == [
        g["intermediate_size"] for g in expected
    ]
    assert set(config.intermediate_size_per_layer) == PINNED_INTERMEDIATE_SIZES
    assert config.rope_type == "llama3"
    assert config.rope_parameters == {
        "rope_type": "llama3",
        "rope_theta": 500000.0,
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192,
    }


# =============================================================================
# 3. Factory checks
# =============================================================================


def _with_block(layer: int, kind: str, **fields) -> dict:
    cfg = copy.deepcopy(PINNED_CONFIG)
    cfg["block_configs"][layer][kind].update(fields)
    return cfg


def _with(**fields) -> dict:
    cfg = copy.deepcopy(PINNED_CONFIG)
    cfg.update(fields)
    return cfg


@pytest.mark.parametrize(
    "hf_config, message",
    [
        pytest.param(_with(torch_dtype="float16"), "bfloat16", id="float16"),
        pytest.param(
            _with(quantization_config={"quant_method": "fp8"}), "quantized", id="quant"
        ),
        pytest.param(_with(hidden_act="relu"), "hidden_act", id="hidden_act"),
        pytest.param(_with(attention_bias=True), "bias", id="attention_bias"),
        pytest.param(_with(mlp_bias=True), "bias", id="mlp_bias"),
        pytest.param(
            _with(rope_scaling={"rope_type": "linear", "factor": 2.0}),
            "rope_type",
            id="rope_linear",
        ),
        pytest.param(
            _with(block_configs=PINNED_CONFIG["block_configs"][:79]),
            "block_configs has 79",
            id="block_count",
        ),
        pytest.param(
            _with_block(0, "attention", window_length=4096),
            "window_length",
            id="window",
        ),
        pytest.param(_with_block(0, "attention", num_sink_tokens=4), "sink", id="sink"),
        pytest.param(
            _with_block(0, "attention", replace_with_linear=True),
            "replace_with_linear",
            id="attention_linear",
        ),
        pytest.param(_with_block(3, "ffn", no_op=True), "ffn.no_op", id="ffn_no_op"),
        pytest.param(
            _with_block(3, "ffn", replace_with_linear=True),
            "ffn.replace_with_linear",
            id="ffn_linear",
        ),
        pytest.param(
            _with_block(2, "attention", n_heads_in_group=3),
            "n_heads_in_group=3",
            id="group_size",
        ),
    ],
)
def test_factory_refuses_unsupported_config(hf_config: dict, message: str):
    factory_cls = src_package().DeciLMForCausalLM

    factory_cls._validate_config(PINNED_CONFIG, NeuronConfig())
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(hf_config, NeuronConfig())


def test_factory_refuses_neuron_config_quantization():
    factory_cls = src_package().DeciLMForCausalLM

    factory_cls._validate_config(PINNED_CONFIG, NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match="quantization"):
        factory_cls._validate_config(PINNED_CONFIG, NeuronConfig(quantization="fp8"))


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
    factory_cls = src_package().DeciLMForCausalLM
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
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        model_config=SimpleNamespace(max_model_len=9216),
    )


def test_factory_reads_the_engine_config(monkeypatch):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().DeciLMForCausalLM
    engine_config = _engine_config()
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=4096"):
        factory_cls.from_configs(PINNED_CONFIG, NeuronConfig())


@pytest.mark.parametrize(
    "cache_dtype, refused", [("auto", False), ("bfloat16", False), ("fp8", True)]
)
def test_factory_refuses_fp8_kv_cache(cache_dtype: str, refused: bool):
    factory_cls = src_package().DeciLMForCausalLM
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
# 4. Construction at the TP sizes that the code supports
# =============================================================================


@pytest.mark.parametrize("tp_size", [DEVICE_TP, 16, 32, 64])
def test_construction_and_kv_spec(monkeypatch, tp_size: int):
    """The model on meta has the per-rank shapes and one cache per attention layer."""
    model_module = src_module("model")
    config = _config()
    _patch_tp_group(monkeypatch, tp_size, rank=tp_size - 1)
    with torch.device("meta"):
        model = model_module.NemotronNasForCausalLM(config)

    spec = model.get_kv_spec()
    assert [layer.name for layer in spec.layers] == [
        f"layers.{i}.self_attn" for i in config.attention_layer_indices
    ]
    assert all(layer.num_kv_heads == 1 for layer in spec.layers)
    assert all(layer.head_size == 128 for layer in spec.layers)
    assert all(layer.dtype == torch.bfloat16 for layer in spec.layers)

    heads_per_rank = 64 // tp_size
    for idx, layer in enumerate(model.model.layers):
        assert layer.has_attention == (idx not in NO_OP_ATTENTION_LAYERS)
        assert hasattr(layer, "self_attn") == layer.has_attention
        assert hasattr(layer, "input_layernorm") == layer.has_attention
        per_rank = config.intermediate_size_per_layer[idx] // tp_size
        assert tuple(layer.mlp.gate_proj_weight.shape) == (8192, per_rank)
        assert tuple(layer.mlp.up_proj_weight.shape) == (8192, per_rank)
        assert tuple(layer.mlp.down_proj_weight.shape) == (per_rank, 8192)
        if layer.has_attention:
            attn = layer.self_attn
            # 8 KV heads: one KV head per rank, shared by tp_size // 8 ranks.
            assert attn.num_attention_heads_per_rank == heads_per_rank
            assert attn.num_key_value_heads_per_rank == 1
            assert attn.num_kv_replicas == tp_size // 8
            assert tuple(attn.qkv_proj_weight.shape) == (
                8192,
                (heads_per_rank + 2) * 128,
            )
            assert tuple(attn.o_proj_weight.shape) == (heads_per_rank * 128, 8192)
    # ColumnParallelLinear and VocabDimShardedEmbedding take their size from
    # torch.distributed, which this meta build does not start, so both hold
    # the whole vocabulary here. test_full_model_load checks the lm_head and
    # embedding rows of each rank on a real process group.
    assert model.lm_head.out_features == 128256
    assert model.model.embed_tokens.vocab_size == 128256
    assert 128256 % tp_size == 0

    # bind_kv_cache refuses a cache dict without an attention layer.
    with pytest.raises(RuntimeError, match="not initialized"):
        model.bind_kv_cache({})


@pytest.mark.parametrize(
    "tp_size, message",
    [
        pytest.param(4, "more than the TP degree", id="tp4_kv_heads"),
        pytest.param(2, "more than the TP degree", id="tp2_kv_heads"),
        pytest.param(12, "num_attention_heads", id="tp12_heads"),
        pytest.param(128, "num_attention_heads", id="tp128_heads"),
    ],
)
def test_tp_size_refused(monkeypatch, tp_size: int, message: str):
    """TP 2 and 4 give more than one KV head per rank; TP 12 and 128 do not divide 64."""
    config = _config()
    _patch_tp_group(monkeypatch, tp_size)
    with pytest.raises(ValueError, match=message):
        with torch.device("meta"):
            src_module("model").NemotronNasAttention(config, layer_idx=0)


# =============================================================================
# 5. Checkpoint mapping coverage
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch):
    """Each parameter maps to checkpoint tensors. Each tensor is used once."""
    model_module = src_module("model")
    config = _config()
    hf_keys = hf_tensor_names(PINNED_CONFIG)
    assert len(hf_keys) == len(set(hf_keys)) == CHECKPOINT_TENSORS

    mappings = model_module.build_weight_mappings(config)
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = model_module.NemotronNasForCausalLM(config)
    param_names = {name for name, _ in model.named_parameters()}

    # The parameters without a mapping load from the key with the same name.
    passthrough = param_names - set(mappings)
    assert passthrough == {
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    }
    assert set(mappings) <= param_names, sorted(set(mappings) - param_names)[:5]

    used = list(passthrough)
    for value in mappings.values():
        used.extend(value if isinstance(value, list) else [value])
    assert len(used) == len(set(used)), "A checkpoint tensor has two parameters."
    assert set(used) == set(hf_keys), (
        f"not mapped: {sorted(set(hf_keys) - set(used))[:5]}, "
        f"not in checkpoint: {sorted(set(used) - set(hf_keys))[:5]}"
    )


# =============================================================================
# 6. Full-model load of the tiny checkpoint
# =============================================================================


def _check_full_model_load(checkpoint: str) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the number of loaded parameters.
    """
    factory_cls = src_package().DeciLMForCausalLM

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    # The model runner builds the model on the meta device, then calls
    # load_weights.
    with torch.device("meta"):
        model = factory_cls.from_configs(load_config_dict(checkpoint), NeuronConfig())
    model.load_weights(checkpoint, torch.device("cpu"), None)

    # Independent expected values: slices that this test reads with safe_open.
    expected = expected_rank_shards(
        CheckpointReader(checkpoint), load_config_dict(checkpoint), rank, world_size
    )
    params = dict(model.named_parameters())
    problems = []
    if set(params) != set(expected):
        problems.append(
            f"names: extra={sorted(set(params) - set(expected))[:4]} "
            f"missing={sorted(set(expected) - set(params))[:4]}"
        )
    for name in sorted(set(params) & set(expected)):
        value = params[name].detach()
        if value.device.type == "meta":
            problems.append(f"{name}: on meta")
        elif value.dtype != torch.bfloat16:
            problems.append(f"{name}: dtype {value.dtype}")
        elif tuple(value.shape) != tuple(expected[name].shape):
            problems.append(
                f"{name}: shape {tuple(value.shape)} != {tuple(expected[name].shape)}"
            )
        elif not torch.equal(value, expected[name].to(torch.bfloat16)):
            problems.append(f"{name}: values differ")
    if problems:
        raise AssertionError(
            f"Rank {rank} has {len(problems)} bad parameters: {problems[:8]}"
        )
    return torch.tensor([len(params)], dtype=torch.int64)


class _LoadReport(torch.nn.Module):
    """Load the model at construction. Return the result at each call."""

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


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_nemotron_nas")))


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [2, 4])
def test_full_model_load(tiny_checkpoint: str, world_size: int):
    """Each rank loads the exact checkpoint slice into each parameter."""
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint),
        device="cpu",
    )
    executor.dispatch()
    counts = executor.collect(timeout=COLLECT_TIMEOUT_S)

    # 2 attention layers with 7 parameters (fused QKV, O, 2 norms, 3 MLP) and
    # 1 no-op layer with 4, plus the embedding, the final norm and lm_head.
    geometry = reference_layer_geometry(TINY_CONFIG)
    num_params = 3 + sum(7 if g["has_attention"] else 4 for g in geometry)
    assert len(counts) == world_size
    for rank, c in enumerate(counts):
        assert torch.as_tensor(c).tolist() == [num_params], f"rank {rank}: {c}"


class _UnusedTensorProbe(torch.nn.Module):
    """Load the model at construction and keep the error message."""

    def __init__(self, checkpoint: str):
        super().__init__()
        self.message = ""
        try:
            with torch.device("meta"):
                model = src_package().DeciLMForCausalLM.from_configs(
                    load_config_dict(checkpoint), None
                )
            model.load_weights(checkpoint, torch.device("cpu"), None)
        except RuntimeError as exc:
            self.message = str(exc)

    def forward(self):
        return torch.tensor(
            [1 if "does not use 1 decoder-layer" in self.message else 0]
        )


def _unused_tensor_load(checkpoint: str) -> torch.nn.Module:
    return _UnusedTensorProbe(checkpoint)


@pytest.mark.usefixtures("dist_cleanup")
def test_load_weights_refuses_unused_layer_tensor(tmp_path):
    """A layer tensor that no parameter uses (attention on a no-op layer) stops the load."""
    from vllm_neuron.utils.executor import MPExecutor

    hidden = TINY_CONFIG["hidden_size"]
    checkpoint = make_tiny_checkpoint(
        str(tmp_path / "tiny_extra"),
        extra={"model.layers.1.self_attn.q_proj.weight": torch.zeros(hidden, hidden)},
    )
    executor = MPExecutor(
        world_size=2,
        model_load=partial(_unused_tensor_load, checkpoint=checkpoint),
        device="cpu",
    )
    executor.dispatch()
    flags = executor.collect(timeout=COLLECT_TIMEOUT_S)
    assert [torch.as_tensor(f).tolist() for f in flags] == [[1], [1]]


# =============================================================================
# 7. Pinned revision
# =============================================================================


def test_checkpoint_revision_is_pinned():
    """The tests and the README pin the same 40-character revision."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    readme = (FOLDER / "README.md").read_text()
    revisions = set(re.findall(r"\b[0-9a-f]{40}\b", readme))
    assert revisions == {HF_REVISION}, revisions
