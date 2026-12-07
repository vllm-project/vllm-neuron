# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Apertus registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model.
2. ``test_checkpoint_is_pinned_revision``: the metadata of the pinned
   revision has the ``config.json`` that the tests copy, and the weight index
   has the expected tensors. ``test_tokenizer_covers_the_vocabulary``: the
   tokenizer decodes every id that the model scores.
3. ``test_config_parse``: the ``ApertusConfig`` of the pinned config, read as
   raw JSON, as a dict and through the transformers config (transformers 5
   ``rope_parameters`` layout).
4. ``test_factory_refuses_unsupported_config`` and the engine-config tests:
   the factory refuses the options that this implementation does not have,
   among them a prefill in more than one step without segmented prefill.
5. ``test_tp_geometry`` and ``test_tp_size_refused``: the TP sizes that divide
   the heads, the MLP columns and the vocabulary build with the expected
   weight shapes. Other TP sizes stop with a clear error.
6. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   each xIELU buffer has a checkpoint key, and together they use each tensor
   of the pinned weight index.
7. ``test_xielu_scalar_loader`` and ``test_load_weights_lite``: the xIELU
   scalars come from the checkpoint, for each layer, also on the light load
   path of the compile step.
8. ``test_full_model_load``: a TP 2 and a TP 4 CPU load of a tiny
   random-weight checkpoint through ``load_weights``, checked against slices
   that the test reads from the safetensors file.

The tests read the metadata of the pinned revision (about 17 MB, downloaded
from the HuggingFace hub unless ``APERTUS_CHECKPOINT_PATH`` is set). No Neuron
hardware is needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/apertus/test/unit/test_loading.py -v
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
from apertus_test_utils import (
    ARCHITECTURE,
    CHECKPOINT_TOTAL_SIZE,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    HF_REVISION,
    PINNED_CONFIG,
    TENSORS_PER_LAYER,
    TINY_OVERRIDES,
    TINY_TP,
    TINY_XIELU_ALPHAS,
    TOP_LEVEL_TENSORS,
    checkpoint_weight_map,
    load_hf_config,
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
def hf_config(metadata_dir):
    return load_hf_config(metadata_dir)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_apertus")))


def _src_config():
    return src_module("config").ApertusConfig.from_configs(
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

    factory_cls = src_package().ApertusForCausalLM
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
    plugin.register()
    assert calls == [(ARCHITECTURE, "apertus_neuron.factory:ApertusForCausalLM")] * 2
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'apertus_neuron = "apertus_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"apertus_neuron" = "src"}' in pyproject
    assert '"apertus_neuron.kernels"' in pyproject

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
    keys = set(index["weight_map"])
    assert len(keys) == TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * NUM_LAYERS
    assert not any(k.endswith(".bias") for k in keys), "The checkpoint has no bias."
    assert "lm_head.weight" in keys, "The checkpoint has an untied lm_head."
    for name in src_module("model").XIELU_SCALAR_NAMES:
        assert f"model.layers.31.mlp.act_fn.{name}" in keys

    # The integration test pins the same revision.
    with open(os.path.join(os.path.dirname(__file__), "../apertus_test_utils.py")) as f:
        assert f'HF_REVISION = "{HF_REVISION}"' in f.read()


def test_tokenizer_covers_the_vocabulary(metadata_dir):
    """The tokenizer decodes all vocab_size ids that the model scores.

    So the integration test uses the plugin's ``create_offline_vllm_generate_fn``
    unchanged: each logit row has the width of the HF reference.
    """
    tokenizer = load_tokenizer(metadata_dir)
    assert len(tokenizer) == PINNED_CONFIG["vocab_size"]
    assert tokenizer.vocab_size == PINNED_CONFIG["vocab_size"]

    ids = tokenizer("The color of the sky is")["input_ids"]
    assert ids[0] == PINNED_CONFIG["bos_token_id"]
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
    "qk_norm",
    "post_norm",
    "attention_bias",
    "mlp_bias",
    "tie_word_embeddings",
)

_LLAMA3_ROPE = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 8192,
    "rope_theta": 12_000_000.0,
}


def test_config_parse(metadata_dir, hf_config):
    """The ApertusConfig of the pinned config has the real geometry."""
    config_cls = src_module("config").ApertusConfig

    from_json = config_cls.from_configs(
        os.path.join(metadata_dir, "config.json"), NeuronConfig()
    )
    from_dict = config_cls.from_configs(copy.deepcopy(PINNED_CONFIG), NeuronConfig())
    from_hf = config_cls.from_configs(hf_config, NeuronConfig())
    for config in (from_json, from_dict, from_hf):
        for field in _GEOMETRY_FIELDS:
            assert getattr(config, field) == PINNED_CONFIG[field], field
        assert config.head_dim == 128
        assert config.torch_dtype == torch.bfloat16
        assert config.neuron_config is not None
        assert config.rope_theta == pytest.approx(12_000_000.0)
        assert config.rope_type == "llama3"
        assert config.rope_parameters == pytest.approx(_LLAMA3_ROPE)

    # transformers >= 5 moves rope_theta and the scaling into rope_parameters
    # and writes "dtype". The config must find them there.
    nested = {
        k: v
        for k, v in PINNED_CONFIG.items()
        if k not in ("rope_theta", "rope_scaling", "dtype")
    }
    nested["rope_parameters"] = dict(_LLAMA3_ROPE, rope_theta=500.0)
    nested["dtype"] = "bfloat16"
    config = config_cls.from_configs(nested, None)
    assert config.rope_theta == pytest.approx(500.0)
    assert config.rope_type == "llama3"
    assert config.rope_parameters["factor"] == pytest.approx(8.0)
    assert config.torch_dtype == torch.bfloat16

    # Without rope_scaling the RoPE has no frequency scaling.
    plain = {k: v for k, v in PINNED_CONFIG.items() if k != "rope_scaling"}
    config = config_cls.from_configs(plain, None)
    assert config.rope_type == "default"
    assert config.rope_parameters == {
        "rope_type": "default",
        "rope_theta": 12000000,
    }


# =============================================================================
# 4. Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"dtype": torch.float16}, "bfloat16"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ({"hidden_act": "silu"}, "xielu"),
        ({"attention_bias": True}, "attention_bias"),
        ({"mlp_bias": True}, "mlp_bias"),
        ({"post_norm": True}, "post_norm"),
        ({"qk_norm": False}, "qk_norm"),
        ({"tie_word_embeddings": True}, "untied"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "rope_type"),
    ],
)
def test_factory_refuses_unsupported_config(hf_config, override, message):
    factory_cls = src_package().ApertusForCausalLM

    factory_cls._validate_config(hf_config, NeuronConfig())

    cfg = copy.deepcopy(hf_config)
    for k, v in override.items():
        setattr(cfg, k, v)
    if "rope_scaling" in override:
        # transformers 5 reads RoPE from rope_parameters.
        cfg.rope_parameters = {**override["rope_scaling"], "rope_theta": 12e6}
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(cfg, NeuronConfig())

    # The raw config.json form gives the same answer.
    raw = copy.deepcopy(PINNED_CONFIG)
    raw.update(
        {k: (str(v).split(".")[-1] if k == "dtype" else v) for k, v in override.items()}
    )
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(raw, NeuronConfig())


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
def test_factory_refuses_neuron_config(hf_config, neuron_config, message):
    factory_cls = src_package().ApertusForCausalLM

    factory_cls._validate_config(hf_config, NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(hf_config, neuron_config)


def _engine_config(
    cache_dtype: str = "auto",
    max_num_batched_tokens: int = 2048,
    max_model_len: int = 2048,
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
        ({"max_model_len": 65536, "max_num_batched_tokens": 65536}, None),
        ({"max_model_len": 4096, "max_num_batched_tokens": 2048}, "segmented prefill"),
    ],
)
def test_factory_checks_engine_config(engine_kwargs, message):
    """The factory checks the KV cache dtype, DCP and the prefill steps."""
    factory_cls = src_package().ApertusForCausalLM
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
        (None, 2048, 2048, False),
    ],
)
def test_factory_refuses_chunked_prefill_without_segments(
    segments, max_num_batched_tokens: int, max_model_len: int, refused: bool
):
    factory_cls = src_package().ApertusForCausalLM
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


def test_factory_reads_the_engine_config(monkeypatch, hf_config):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().ApertusForCausalLM
    engine_config = _engine_config(max_model_len=4096, max_num_batched_tokens=2048)
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=2048"):
        factory_cls.from_configs(hf_config, NeuronConfig())


# =============================================================================
# 5. TP sizes
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, q_heads, kv_heads, replicas",
    [
        (1, 32, 8, 1),
        (2, 16, 4, 1),
        (4, 8, 2, 1),
        (DEVICE_TP, 4, 1, 1),
        (16, 2, 1, 2),
    ],
)
def test_tp_geometry(monkeypatch, tp_size, q_heads, kv_heads, replicas):
    """32 query heads and 8 KV heads: the head split and the weight shapes."""
    model_module = src_module("model")
    config = _src_config()
    model_module.validate_tp_size(config, tp_size)
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        layer = model_module.ApertusDecoderLayer(config, layer_idx=0)
    attn = layer.self_attn
    assert attn.num_attention_heads_per_rank == q_heads
    assert attn.num_key_value_heads_per_rank == kv_heads
    assert attn.num_kv_replicas == replicas
    assert attn.num_key_value_groups == q_heads // kv_heads
    assert attn.qkv_proj_weight.shape == (4096, (q_heads + 2 * kv_heads) * 128)
    assert attn.o_proj_weight.shape == (q_heads * 128, 4096)
    inter = 21504 // tp_size
    assert layer.mlp.up_proj_weight.shape == (4096, inter)
    assert layer.mlp.down_proj_weight.shape == (inter, 4096)
    assert not hasattr(layer.mlp, "gate_proj_weight")


def test_device_tp_uses_the_mlp_kernel():
    """At TP 8 a rank has 2688 MLP columns, inside the 4096 limit of the kernel."""
    kernel = src_module("kernels.xielu_mlp")
    assert 21504 // DEVICE_TP == 2688
    assert 2688 <= kernel._MAX_I
    assert 4096 <= kernel._MAX_H and 4096 % kernel._P == 0
    # The decode O projection contracts the 4 query heads of the rank.
    assert 4 * 128 <= src_module("kernels.fp32_out_projection")._MAX_K


@pytest.mark.parametrize(
    "tp_size, message",
    [
        (3, "num_attention_heads"),
        (12, "num_attention_heads"),
        (64, "num_attention_heads"),
    ],
)
def test_tp_size_refused(monkeypatch, tp_size, message):
    """A TP size that does not divide the 32 query heads stops the model build."""
    _patch_tp_group(monkeypatch, tp_size)
    with pytest.raises(ValueError, match=message):
        with torch.device("meta"):
            src_module("model").ApertusForCausalLM(_src_config())


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("intermediate_size", 21504 + 2, "intermediate_size"),
        ("vocab_size", 131072 + 4, "vocab_size"),
        ("num_key_value_heads", 6, "num_key_value_heads"),
    ],
)
def test_tp_size_refused_geometry(field, value, message):
    config = _src_config()
    setattr(config, field, value)
    with pytest.raises(ValueError, match=message):
        src_module("model").validate_tp_size(config, 8)


# =============================================================================
# 6. Checkpoint mapping coverage
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch, metadata_dir):
    """Each parameter maps to checkpoint tensors. Each checkpoint tensor is used."""
    model_module = src_module("model")
    checkpoint_keys = set(read_weight_index(metadata_dir)["weight_map"])

    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = model_module.ApertusForCausalLM(_src_config())
    mappings = model_module.get_apertus_weight_mappings(NUM_LAYERS)
    param_names = {name for name, _ in model.named_parameters()}
    buffer_names = {name for name, _ in model.named_buffers()}
    assert param_names == set(mappings), (
        f"no mapping: {sorted(param_names - set(mappings))[:5]}, "
        f"no parameter: {sorted(set(mappings) - param_names)[:5]}"
    )

    xielu_keys = {
        f"model.layers.{i}.mlp.act_fn.{name}"
        for i in range(NUM_LAYERS)
        for name in model_module.XIELU_SCALAR_NAMES
    }
    assert xielu_keys <= buffer_names

    used = set(xielu_keys)
    for value in mappings.values():
        used |= set(value if isinstance(value, list) else [value])
    assert used == checkpoint_keys, (
        f"not mapped: {sorted(checkpoint_keys - used)[:5]}, "
        f"not in checkpoint: {sorted(used - checkpoint_keys)[:5]}"
    )
    assert len(model.model.layers) == NUM_LAYERS


# =============================================================================
# 7. xIELU scalars
# =============================================================================


def test_xielu_scalar_loader(tiny_checkpoint, tmp_path):
    """The xIELU scalars of each layer come from the checkpoint, with shape [1]."""
    from safetensors.torch import save_file

    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    model_module = src_module("model")
    num_layers = TINY_OVERRIDES["num_hidden_layers"]
    keys = [
        f"model.layers.{i}.mlp.act_fn.{name}"
        for i in range(num_layers)
        for name in model_module.XIELU_SCALAR_NAMES
    ]
    raw = read_checkpoint_tensors(tiny_checkpoint, keys)
    scalars = model_module.load_xielu_scalars(
        SafetensorsCheckpoint(tiny_checkpoint, None),
        list(range(num_layers)),
        torch.device("cpu"),
        torch.bfloat16,
    )
    assert set(scalars) == set(keys)
    for key, value in scalars.items():
        assert value.shape == (1,)
        assert torch.equal(value, raw[key].reshape(1).to(torch.bfloat16)), key
    # The two layers have their own alpha values (TINY_XIELU_ALPHAS).
    for i, (alpha_p, alpha_n) in enumerate(TINY_XIELU_ALPHAS):
        got_p = scalars[f"model.layers.{i}.mlp.act_fn.alpha_p"].item()
        got_n = scalars[f"model.layers.{i}.mlp.act_fn.alpha_n"].item()
        assert got_p == pytest.approx(alpha_p, abs=1e-2)
        assert got_n == pytest.approx(alpha_n, abs=1e-2)

    # A checkpoint without the xIELU scalars is refused.
    save_file({"model.norm.weight": torch.ones(4)}, str(tmp_path / "model.safetensors"))
    with pytest.raises(KeyError, match="xIELU"):
        model_module.load_xielu_scalars(
            SafetensorsCheckpoint(str(tmp_path), None),
            [0],
            torch.device("cpu"),
            torch.bfloat16,
        )


def test_load_weights_lite(monkeypatch, tiny_checkpoint):
    """The light load of the compile step reads the xIELU scalars of each layer."""
    model_module = src_module("model")
    config = src_module("config").ApertusConfig.from_configs(
        os.path.join(tiny_checkpoint, "config.json"), NeuronConfig()
    )
    _patch_tp_group(monkeypatch, 1)
    # The compile step builds the model on the meta device and loads only the
    # small tensors.
    with torch.device("meta"):
        model = model_module.ApertusForCausalLM(config)
    model.load_weights_lite(tiny_checkpoint, torch.device("cpu"), None)
    keys = [
        f"model.layers.{i}.mlp.act_fn.{name}"
        for i in range(config.num_hidden_layers)
        for name in model_module.XIELU_SCALAR_NAMES
    ]
    raw = read_checkpoint_tensors(tiny_checkpoint, keys)
    buffers = dict(model.named_buffers())
    for key in keys:
        assert not buffers[key].is_meta, key
        assert torch.equal(buffers[key], raw[key].reshape(1).to(torch.bfloat16)), key
    # The large weights stay on the meta device.
    assert model.lm_head.weight.is_meta


# =============================================================================
# 8. Full-model TP 2 and TP 4 load of the tiny checkpoint
# =============================================================================


def _check_full_model_load(checkpoint: str, device: str) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the counts [checkpoint keys, layers, loaded parameters].
    """
    factory_cls = src_package().ApertusForCausalLM
    model_module = src_module("model")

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
    buffers = dict(model.named_buffers())
    tensors = {**params, **buffers}
    problems = {
        "on_meta": [n for n, p in tensors.items() if p.is_meta],
        "non_bf16": [n for n, p in tensors.items() if p.dtype != torch.bfloat16],
        "non_finite": [
            n for n, p in tensors.items() if not torch.isfinite(p.float()).all().item()
        ],
    }
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        raise AssertionError(f"Rank {rank}: the weight load has problems: {problems}")

    # Independent checks: slice the HF tensors here, without the src/ loaders.
    head_dim = raw["hidden_size"] // raw["num_attention_heads"]
    q_rows = raw["num_attention_heads"] // ws * head_dim
    nkv = raw["num_key_value_heads"]
    if ws >= nkv:
        kv_idx, kv_rows = rank // (ws // nkv), head_dim
    else:
        kv_idx, kv_rows = rank, nkv // ws * head_dim
    inter = raw["intermediate_size"] // ws
    vocab = raw["vocab_size"] // ws
    prefix = "model.layers.1"
    xielu = [f"{prefix}.mlp.act_fn.{n}" for n in model_module.XIELU_SCALAR_NAMES]
    names = [
        f"{prefix}.self_attn.{proj}_proj.weight" for proj in ("q", "k", "v", "o")
    ] + [
        f"{prefix}.self_attn.q_norm.weight",
        f"{prefix}.self_attn.k_norm.weight",
        f"{prefix}.mlp.up_proj.weight",
        f"{prefix}.mlp.down_proj.weight",
        f"{prefix}.attention_layernorm.weight",
        f"{prefix}.feedforward_layernorm.weight",
        "model.norm.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
        *xielu,
    ]
    hf = read_checkpoint_tensors(checkpoint, names)

    def kv_slice(w: torch.Tensor) -> torch.Tensor:
        return w[kv_idx * kv_rows : (kv_idx + 1) * kv_rows]

    def q_slice(w: torch.Tensor) -> torch.Tensor:
        return w[rank * q_rows : (rank + 1) * q_rows]

    layer = model.model.layers[1]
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
        "o": hf[f"{attn}.o_proj.weight"][:, rank * q_rows : (rank + 1) * q_rows].t(),
        "q_norm": hf[f"{attn}.q_norm.weight"],
        "k_norm": hf[f"{attn}.k_norm.weight"],
        "up": hf[f"{prefix}.mlp.up_proj.weight"][rank * inter : (rank + 1) * inter].t(),
        "down": hf[f"{prefix}.mlp.down_proj.weight"][
            :, rank * inter : (rank + 1) * inter
        ].t(),
        "attention_norm": hf[f"{prefix}.attention_layernorm.weight"],
        "feedforward_norm": hf[f"{prefix}.feedforward_layernorm.weight"],
        "norm": hf["model.norm.weight"],
        "embed": hf["model.embed_tokens.weight"][rank * vocab : (rank + 1) * vocab],
        "lm_head": hf["lm_head.weight"][rank * vocab : (rank + 1) * vocab],
    }
    for key in xielu:
        expected[key] = hf[key].reshape(1)
    actual = {
        "qkv": layer.self_attn.qkv_proj_weight,
        "o": layer.self_attn.o_proj_weight,
        "q_norm": layer.self_attn.q_norm.weight,
        "k_norm": layer.self_attn.k_norm.weight,
        "up": layer.mlp.up_proj_weight,
        "down": layer.mlp.down_proj_weight,
        "attention_norm": layer.attention_layernorm.weight,
        "feedforward_norm": layer.feedforward_layernorm.weight,
        "norm": model.model.norm.weight,
        "embed": model.model.embed_tokens.weight,
        "lm_head": model.lm_head.weight,
    }
    for key in xielu:
        actual[key] = buffers[key]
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
@pytest.mark.parametrize("world_size", [TINY_TP, 4], ids=["tp2", "tp4"])
def test_full_model_load(tiny_checkpoint, world_size: int):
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
    # Per layer: the fused QKV weight, the O projection, the QK-norms, the up
    # and down projections and the 2 RMSNorms. The xIELU scalars are buffers.
    num_params = TOP_LEVEL_TENSORS + 8 * num_layers
    assert len(counts) == world_size
    for rank, c in enumerate(counts):
        c = torch.as_tensor(c).tolist()
        assert c == [num_keys, num_layers, num_params], f"rank {rank}: counts {c}"
