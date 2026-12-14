# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen3.5 MoE (text model) registration, configuration and geometry tests (CPU).

1. ``test_registration_contract`` and ``test_registry_resolves_the_factory``:
   the plugin entry point registers the architecture string of the
   checkpoint, the factory satisfies vLLM's model protocol for a hybrid text
   generation model, and a registration replaces vLLM's own class for the
   architecture.
2. ``test_config_parse``: the config of the pinned ``config.json``, read
   through ``AutoConfig`` and as raw JSON: the config classes, the layer
   types, the head geometry, the RoPE fields and the state dtype.
3. ``test_config_refuses_unsupported_fields`` and the factory tests after it:
   the config and the factory refuse the options that this implementation
   does not have, and the engine settings that the recurrent state does not
   support.
4. ``test_state_geometry``: the recurrent state of a GDN layer at TP 16, and
   the state geometry that the factory gives the platform equals the one
   that the model declares.
5. ``test_tp_shapes`` and ``test_tp_size_refused``: the model built on the
   meta device at TP 1 to 16, with the shard shape of each layer type and
   the KV cache declaration; other TP sizes stop with a clear error.
6. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings use each text-model tensor of the checkpoint. The tensor
   names come from the HF text model built on the meta device, so the test
   needs no download.

``test_model_cpu.py`` loads a tiny checkpoint through ``load_weights`` and
checks the logits against HF, and ``test_tiny_e2e.py`` serves it through vLLM.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/qwen3_5_moe/test/unit/test_loading.py -v
"""

import copy
import json
import os
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from qwen3_5_moe_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    PINNED_CONFIG,
    PINNED_TEXT_CONFIG,
    TEXT_PREFIX,
    hf_text_config,
    write_config,
)

NUM_LAYERS = PINNED_TEXT_CONFIG["num_hidden_layers"]
ATTENTION_LAYERS = [i for i in range(NUM_LAYERS) if (i + 1) % 4 == 0]


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp_group(monkeypatch, world_size: int, rank: int = 0) -> None:
    """Give the model code and its LM head the same TP size and rank.

    The model reads its TP geometry from ``get_tp_group``. The LM head is a
    ``vllm_neuron.nn.ColumnParallelLinear``, which reads the size and rank of
    its process group through ``torch.distributed``; the fake below answers for
    that module only, so both see ``world_size`` without a process group.
    """
    import vllm_neuron.nn.cpl as cpl

    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )
    monkeypatch.setattr(
        cpl,
        "dist",
        SimpleNamespace(
            is_initialized=lambda: True,
            get_world_size=lambda group=None: world_size,
            get_rank=lambda group=None: rank,
            group=SimpleNamespace(WORLD=None),
        ),
    )


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_config(str(tmp_path_factory.mktemp("qwen3_5_moe_config")))


def _hf_config(directory: str):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(directory)


def _text_config(source):
    return src_module("config").Qwen35MoeConfig.from_configs(source, NeuronConfig())


def _pinned_dict(**text_overrides) -> dict:
    config = copy.deepcopy(PINNED_CONFIG)
    config["text_config"].update(text_overrides)
    return config


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the factory with the lazy string form."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_package().Qwen3_5MoeForConditionalGeneration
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
    assert (
        calls
        == [
            (
                ARCHITECTURE,
                "qwen3_5_moe_neuron.factory:Qwen3_5MoeForConditionalGeneration",
            )
        ]
        * 2
    )
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'qwen3_5_moe_neuron = "qwen3_5_moe_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"qwen3_5_moe_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered. The hybrid
    # flags make vLLM give the model a recurrent cache.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    assert factory_cls.is_hybrid is True
    assert factory_cls.has_inner_state is True


def test_registry_resolves_the_factory(monkeypatch):
    """A registration replaces vLLM's own class for the architecture."""
    from vllm import ModelRegistry

    factory_cls = src_package().Qwen3_5MoeForConditionalGeneration
    # vLLM ships a multimodal class for this architecture string.
    assert ARCHITECTURE in ModelRegistry.get_supported_archs()

    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    ModelRegistry.register_model(ARCHITECTURE, factory_cls)
    assert ModelRegistry._try_load_model_cls(ARCHITECTURE) is factory_cls
    info = ModelRegistry._try_inspect_model_cls(ARCHITECTURE)
    assert info.is_text_generation_model
    assert info.is_hybrid
    assert info.has_inner_state
    assert not info.supports_multimodal


# =============================================================================
# 2. Config
# =============================================================================


def test_config_parse(pinned_config_dir):
    """The text config of the pinned config.json has the real geometry."""
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig

    hf_config = _hf_config(pinned_config_dir)
    assert isinstance(hf_config, Qwen3_5MoeConfig)
    assert isinstance(hf_config.get_text_config(), Qwen3_5MoeTextConfig)
    assert hf_config.architectures == [ARCHITECTURE]

    from_hf = _text_config(hf_config)
    from_text = _text_config(hf_config.get_text_config())
    from_json = _text_config(os.path.join(pinned_config_dir, "config.json"))
    from_dict = _text_config(copy.deepcopy(PINNED_CONFIG))
    for config in (from_hf, from_text, from_json, from_dict):
        for field in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "max_position_embeddings",
            "rms_norm_eps",
        ):
            assert getattr(config, field) == PINNED_TEXT_CONFIG[field], field
        assert config.layer_types == PINNED_TEXT_CONFIG["layer_types"]
        assert [
            i for i, t in enumerate(config.layer_types) if t == "full_attention"
        ] == ATTENTION_LAYERS
        assert config.rope_theta == pytest.approx(1e7)
        assert config.partial_rotary_factor == pytest.approx(0.25)
        assert config.rotary_dim == 64
        assert config.rope_type == "default"
        assert config.torch_dtype == torch.bfloat16
        assert config.ssm_state_dtype == torch.float32
        assert config.tie_word_embeddings is False
        assert config.neuron_config is not None


@pytest.mark.parametrize(
    "override, message",
    [
        ({"layer_types": ["linear_attention"] * NUM_LAYERS}, "no full-attention"),
        ({"layer_types": ["sliding_attention"] * NUM_LAYERS}, "not supported"),
        ({"layer_types": ["full_attention"]}, "layer_types has 1"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attn_output_gate": False}, "attn_output_gate"),
        ({"attention_bias": True}, "attention_bias"),
        ({"head_dim": 128}, "head_dim 128"),
        ({"mamba_ssm_dtype": "bfloat16"}, "mamba_ssm_dtype"),
        (
            {"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e7}},
            "rope_type",
        ),
    ],
)
def test_config_refuses_unsupported_fields(override, message):
    with pytest.raises(ValueError, match=message):
        _text_config(_pinned_dict(**override))


def test_config_refuses_tied_embeddings():
    """The outer config owns tie_word_embeddings."""
    tied = _pinned_dict()
    tied["tie_word_embeddings"] = True
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        _text_config(tied)


# =============================================================================
# 3. Factory checks
# =============================================================================


def test_factory_refuses_unsupported_config(pinned_config_dir):
    factory_cls = src_package().Qwen3_5MoeForConditionalGeneration
    hf_config = _hf_config(pinned_config_dir)
    factory_cls._validate_config(hf_config, NeuronConfig())
    factory_cls._validate_config(hf_config, NeuronConfig(quantization="bf16"))

    with pytest.raises(ValueError, match="quantization='fp8'"):
        factory_cls._validate_config(hf_config, NeuronConfig(quantization="fp8"))

    quantized = copy.deepcopy(hf_config)
    quantized.quantization_config = {"quant_method": "fp8"}
    with pytest.raises(ValueError, match="quantized"):
        factory_cls._validate_config(quantized, NeuronConfig())

    fp16 = _pinned_dict(dtype="float16")
    with pytest.raises(ValueError, match="bfloat16"):
        factory_cls._validate_config(fp16, NeuronConfig())

    # The dense Qwen3.5 text model has another model type.
    dense = _pinned_dict(model_type="qwen3_5_text")
    with pytest.raises(ValueError, match="qwen3_5_text"):
        factory_cls._validate_config(dense, NeuronConfig())

    with pytest.raises(ValueError, match="vision encoder"):
        factory_cls.from_configs(hf_config, encoder_neuron_config=NeuronConfig())


def _engine_config(**overrides):
    """The parts of a vLLM engine config that the factory reads."""
    values = {
        "speculative_config": None,
        "dtype": torch.bfloat16,
        "mamba_cache_mode": "none",
        "cache_dtype": "auto",
        "mamba_cache_dtype": "auto",
        "mamba_ssm_cache_dtype": "auto",
        "max_num_batched_tokens": 2048,
        "max_model_len": 2048,
    }
    values.update(overrides)
    return SimpleNamespace(
        speculative_config=values["speculative_config"],
        model_config=SimpleNamespace(
            dtype=values["dtype"], max_model_len=values["max_model_len"]
        ),
        cache_config=SimpleNamespace(
            mamba_cache_mode=values["mamba_cache_mode"],
            cache_dtype=values["cache_dtype"],
            mamba_cache_dtype=values["mamba_cache_dtype"],
            mamba_ssm_cache_dtype=values["mamba_ssm_cache_dtype"],
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=values["max_num_batched_tokens"]
        ),
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({}, None),
        # vLLM sets mamba_ssm_cache_dtype from mamba_ssm_dtype of the config.
        ({"mamba_ssm_cache_dtype": "float32"}, None),
        ({"speculative_config": object()}, "Speculative"),
        ({"dtype": torch.float16}, "bfloat16"),
        ({"mamba_cache_mode": "align"}, "Prefix caching"),
        ({"cache_dtype": "fp8"}, "KV cache dtype"),
        ({"mamba_ssm_cache_dtype": "bfloat16"}, "mamba_ssm_cache_dtype"),
        ({"mamba_cache_dtype": "float32"}, "mamba_cache_dtype"),
        ({"max_num_batched_tokens": 512}, "segmented prefill"),
    ],
)
def test_factory_refuses_engine_config(overrides, message):
    factory_cls = src_package().Qwen3_5MoeForConditionalGeneration
    engine = _engine_config(**overrides)
    if message is None:
        factory_cls._validate_engine_config(NeuronConfig(), engine)
    else:
        with pytest.raises(ValueError, match=message):
            factory_cls._validate_engine_config(NeuronConfig(), engine)
    # Segmented prefill reads the context of the earlier prefill steps.
    chunked = _engine_config(max_num_batched_tokens=512)
    factory_cls._validate_engine_config(
        NeuronConfig(kv_segment_size_buckets=[512]), chunked
    )


def test_factory_reads_the_engine_config(monkeypatch, pinned_config_dir):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().Qwen3_5MoeForConditionalGeneration
    engine = _engine_config(mamba_cache_mode="align")
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)
    with pytest.raises(ValueError, match="Prefix caching"):
        factory_cls.from_configs(_hf_config(pinned_config_dir), NeuronConfig())


# =============================================================================
# 4. Recurrent state geometry
# =============================================================================


def test_state_geometry(pinned_config_dir):
    """The model and the factory give the platform the same state page."""
    config_module = src_module("config")
    factory_cls = src_package().Qwen3_5MoeForConditionalGeneration
    hf_config = _hf_config(pinned_config_dir)
    config = _text_config(hf_config)

    # 16 key heads and 32 value heads of dim 128: TP 16 gives 1 key head and
    # 2 value heads, 2 * 128 + 2 * 128 + 256 = 512 conv channels and a 3-token
    # conv window.
    shapes, dtypes = config_module.gdn_state_layout(config, DEVICE_TP)
    assert shapes == ((512, 3), (2, 128, 128))
    assert dtypes == (torch.bfloat16, torch.float32)

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(tensor_parallel_size=DEVICE_TP),
    )
    specs = factory_cls.get_mamba_specs_from_config(vllm_config)
    assert len(specs) == NUM_LAYERS - len(ATTENTION_LAYERS)
    for spec in specs:
        assert spec.shapes == shapes
        assert spec.dtypes == dtypes
        assert spec.page_size_bytes == 512 * 3 * 2 + 2 * 128 * 128 * 4
    assert factory_cls.get_mamba_state_shape_from_config(vllm_config) == shapes
    assert factory_cls.get_mamba_state_dtype_from_config(vllm_config) == dtypes


# =============================================================================
# 5. TP geometry
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_tp_shapes(monkeypatch, pinned_config_dir, tp_size: int):
    """The model builds at each TP size that divides the heads and the experts."""
    from vllm_neuron.model.kv_cache import LayerSpec, RecurrentLayerSpec

    config = _text_config(_hf_config(pinned_config_dir))
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        model = src_module("model").Qwen35MoeForCausalLM(config)

    gdn = model.model.layers[0].linear_attn
    attn = model.model.layers[3].self_attn
    moe = model.model.layers[0].mlp
    nk, nv = 16 // tp_size, 32 // tp_size
    conv = (2 * nk + nv) * 128
    # The fused input projection has zero columns up to a multiple of 128.
    in_proj = -(-(conv + nv * 128 + 2 * nv) // 128) * 128
    assert tuple(gdn.in_proj_weight.shape) == (2048, in_proj)
    assert tuple(gdn.conv1d_weight.shape) == (conv, 4)
    assert tuple(gdn.out_proj_weight.shape) == (nv * 128, 2048)
    assert tuple(gdn.A_log.shape) == (nv,)
    assert gdn.A_log.dtype == torch.float32

    q_heads = 16 // tp_size
    kv_heads = max(1, 2 // tp_size)
    assert attn.num_heads_per_rank == q_heads
    assert attn.num_kv_heads_per_rank == kv_heads
    assert tuple(attn.qkvg_weight.shape) == (2048, (2 * q_heads + 2 * kv_heads) * 256)
    assert tuple(attn.o_proj_weight.shape) == (q_heads * 256, 2048)

    # Without EP each rank keeps all 256 experts with a shard of the
    # intermediate dim.
    assert tuple(moe.gate_up_weight.shape) == (256, 2048, 2 * 512 // tp_size)
    assert tuple(moe.down_weight.shape) == (256, 512 // tp_size, 2048)
    assert tuple(moe.router_weight.shape) == (2048, 256)

    assert tuple(model.lm_head.weight.shape) == (248320 // tp_size, 2048)

    layers = model.get_kv_spec().layers
    assert len(layers) == NUM_LAYERS
    for i, layer in enumerate(layers):
        if i in ATTENTION_LAYERS:
            assert isinstance(layer, LayerSpec)
            assert layer.name == f"layers.{i}.self_attn"
            assert (layer.num_kv_heads, layer.head_size) == (kv_heads, 256)
        else:
            assert isinstance(layer, RecurrentLayerSpec)
            assert layer.name == f"layers.{i}.linear_attn"
            assert layer.state_shapes == ((conv, 3), (nv, 128, 128))
            assert layer.state_names == ("conv", "ssm")


@pytest.mark.parametrize("tp_size", [3, 32])
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int):
    config = _text_config(_hf_config(pinned_config_dir))
    _patch_tp_group(monkeypatch, tp_size)
    with pytest.raises(ValueError, match="tensor-parallel size"):
        with torch.device("meta"):
            src_module("model").Qwen35MoeForCausalLM(config)


# =============================================================================
# 6. Checkpoint mappings
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch, pinned_config_dir):
    """Each parameter maps to checkpoint tensors. Each text tensor is used."""
    from transformers import Qwen3_5MoeForCausalLM

    # The HF text model on meta gives the tensor names of the text model. The
    # checkpoint keeps them under model.language_model.
    with torch.device("meta"):
        hf_model = Qwen3_5MoeForCausalLM(hf_text_config())
    hf_keys = {
        key if key == "lm_head.weight" else TEXT_PREFIX + key[len("model.") :]
        for key in hf_model.state_dict()
    }
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" in hf_keys

    config = _text_config(_hf_config(pinned_config_dir))
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = src_module("model").Qwen35MoeForCausalLM(config)
    mappings = model.checkpoint_mappings()
    param_names = {name for name, _ in model.named_parameters()}
    assert set(mappings) == param_names, sorted(set(mappings) ^ param_names)[:5]

    used = set()
    for value in mappings.values():
        used |= set(value if isinstance(value, list) else [value])
    assert used == hf_keys, (
        f"not mapped: {sorted(hf_keys - used)[:5]}, "
        f"not in checkpoint: {sorted(used - hf_keys)[:5]}"
    )
    assert not any(key.startswith(("model.visual.", "mtp.")) for key in used)


def test_pinned_config_file(pinned_config_dir):
    """The helper writes the pinned config.json verbatim."""
    with open(os.path.join(pinned_config_dir, "config.json")) as f:
        assert json.load(f) == PINNED_CONFIG
