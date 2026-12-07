# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""ERNIE 4.5 MoE CPU tests: registration, config parse and factory checks.

These tests run in CPU mode (``VLLM_NEURON_CPU_MODE=1``) and need no Neuron
device, no weights and no network access. The ``config.json`` of the pinned
revision is in ``test/_ernie_moe_utils.py``.

Coverage:
  - The registration contract: the checkpoint's architecture string, the
    factory that ``src/`` exports, vLLM's model protocol and the plugin entry
    point in ``pyproject.toml`` and ``src/plugin.py``.
  - The config parse of the pinned checkpoint, from the ``config.json`` dict
    and from the transformers ``PretrainedConfig``, and the MoE layer rule.
  - The factory checks for configurations the implementation does not serve,
    including a prefill that splits a prompt without segmented prefill.
  - The integration test pins the same checkpoint revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ernie4_5_moe/test/unit/test_registration_config.py -v
"""

import copy
import importlib.util
import re
import sys
import tomllib
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_ernie4_5_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.load_helper("ernie_moe_utils")

FOLDER = Path(__file__).resolve().parents[2]
ARCHITECTURE = _utils.ARCHITECTURE


def _config_dict() -> dict:
    return copy.deepcopy(_utils.CHECKPOINT_CONFIG)


def _hf_config():
    from transformers import AutoConfig

    config = _config_dict()
    model_type = config.pop("model_type")
    return AutoConfig.for_model(model_type, **config)


# =============================================================================
# Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The checkpoint's architecture must resolve to this folder's factory."""
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    assert _config_dict()["architectures"] == [ARCHITECTURE]
    assert _hf_config().architectures == [ARCHITECTURE]

    factory_cls = getattr(_local_src.load(), ARCHITECTURE)
    assert factory_cls is _local_src.load("factory").Ernie4_5_MoeForCausalLM
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)

    # The entry point registers the installed package name for the same
    # architecture string.
    pyproject = tomllib.loads((FOLDER / "pyproject.toml").read_text())
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {
        "ernie4_5_moe_neuron": "ernie4_5_moe_neuron.plugin:register"
    }
    setuptools_cfg = pyproject["tool"]["setuptools"]
    assert setuptools_cfg["package-dir"] == {"ernie4_5_moe_neuron": "src"}
    assert setuptools_cfg["packages"] == [
        "ernie4_5_moe_neuron",
        "ernie4_5_moe_neuron.kernels",
    ]

    calls = []

    class _FakeRegistry:
        @staticmethod
        def register_model(arch, target):
            calls.append((arch, target))

    import vllm

    monkeypatch.setattr(vllm, "ModelRegistry", _FakeRegistry)
    _local_src.load("plugin").register()
    assert calls == [
        (ARCHITECTURE, "ernie4_5_moe_neuron.factory:Ernie4_5_MoeForCausalLM")
    ]


def test_model_registry_resolves_factory():
    """vLLM's ``ModelRegistry`` resolves the architecture to the factory."""
    from vllm import ModelRegistry

    factory_cls = getattr(_local_src.load(), ARCHITECTURE)
    previous = ModelRegistry.models.get(ARCHITECTURE)
    try:
        ModelRegistry.register_model(ARCHITECTURE, factory_cls)
        assert ARCHITECTURE in ModelRegistry.get_supported_archs()
        resolved = ModelRegistry._try_load_model_cls(ARCHITECTURE)
        assert resolved is factory_cls, f"Resolved class is {resolved!r}"
        assert factory_cls.__module__ == f"{_local_src.SRC_PACKAGE}.factory"
    finally:
        if previous is not None:
            ModelRegistry.models[ARCHITECTURE] = previous


# =============================================================================
# Config
# =============================================================================


def _check_geometry(cfg) -> None:
    assert cfg.hidden_size == 2560
    assert cfg.intermediate_size == 12288
    assert cfg.num_hidden_layers == 28
    assert cfg.num_attention_heads == 20
    assert cfg.num_key_value_heads == 4
    assert cfg.head_dim == 128
    assert cfg.vocab_size == 103424
    assert cfg.max_position_embeddings == 131072
    assert cfg.rope_theta == 500000.0
    assert cfg.rms_norm_eps == pytest.approx(1e-5)
    assert cfg.tie_word_embeddings is True
    assert cfg.use_bias is False
    assert cfg.torch_dtype == torch.bfloat16
    assert (cfg.moe_num_experts, cfg.moe_k) == (64, 6)
    assert cfg.moe_intermediate_size == 1536
    assert cfg.moe_num_shared_experts == 2
    assert cfg.shared_intermediate_size == 3072
    assert cfg.moe_norm_min == pytest.approx(1e-12)
    assert (cfg.moe_layer_start_index, cfg.moe_layer_end_index) == (1, 27)


def test_config_from_checkpoint():
    """The config reads the ERNIE-4.5-21B-A3B geometry from both config forms."""
    config_cls = _local_src.load("config").Ernie45MoeConfig
    _check_geometry(config_cls.from_configs(_config_dict()))
    _check_geometry(config_cls.from_configs(_hf_config()))
    # The checkpoint has no head_dim key. The HF attention then uses
    # hidden_size // num_attention_heads.
    assert "head_dim" not in _config_dict()

    factory_cls = _local_src.load("factory").Ernie4_5_MoeForCausalLM
    factory_cls._validate_config(_hf_config(), None)
    factory_cls._validate_config(_config_dict(), None)


def test_moe_layer_rule_matches_hf():
    """``is_moe_layer`` must give the layer types of the HF decoder layer."""
    from transformers.models.ernie4_5_moe.modeling_ernie4_5_moe import (
        Ernie4_5_MoeModel,
        Ernie4_5_MoeSparseMoeBlock,
    )

    config_cls = _local_src.load("config").Ernie45MoeConfig
    cfg = config_cls.from_configs(_hf_config())
    assert not cfg.is_moe_layer(0)
    assert all(cfg.is_moe_layer(i) for i in range(1, 28))

    # A shallow HF model with an interval of 2 and a late start: the rule must
    # match the module types that transformers builds.
    hf_cfg = _hf_config()
    hf_cfg.num_hidden_layers = 6
    hf_cfg.moe_layer_start_index = 2
    hf_cfg.moe_layer_end_index = 4
    hf_cfg.moe_layer_interval = 2
    hf_cfg.hidden_size = 128
    hf_cfg.intermediate_size = 64
    hf_cfg.moe_intermediate_size = 32
    hf_cfg.moe_num_experts = 8
    hf_cfg.num_attention_heads = 1
    hf_cfg.num_key_value_heads = 1
    hf_cfg.vocab_size = 64
    with torch.device("meta"):
        hf_model = Ernie4_5_MoeModel(hf_cfg)
    ours = config_cls.from_configs(hf_cfg)
    for i, layer in enumerate(hf_model.layers):
        assert ours.is_moe_layer(i) == isinstance(
            layer.mlp, Ernie4_5_MoeSparseMoeBlock
        ), f"layer {i}"


_BAD_OVERRIDES = [
    ({"torch_dtype": torch.float16}, "bfloat16 only"),
    ({"dtype": "float32"}, "bfloat16 only"),
    ({"use_bias": True}, "use_bias"),
    ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "RoPE type"),
    (
        {"rope_parameters": {"rope_type": "yarn", "rope_theta": 5e5, "factor": 4.0}},
        "RoPE type",
    ),
    ({"hidden_act": "gelu"}, "activation"),
    ({"quantization_config": {"quant_method": "fp8"}}, "Quantized"),
]


@pytest.mark.parametrize("override, message", _BAD_OVERRIDES)
def test_validate_config_rejects(override, message):
    """The factory stops at construction for a configuration it cannot serve."""
    factory_cls = _local_src.load("factory").Ernie4_5_MoeForCausalLM
    bad = {**_config_dict(), **override}
    if "rope_parameters" in override:
        bad.pop("rope_scaling", None)
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(bad, None)


def test_prefill_chunking_needs_segmented_prefill():
    """A prompt that prefills in more than one step needs segmented prefill.

    Without segmented prefill the prefill attention reads only the tokens of
    the current step, so the factory rejects ``max_num_batched_tokens`` below
    ``max_model_len``.
    """
    from vllm_neuron.model.neuron_config import NeuronConfig

    check = _local_src.load("factory").Ernie4_5_MoeForCausalLM
    check = check._validate_prefill_chunking

    # The tested setup: one prefill step for the whole model length.
    check(NeuronConfig(), max_num_batched_tokens=4096, max_model_len=4096)
    check(None, max_num_batched_tokens=4096, max_model_len=4096)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(NeuronConfig(), max_num_batched_tokens=1024, max_model_len=4096)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(None, max_num_batched_tokens=1024, max_model_len=4096)
    # Segmented prefill attends to the cached context of the earlier steps.
    segmented = NeuronConfig()
    segmented.kv_segment_size_buckets = [1024]
    check(segmented, max_num_batched_tokens=1024, max_model_len=4096)


def test_factory_reads_the_engine_scheduler_config(monkeypatch):
    """The factory reads the token budget and the model length of the engine.

    vLLM sets the current ``VllmConfig`` while it builds the model, so the
    factory checks the scheduler of the engine that builds it.
    """
    from types import SimpleNamespace

    import vllm.config.vllm as vllm_config_module

    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_cls = _local_src.load("factory").Ernie4_5_MoeForCausalLM

    def engine_config(max_num_batched_tokens: int, max_model_len: int):
        return SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=max_model_len),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=max_num_batched_tokens
            ),
        )

    # Outside an engine there is no current config, and the check passes.
    monkeypatch.setattr(
        vllm_config_module, "get_current_vllm_config_or_none", lambda: None
    )
    factory_cls._validate_scheduler_config(NeuronConfig())

    monkeypatch.setattr(
        vllm_config_module,
        "get_current_vllm_config_or_none",
        lambda: engine_config(4096, 4096),
    )
    factory_cls._validate_scheduler_config(NeuronConfig())

    # A 384-token budget is not a segment size, so segmented prefill stays
    # off, and a 1024-token prompt would prefill in more than one step.
    monkeypatch.setattr(
        vllm_config_module,
        "get_current_vllm_config_or_none",
        lambda: engine_config(384, 1024),
    )
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_cls._validate_scheduler_config(NeuronConfig())


def test_integration_test_pins_the_revision():
    """The integration test pins the same 40-hex revision as the helpers."""
    assert re.fullmatch(r"[0-9a-f]{40}", _utils.REVISION)
    text = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{_utils.REVISION}"' in text
    assert f'MODEL_ID = "{_utils.MODEL_ID}"' in text
    assert f'CHECKPOINT_ENV = "{_utils.CHECKPOINT_ENV}"' in text
