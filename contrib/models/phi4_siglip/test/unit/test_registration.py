# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the Phi-4-reasoning-vision contrib model. CPU only.

These tests check:

1. ``pyproject.toml`` declares one ``vllm.general_plugins`` entry point with a
   unique name, and maps the ``phi4_siglip_neuron`` package to ``src/``.
2. ``plugin.register()`` registers the checkpoint architecture with vLLM's
   ``ModelRegistry`` through the lazy ``"module:Class"`` string, registers the
   ``phi4-siglip`` HF config class, and is safe to call more than once.
3. The factory passes vLLM's text generation checks and is not a multimodal
   model.
4. ``AutoConfig`` reads the pinned ``config.json`` into the native config
   class. The test directory has no remote code file, so a read through the
   remote code would fail.

A contrib model is not in ``vllm_neuron.model.registry.get_models()`` by
design, so the tests check vLLM's ``ModelRegistry`` and the entry point.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/phi4_siglip/test/unit -v
"""

import importlib.util
import pathlib
import sys
import tomllib

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_phi4_siglip_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.helper("phi4_siglip_test_utils")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = "phi4_siglip_neuron"


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entry of the architecture after a test."""
    from vllm import ModelRegistry

    arch = _utils.ARCHITECTURE
    saved = ModelRegistry.models.get(arch)
    yield arch
    if saved is None:
        ModelRegistry.models.pop(arch, None)
    else:
        ModelRegistry.models[arch] = saved


def test_entry_point_in_pyproject():
    """The folder installs one uniquely named general-plugin entry point."""
    with open(FOLDER / "pyproject.toml", "rb") as f:
        pyproject = tomllib.load(f)

    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {PACKAGE: f"{PACKAGE}.plugin:register"}
    # vLLM keys plugins by name. vllm-neuron's own entry point is "neuron".
    assert PACKAGE != "neuron"
    assert pyproject["tool"]["setuptools"]["package-dir"] == {PACKAGE: "src"}
    assert pyproject["tool"]["setuptools"]["packages"] == [PACKAGE]
    assert pyproject["project"]["dependencies"] == []


def test_register_is_lazy_and_idempotent(restore_registry):
    """register() names the factory by string, and a second call changes nothing."""
    from transformers import CONFIG_MAPPING
    from vllm import ModelRegistry

    plugin = _local_src.load("plugin")
    arch = restore_registry

    # The architecture is the one in the checkpoint's config.json.
    assert _utils.PINNED_CONFIG["architectures"] == [plugin.ARCHITECTURE]
    assert plugin.ARCHITECTURE == arch

    plugin.register()
    plugin.register()
    entry = ModelRegistry.models[arch]
    assert type(entry).__name__ == "_LazyRegisteredModel"
    assert entry.module_name == f"{PACKAGE}.factory"
    assert plugin.FACTORY == f"{entry.module_name}:{entry.class_name}"

    # The string names the factory class of src/factory.py.
    factory_module = _local_src.load("factory")
    assert hasattr(factory_module, entry.class_name)
    assert getattr(_local_src.load(), entry.class_name) is getattr(
        factory_module, entry.class_name
    )

    # The HF config class of the checkpoint model type is registered.
    hf_config_module = _local_src.load("hf_config")
    assert CONFIG_MAPPING["phi4-siglip"] is hf_config_module.Phi4SiglipHFConfig


def test_factory_is_text_generation_model(restore_registry):
    """vLLM sees a text generation model that takes no multimodal input."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
    )

    factory = _local_src.load().Phi4ForCausalLMV
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)
    assert not supports_multimodal(factory)

    # The registry resolves the architecture to the factory class.
    arch = restore_registry
    ModelRegistry.register_model(arch, factory)
    assert ModelRegistry.models[arch].load_model_cls() is factory
    info = ModelRegistry.models[arch].inspect_model_cls()
    assert info.is_text_generation_model
    assert not info.supports_multimodal


def test_autoconfig_reads_pinned_config_without_remote_code(tmp_path):
    """AutoConfig builds the native config from the pinned config.json.

    ``config.json`` keeps its ``auto_map`` to the remote code, and the
    directory has no remote code file, so the read passes only through the
    registered native class.
    """
    from transformers import AutoConfig

    hf_config_module = _local_src.load("hf_config")
    hf_config_module.register_hf_config()
    directory = _utils.write_config(str(tmp_path), _utils.PINNED_CONFIG)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]

    for trust_remote_code in (False, True):
        config = AutoConfig.from_pretrained(
            directory, trust_remote_code=trust_remote_code
        )
        assert type(config) is hf_config_module.Phi4SiglipHFConfig
        assert config.model_type == "phi4-siglip"
        assert config.architectures == ["Phi4ForCausalLMV"]
        assert config.num_hidden_layers == 40
        assert config.num_attention_heads == 40
        assert config.num_key_value_heads == 10
        assert config.vocab_size == 100352
        assert config.tie_word_embeddings is False
        assert config.torch_dtype == torch.bfloat16
        assert config.mm_projector_type == "mlp2x_gelu"
        # The text decoder config drops vision_config, so vLLM Neuron
        # configures no vision encoder for it.
        assert not hasattr(config, "vision_config")
        assert "vision_config" not in config.to_dict()
