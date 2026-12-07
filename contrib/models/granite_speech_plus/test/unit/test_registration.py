# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration tests for the Granite Speech Plus contrib model (CPU).

1. ``test_plugin_entry_point``: ``pyproject.toml`` points vLLM's
   ``vllm.general_plugins`` group at ``src/plugin.py``, and ``register()``
   maps the checkpoint's architecture string to the factory, lazily and more
   than once.
2. ``test_factory_is_text_generation_model``: vLLM's registry resolves the
   architecture to the factory, and sees a text generation model that takes
   no multimodal input.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/granite_speech_plus/test/unit/test_registration.py -v
"""

import tomllib
from pathlib import Path

import pytest

from _local_src import src_module, src_package
from granite_speech_plus_test_utils import ARCHITECTURE, config_dir, read_json

PACKAGE = "granite_speech_plus_neuron"


@pytest.fixture
def restore_registry(monkeypatch):
    """Keep the registrations of a test out of the other tests of the session."""
    from vllm import ModelRegistry

    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))


def test_plugin_entry_point(restore_registry):
    """The general-plugin entry point registers the factory for the checkpoint."""
    from vllm import ModelRegistry

    assert read_json(config_dir(), "config.json")["architectures"] == [ARCHITECTURE]

    folder = Path(__file__).resolve().parents[2]
    with open(folder / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {PACKAGE: f"{PACKAGE}.plugin:register"}
    assert project["tool"]["setuptools"]["package-dir"] == {PACKAGE: "src"}

    plugin = src_module("plugin")
    assert plugin.ARCHITECTURE == ARCHITECTURE
    # register() is safe to call more than once, and stores a lazy entry: vLLM
    # imports the factory module only when it builds the model.
    plugin.register()
    plugin.register()
    entry = ModelRegistry.models[ARCHITECTURE]
    assert type(entry).__name__ == "_LazyRegisteredModel"
    # The installed package is ``granite_speech_plus_neuron``, which maps to
    # ``src/``.
    assert (entry.module_name, entry.class_name) == (
        f"{PACKAGE}.factory",
        ARCHITECTURE,
    )
    assert plugin.FACTORY == f"{entry.module_name}:{entry.class_name}"
    assert getattr(src_package(), ARCHITECTURE) is getattr(
        src_module("factory"), ARCHITECTURE
    )


def test_factory_is_text_generation_model(restore_registry):
    """vLLM sees a text generation model that takes no multimodal input."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
        is_vllm_model,
    )

    factory = getattr(src_package(), ARCHITECTURE)
    assert is_vllm_model(factory)
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)
    assert not supports_multimodal(factory)

    ModelRegistry.register_model(ARCHITECTURE, factory)
    assert ModelRegistry.models[ARCHITECTURE].load_model_cls() is factory
    info = ModelRegistry.models[ARCHITECTURE].inspect_model_cls()
    assert info.is_text_generation_model
    assert not info.supports_multimodal
