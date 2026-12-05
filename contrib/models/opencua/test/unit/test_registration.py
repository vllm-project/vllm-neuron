# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the OpenCUA contrib model. CPU only.

These tests check:

1. ``pyproject.toml`` declares one ``vllm.general_plugins`` entry point with a
   unique name, and maps the ``opencua_neuron`` package to ``src/``.
2. ``plugin.register()`` registers the checkpoint architecture with vLLM's
   ``ModelRegistry`` through the lazy ``"module:Class"`` string, and is safe to
   call more than once. Before the registration, vLLM maps the architecture
   to its own multimodal class. It also registers the tokenizer mode
   ``opencua`` (by name) with vLLM's tokenizer and renderer registries.
3. The factory passes vLLM's text generation checks and is not a multimodal
   model, so vLLM serves the checkpoint as a text model and creates no
   multimodal processor for it.

A contrib model is not in ``vllm_neuron.model.registry.get_models()`` by
design, so the tests check vLLM's ``ModelRegistry`` and the entry point.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/opencua/test/unit -v
"""

import importlib.util
import pathlib
import sys
import tomllib

import pytest


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_opencua_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("opencua_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = "opencua_neuron"


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entries of the model and tokenizer mode after a test."""
    from vllm import ModelRegistry
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    arch = _reference.ARCHITECTURE
    mode = _local_src.load("plugin").TOKENIZER_MODE
    saved = [
        (registry, key, registry.get(key))
        for registry, key in (
            (ModelRegistry.models, arch),
            (TokenizerRegistry.tokenizers, mode),
            (RENDERER_REGISTRY.renderers, mode),
        )
    ]
    yield arch
    for registry, key, value in saved:
        if value is None:
            registry.pop(key, None)
        else:
            registry[key] = value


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
    from vllm import ModelRegistry

    plugin = _local_src.load("plugin")
    arch = restore_registry

    # The architecture is the one in the checkpoint's config.json.
    assert _reference.read_config_json()["architectures"] == [plugin.ARCHITECTURE]
    assert plugin.ARCHITECTURE == arch

    # Without this package, vLLM maps the architecture to its own class.
    upstream = ModelRegistry.models[arch]
    assert upstream.module_name == "vllm.model_executor.models.opencua"
    assert upstream.inspect_model_cls().supports_multimodal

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


def test_register_adds_tokenizer_mode(restore_registry):
    """register() adds the tokenizer mode by name, with vLLM's HF renderer."""
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    plugin = _local_src.load("plugin")
    tokenizer = _local_src.load("tokenizer")
    assert plugin.TOKENIZER_MODE == tokenizer.TOKENIZER_MODE == "opencua"
    assert hasattr(tokenizer, plugin.TOKENIZER_CLASS)

    plugin.register()
    plugin.register()
    assert TokenizerRegistry.tokenizers["opencua"] == (
        f"{PACKAGE}.tokenizer",
        "OpenCUATokenizer",
    )
    assert RENDERER_REGISTRY.renderers["opencua"] == ("vllm.renderers.hf", "HfRenderer")
    assert RENDERER_REGISTRY.load_renderer_cls("opencua").__name__ == "HfRenderer"


def test_factory_is_text_generation_model(restore_registry):
    """vLLM sees a text generation model that takes no multimodal input."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
    )

    factory = _local_src.load().OpenCUAForConditionalGeneration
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
