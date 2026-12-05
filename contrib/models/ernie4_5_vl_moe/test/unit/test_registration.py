# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the ERNIE 4.5 VL MoE contrib model. CPU only.

These tests check:

1. ``pyproject.toml`` declares one ``vllm.general_plugins`` entry point with a
   unique name, and maps the ``ernie4_5_vl_moe_neuron`` package to ``src/``.
2. ``plugin.register()`` registers the checkpoint architecture with vLLM's
   ``ModelRegistry`` through the lazy ``"module:Class"`` string, registers the
   ``ernie4_5_vl`` tokenizer mode with vLLM's ``TokenizerRegistry`` and its
   renderer (vLLM's ``HfRenderer``) with vLLM's renderer registry, and is safe
   to call more than once.
3. The factory passes vLLM's text generation checks and is not a multimodal
   model, so vLLM serves the checkpoint as a text model.

A contrib model is not in ``vllm_neuron.model.registry.get_models()`` by
design, so the tests check vLLM's registries and the entry point.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ernie4_5_vl_moe/test/unit -v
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
    name = "contrib_ernie4_5_vl_moe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ernie4_5_vl_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = "ernie4_5_vl_moe_neuron"


@pytest.fixture
def restore_registries():
    """Restore vLLM's model, tokenizer and renderer registry entries after a test."""
    from vllm import ModelRegistry
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers import TokenizerRegistry

    arch = _reference.ARCHITECTURE
    mode = _local_src.load("plugin").TOKENIZER_MODE
    saved_model = ModelRegistry.models.get(arch)
    saved_tokenizer = TokenizerRegistry.tokenizers.get(mode)
    saved_renderer = RENDERER_REGISTRY.renderers.get(mode)
    yield arch, mode
    if saved_model is None:
        ModelRegistry.models.pop(arch, None)
    else:
        ModelRegistry.models[arch] = saved_model
    if saved_tokenizer is None:
        TokenizerRegistry.tokenizers.pop(mode, None)
    else:
        TokenizerRegistry.tokenizers[mode] = saved_tokenizer
    if saved_renderer is None:
        RENDERER_REGISTRY.renderers.pop(mode, None)
    else:
        RENDERER_REGISTRY.renderers[mode] = saved_renderer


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


def test_register_is_lazy_and_idempotent(restore_registries):
    """register() names the factory, the tokenizer and the renderer by string."""
    from vllm import ModelRegistry
    from vllm.renderers.hf import HfRenderer
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers import TokenizerRegistry

    plugin = _local_src.load("plugin")
    arch, mode = restore_registries

    # The architecture is the one in the checkpoint's config.json.
    assert _reference.read_config_json()["architectures"] == [plugin.ARCHITECTURE]
    assert plugin.ARCHITECTURE == arch

    plugin.register()
    plugin.register()
    entry = ModelRegistry.models[arch]
    assert type(entry).__name__ == "_LazyRegisteredModel"
    assert entry.module_name == f"{PACKAGE}.factory"
    assert plugin.FACTORY == f"{entry.module_name}:{entry.class_name}"
    assert TokenizerRegistry.tokenizers[mode] == (
        f"{PACKAGE}.tokenizer",
        "Ernie4_5_VLTokenizerLoader",
    )
    # vLLM builds an engine's renderer from the tokenizer mode, so the mode
    # needs a renderer entry too. It is the renderer of vLLM's "hf" mode.
    assert RENDERER_REGISTRY.renderers[mode] == ("vllm.renderers.hf", "HfRenderer")
    assert RENDERER_REGISTRY.load_renderer_cls(mode) is HfRenderer
    assert RENDERER_REGISTRY.load_renderer_cls(
        "hf"
    ) is RENDERER_REGISTRY.load_renderer_cls(mode)

    # The strings name the classes of src/factory.py and src/tokenizer.py.
    factory_module = _local_src.load("factory")
    assert hasattr(factory_module, entry.class_name)
    assert getattr(_local_src.load(), entry.class_name) is getattr(
        factory_module, entry.class_name
    )
    tokenizer_module = _local_src.load("tokenizer")
    assert hasattr(tokenizer_module, plugin.TOKENIZER_CLASS)
    assert tokenizer_module.TOKENIZER_MODE == mode


def test_factory_is_text_generation_model(restore_registries):
    """vLLM sees a text generation model that takes no multimodal input."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
    )

    factory = _local_src.load().Ernie4_5_VLMoeForConditionalGeneration
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)
    assert not supports_multimodal(factory)

    # vLLM's own entry for the architecture is its multimodal class. The
    # registration replaces it.
    arch, _ = restore_registries
    assert arch in ModelRegistry.get_supported_archs()
    ModelRegistry.register_model(arch, factory)
    assert ModelRegistry.models[arch].load_model_cls() is factory
    info = ModelRegistry.models[arch].inspect_model_cls()
    assert info.is_text_generation_model
    assert not info.supports_multimodal
