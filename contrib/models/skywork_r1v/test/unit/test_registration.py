# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the Skywork-R1V contrib model. CPU only.

These tests check:

1. ``pyproject.toml`` declares one ``vllm.general_plugins`` entry point with a
   unique name, and maps the ``skywork_r1v_neuron`` package to ``src/``.
2. ``plugin.register()`` registers the checkpoint architecture with vLLM's
   ``ModelRegistry`` through the lazy ``"module:Class"`` string, and is safe to
   call more than once.
3. The factory passes vLLM's text generation checks and is a multimodal model
   with vLLM's InternVL-family processor of this architecture, so the front
   end accepts image inputs.
4. The tests and the README pin the same checkpoint revision.

A contrib model is not in ``vllm_neuron.model.registry.get_models()`` by
design, so the tests check vLLM's ``ModelRegistry`` and the entry point.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/skywork_r1v/test/unit -v
"""

import importlib.util
import pathlib
import re
import sys
import tomllib

import pytest


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_skywork_r1v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("skywork_r1v_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = "skywork_r1v_neuron"


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entry of the architecture after a test.

    ``register()`` also adds the tokenizer mode, so the tokenizer and renderer
    registries are restored too.
    """
    from vllm import ModelRegistry
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers import TokenizerRegistry

    arch = _reference.ARCHITECTURE
    saved = ModelRegistry.models.get(arch)
    tokenizers = dict(TokenizerRegistry.tokenizers)
    renderers = dict(RENDERER_REGISTRY.renderers)
    yield arch
    if saved is None:
        ModelRegistry.models.pop(arch, None)
    else:
        ModelRegistry.models[arch] = saved
    TokenizerRegistry.tokenizers.clear()
    TokenizerRegistry.tokenizers.update(tokenizers)
    RENDERER_REGISTRY.renderers.clear()
    RENDERER_REGISTRY.renderers.update(renderers)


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
    assert pyproject["project"]["requires-python"] == ">=3.11"


def test_register_is_lazy_and_idempotent(restore_registry):
    """register() names the factory by string, and a second call changes nothing."""
    from vllm import ModelRegistry

    plugin = _local_src.load("plugin")
    arch = restore_registry

    # The architecture is the one in the checkpoint's config.json.
    assert _reference.PINNED_CONFIG["architectures"] == [plugin.ARCHITECTURE]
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


def test_factory_is_multimodal_generation_model(restore_registry):
    """vLLM sees a multimodal text generation model with the InternVL processor."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
    )
    from vllm.model_executor.models.internvl import (
        BaseInternVLDummyInputsBuilder,
        BaseInternVLMultiModalProcessor,
    )
    from vllm.model_executor.models.skyworkr1v import SkyworkR1VProcessingInfo

    factory = _local_src.load().SkyworkR1VChatModel
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)
    assert supports_multimodal(factory)
    assert factory.get_placeholder_str("image", 0) == "<image>"
    with pytest.raises(ValueError):
        factory.get_placeholder_str("video", 0)

    processor_factory = factory._processor_factory
    assert processor_factory.processor is BaseInternVLMultiModalProcessor
    assert processor_factory.info is SkyworkR1VProcessingInfo
    assert processor_factory.dummy_inputs is BaseInternVLDummyInputsBuilder

    # The registry resolves the architecture to the factory class.
    arch = restore_registry
    ModelRegistry.register_model(arch, factory)
    assert ModelRegistry.models[arch].load_model_cls() is factory
    info = ModelRegistry.models[arch].inspect_model_cls()
    assert info.is_text_generation_model
    assert info.supports_multimodal


def test_checkpoint_is_pinned_revision():
    """The tests and the README pin one 40-character revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    test_model = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_model
    readme = (FOLDER / "README.md").read_text()
    found = set(re.findall(r"\b[0-9a-f]{40}\b", readme))
    assert found == {revision}, f"README revisions: {sorted(found)}"
