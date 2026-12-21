# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the LLaVA-1.5 contrib model. CPU only.

These tests check:

1. ``pyproject.toml`` declares one ``vllm.general_plugins`` entry point with a
   unique name, and maps the ``llava_neuron`` package to ``src/``.
2. ``plugin.register()`` registers the checkpoint architecture with vLLM's
   ``ModelRegistry`` through the lazy ``"module:Class"`` string, and is safe to
   call more than once.
3. The factory passes vLLM's text generation checks and is a multimodal model
   with vLLM's LLaVA processor, so the front end accepts image inputs.
4. The tests and the READMEs pin the same checkpoint revision.

A contrib model is not in ``vllm_neuron.model.registry.get_models()`` by
design, so the tests check vLLM's ``ModelRegistry`` and the entry point.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/llava/test/unit -v
"""

import pathlib
import re
import tomllib

import llava_test_utils as utils
import pytest
from _local_src import src_module, src_package

FOLDER = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = "llava_neuron"


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entry of the architecture after a test."""
    from vllm import ModelRegistry

    arch = utils.ARCHITECTURE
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
    assert pyproject["project"]["name"] == "vllm-neuron-contrib-llava"
    assert pyproject["tool"]["setuptools"]["package-dir"] == {PACKAGE: "src"}
    assert pyproject["tool"]["setuptools"]["packages"] == [PACKAGE]
    assert pyproject["project"]["dependencies"] == []
    assert pyproject["project"]["requires-python"] == ">=3.11"


def test_register_is_lazy_and_idempotent(restore_registry):
    """register() names the factory by string, and a second call changes nothing."""
    from vllm import ModelRegistry

    plugin = src_module("plugin")
    arch = restore_registry

    # The architecture is the one in the checkpoint's config.json.
    assert utils.PINNED_CONFIG["architectures"] == [plugin.ARCHITECTURE]
    assert plugin.ARCHITECTURE == arch

    plugin.register()
    plugin.register()
    entry = ModelRegistry.models[arch]
    assert type(entry).__name__ == "_LazyRegisteredModel"
    assert entry.module_name == f"{PACKAGE}.factory"
    assert plugin.FACTORY == f"{entry.module_name}:{entry.class_name}"

    # The string names the factory class of src/factory.py.
    factory_module = src_module("factory")
    assert hasattr(factory_module, entry.class_name)
    assert getattr(src_package(), entry.class_name) is getattr(
        factory_module, entry.class_name
    )


def test_factory_is_multimodal_generation_model(restore_registry):
    """vLLM sees a multimodal text generation model with the LLaVA processor."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
    )
    from vllm.model_executor.models.llava import (
        LlavaDummyInputsBuilder,
        _build_llava_or_pixtral_hf_info,
        _build_llava_or_pixtral_hf_processor,
    )
    from vllm.model_executor.models.llava import (
        LlavaForConditionalGeneration as VllmLlava,
    )

    factory = src_package().LlavaForConditionalGeneration
    assert factory is not VllmLlava
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)
    assert supports_multimodal(factory)
    # The chat template placeholder of vLLM's own class.
    assert factory.get_placeholder_str("image", 0) == "<image>"
    assert factory.get_placeholder_str("image", 0) == (
        VllmLlava.get_placeholder_str("image", 0)
    )
    with pytest.raises(ValueError):
        factory.get_placeholder_str("video", 0)

    processor_factory = factory._processor_factory
    assert processor_factory.processor is _build_llava_or_pixtral_hf_processor
    assert processor_factory.info is _build_llava_or_pixtral_hf_info
    assert processor_factory.dummy_inputs is LlavaDummyInputsBuilder

    # The registry resolves the architecture to the factory class.
    arch = restore_registry
    ModelRegistry.register_model(arch, factory)
    assert ModelRegistry.models[arch].load_model_cls() is factory
    info = ModelRegistry.models[arch].inspect_model_cls()
    assert info.is_text_generation_model
    assert info.supports_multimodal


def test_checkpoint_is_pinned_revision():
    """The tests and the READMEs pin one 40-character revision."""
    revision = utils.HF_REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    for name in ("README.md", "src/README.md"):
        text = (FOLDER / name).read_text()
        found = set(re.findall(r"\b[0-9a-f]{40}\b", text))
        assert found == {revision}, f"{name} revisions: {sorted(found)}"
