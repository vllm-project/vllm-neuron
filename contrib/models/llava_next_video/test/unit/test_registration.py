# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the LLaVA-NeXT-Video contrib model. CPU only.

These tests check:

1. ``pyproject.toml`` declares one ``vllm.general_plugins`` entry point with a
   unique name, and maps the ``llava_next_video_neuron`` package to ``src/``.
2. ``plugin.register()`` registers the checkpoint architecture with vLLM's
   ``ModelRegistry`` through the lazy ``"module:Class"`` string, and is safe to
   call more than once.
3. vLLM ships its own class for the architecture, and the registration
   replaces it.
4. The factory passes vLLM's text generation checks and is a multimodal model
   with vLLM's LLaVA-NeXT-Video processor, so the front end accepts video
   inputs.
5. The built model has the methods that the Neuron model runner calls.
6. The tests and both READMEs pin the same checkpoint revision.

A contrib model is not in ``vllm_neuron.model.registry.get_models()`` by
design, so the tests check vLLM's ``ModelRegistry`` and the entry point.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/llava_next_video/test/unit -v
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
    name = "contrib_llava_next_video_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("llava_next_video_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = "llava_next_video_neuron"


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entry of the architecture after a test."""
    from vllm import ModelRegistry

    arch = _reference.ARCHITECTURE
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
    assert pyproject["project"]["requires-python"] == ">=3.11"


def test_register_is_lazy_and_idempotent(restore_registry):
    """register() names the factory by string, and a second call changes nothing."""
    from vllm import ModelRegistry

    plugin = _local_src.load("plugin")
    arch = restore_registry

    # The architecture is the one in the checkpoint's config.json.
    assert _reference.read_config()["architectures"] == [plugin.ARCHITECTURE]
    assert plugin.ARCHITECTURE == arch

    # vLLM ships its own class for this architecture. The registration
    # replaces it.
    before = ModelRegistry.models[arch]
    assert "vllm.model_executor.models.llava_next_video" in str(
        getattr(before, "module_name", "")
    )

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
    """vLLM sees a multimodal text generation model with the video processor."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
    )
    from vllm.model_executor.models.llava_next_video import (
        LlavaNextVideoDummyInputsBuilder,
        LlavaNextVideoMultiModalProcessor,
        LlavaNextVideoProcessingInfo,
    )

    factory = _local_src.load().LlavaNextVideoForConditionalGeneration
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)
    assert supports_multimodal(factory)
    assert factory.get_placeholder_str("video", 0) == "<video>"
    with pytest.raises(ValueError, match="video inputs only"):
        factory.get_placeholder_str("image", 0)

    processor_factory = factory._processor_factory
    assert processor_factory.processor is LlavaNextVideoMultiModalProcessor
    assert processor_factory.info is LlavaNextVideoProcessingInfo
    assert processor_factory.dummy_inputs is LlavaNextVideoDummyInputsBuilder

    # The registry resolves the architecture to the factory class.
    arch = restore_registry
    ModelRegistry.register_model(arch, factory)
    assert ModelRegistry.models[arch].load_model_cls() is factory
    info = ModelRegistry.models[arch].inspect_model_cls()
    assert info.is_text_generation_model
    assert info.supports_multimodal


def test_model_declares_the_runner_interfaces():
    """The built model has the encoder warmup methods and the runner methods."""
    from vllm_neuron.model.interfaces import SupportsEncoderWarmup

    model_cls = _local_src.load("model").LlavaNextVideoForConditionalGeneration
    assert issubclass(model_cls, SupportsEncoderWarmup)
    for name in (
        "embed_multimodal",
        "get_encoder",
        "build_encoder_synthetic_inputs",
        "get_kv_spec",
        "bind_kv_cache",
        "load_weights",
        "from_configs",
    ):
        assert callable(getattr(model_cls, name)), name


def test_checkpoint_is_pinned_revision():
    """The tests and both READMEs pin one 40-character revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    test_model = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_model
    for readme in (FOLDER / "README.md", FOLDER / "src" / "README.md"):
        found = set(re.findall(r"\b[0-9a-f]{40}\b", readme.read_text()))
        assert found <= {revision}, f"{readme.name} revisions: {sorted(found)}"
    found = set(re.findall(r"\b[0-9a-f]{40}\b", (FOLDER / "README.md").read_text()))
    assert found == {revision}
