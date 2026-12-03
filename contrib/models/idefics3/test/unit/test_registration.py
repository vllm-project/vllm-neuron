# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the Idefics3 contrib model. CPU only.

These tests check:

1. ``pyproject.toml`` declares one ``vllm.general_plugins`` entry point with a
   unique name, and maps the ``idefics3_neuron`` package to ``src/``.
2. ``plugin.register()`` registers the checkpoint architecture with vLLM's
   ``ModelRegistry`` through the lazy ``"module:Class"`` string, and is safe to
   call more than once. Importing the package plugin module does not import
   vLLM or the factory.
3. The factory passes vLLM's text generation checks and is a multimodal model
   with vLLM's Idefics3 processor, so the front end accepts image inputs.
4. The tests and the README pin the same checkpoint revision.

A contrib model is not in ``vllm_neuron.model.registry.get_models()`` by
design, so the tests check vLLM's ``ModelRegistry`` and the entry point.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/idefics3/test/unit -v
"""

import importlib.util
import pathlib
import re
import subprocess
import sys
import tomllib

import pytest


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_idefics3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("idefics3_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = "idefics3_neuron"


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


def test_register_is_lazy_and_idempotent(restore_registry):
    """register() names the factory by string, and a second call changes nothing."""
    from vllm import ModelRegistry

    plugin = _local_src.load("plugin")
    arch = restore_registry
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


def test_plugin_import_is_cheap():
    """Importing the plugin module leaves vLLM's model code alone.

    The entry point imports ``idefics3_neuron.plugin`` in every vLLM process,
    and ``register()`` imports only ``vllm.ModelRegistry``. The check runs in a
    fresh interpreter that loads ``src/plugin.py`` by file location.
    """
    plugin = FOLDER / "src" / "plugin.py"
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('plugin', {str(plugin)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "loaded = [m for m in sys.modules if m.startswith('vllm')"
        f" or m.startswith('{PACKAGE}')]\n"
        "print(sorted(loaded))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]", out.stdout


def test_factory_is_multimodal_generation_model(restore_registry):
    """vLLM sees a multimodal text generation model with the Idefics3 processor."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.idefics3 import (
        Idefics3DummyInputsBuilder,
        Idefics3MultiModalProcessor,
        Idefics3ProcessingInfo,
    )
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
    )

    from vllm_neuron.model.interfaces import (
        SupportsEncoderBudget,
        SupportsEncoderCacheLayout,
        SupportsSpatialMerge,
    )

    factory = _local_src.load().Idefics3ForConditionalGeneration
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)
    assert supports_multimodal(factory)
    # The placeholder of vLLM's own class: the chat template has <image>.
    assert factory.get_placeholder_str("image", 1) == "<image>"
    with pytest.raises(ValueError):
        factory.get_placeholder_str("video", 1)
    for protocol in (
        SupportsSpatialMerge,
        SupportsEncoderBudget,
        SupportsEncoderCacheLayout,
    ):
        assert issubclass(factory, protocol)

    processor_factory = factory._processor_factory
    assert processor_factory.processor is Idefics3MultiModalProcessor
    assert processor_factory.info is Idefics3ProcessingInfo
    assert processor_factory.dummy_inputs is Idefics3DummyInputsBuilder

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
