# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the Cosmos3 contrib model. CPU only.

1. ``pyproject.toml`` declares the ``vllm.general_plugins`` entry point and
   maps ``src/`` to the ``cosmos3_neuron`` package.
2. ``register()`` registers the architecture with vLLM's ``ModelRegistry`` in
   the lazy ``"<module>:<class>"`` form, and a second call is safe.
3. vLLM sees the factory as a text generation model: it does not implement the
   multimodal interface or M-RoPE, so vLLM accepts text prompts only and the
   model runner gives standard positions.
4. The checkpoint revision is pinned to one 40-character SHA in the tests and
   both READMEs.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/cosmos3/test/unit -v
"""

import importlib.util
import pathlib
import re
import sys
import tomllib

import pytest

FOLDER = pathlib.Path(__file__).resolve().parents[2]


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_cosmos3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("cosmos3_reference")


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


def test_pyproject_entry_point():
    with open(FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"cosmos3_neuron": "cosmos3_neuron.plugin:register"}
    assert project["project"]["name"] == "vllm-neuron-contrib-cosmos3"
    assert project["project"]["dependencies"] == []
    assert project["tool"]["setuptools"]["package-dir"] == {"cosmos3_neuron": "src"}


def test_register_is_lazy_and_repeatable(restore_registry):
    from vllm import ModelRegistry

    plugin = _local_src.load("plugin")
    assert plugin.ARCHITECTURE == restore_registry
    plugin.register()
    plugin.register()
    entry = ModelRegistry.models[restore_registry]
    # The lazy form: vLLM imports the factory only when it builds the model.
    assert type(entry).__name__ == "_LazyRegisteredModel"
    assert (entry.module_name, entry.class_name) == (
        "cosmos3_neuron.factory",
        "Cosmos3ForConditionalGeneration",
    )


def test_factory_is_a_text_generation_model(restore_registry):
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import (
        supports_mrope,
        supports_multimodal,
    )
    from vllm.model_executor.models.interfaces_base import is_text_generation_model

    from vllm_neuron.model.interfaces import SupportsMRoPE

    factory = _local_src.load().Cosmos3ForConditionalGeneration
    ModelRegistry.register_model(restore_registry, factory)
    assert ModelRegistry.models[restore_registry].model_cls is factory
    assert is_text_generation_model(factory)
    assert not supports_multimodal(factory)
    assert not supports_mrope(factory)
    # The model that the runner builds has no M-RoPE positions either.
    model_cls = _local_src.load("model").Cosmos3ForCausalLM
    assert not hasattr(model_cls, "get_mrope_input_positions")
    assert not issubclass(model_cls, SupportsMRoPE)
    assert callable(factory.from_configs)


def test_checkpoint_is_pinned_revision():
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    test_file = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_file
    for path in (
        FOLDER / "README.md",
        FOLDER / "src" / "README.md",
        FOLDER / "test" / "integration" / "test_model.py",
    ):
        text = path.read_text()
        assert revision in text, path
        # No other 40-character SHA appears next to the checkpoint.
        assert set(re.findall(r"\b[0-9a-f]{40}\b", text)) == {revision}, path
