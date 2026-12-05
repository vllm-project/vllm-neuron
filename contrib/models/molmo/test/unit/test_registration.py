# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the Molmo contrib model. CPU only.

These tests check:

1. ``pyproject.toml`` declares one ``vllm.general_plugins`` entry point with a
   unique name, and maps the ``molmo_neuron`` package (and its ``kernels``
   subpackage) to ``src/``.
2. ``plugin.register()`` registers the factory of this folder for
   ``MolmoForCausalLM`` through the lazy ``"module:Class"`` string, in place
   of vLLM's own class. A second call changes nothing. Importing the package
   does not import the factory or vLLM.
3. The factory passes vLLM's text generation checks and is not a multimodal
   model, so vLLM serves the checkpoint as a text model.
4. vLLM parses the config of the pinned checkpoint with its remote config
   class (``trust_remote_code``), and the factory's config maps it.
5. The tests and the README pin the same checkpoint revision.

A contrib model is not in ``vllm_neuron.model.registry.get_models()`` by
design, so the tests check vLLM's ``ModelRegistry`` and the entry point.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/molmo/test/unit -v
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
    name = "contrib_molmo_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("molmo_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = "molmo_neuron"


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
    assert pyproject["project"]["name"] == "vllm-neuron-contrib-molmo"
    assert pyproject["tool"]["setuptools"]["package-dir"] == {PACKAGE: "src"}
    assert pyproject["tool"]["setuptools"]["packages"] == [
        PACKAGE,
        f"{PACKAGE}.kernels",
    ]
    assert pyproject["project"]["dependencies"] == []


def test_packages_cover_every_src_directory():
    """``packages`` lists src/ and each of its subdirectories."""
    subdirs = sorted(
        p.name
        for p in (FOLDER / "src").iterdir()
        if p.is_dir() and p.name != "__pycache__"
    )
    assert subdirs == ["kernels"]
    assert (FOLDER / "src" / "kernels" / "__init__.py").is_file()


def test_register_is_lazy_and_idempotent(restore_registry):
    """register() replaces vLLM's class with the factory, by string."""
    from vllm import ModelRegistry

    plugin = _local_src.load("plugin")
    arch = restore_registry

    # The architecture is the one of the checkpoint's config.json.
    raw = _reference.read_config_json()
    assert raw["architectures"] == [plugin.ARCHITECTURE]
    assert plugin.ARCHITECTURE == arch

    # vLLM ships its own class for the architecture. The registration
    # replaces it.
    upstream = ModelRegistry.models[arch]
    assert upstream.module_name.startswith("vllm.model_executor.models.")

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


def test_package_import_does_not_import_the_factory():
    """Importing the package and its plugin module leaves vLLM's model code alone.

    The entry point imports ``molmo_neuron.plugin`` in every vLLM process. The
    package names load on first use, so this import stays cheap. The check
    runs in a fresh interpreter that loads ``src/`` by file location.
    """
    src = FOLDER / "src"
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location({PACKAGE!r}, "
        f"{str(src / '__init__.py')!r}, "
        f"submodule_search_locations=[{str(src)!r}])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        f"sys.modules[{PACKAGE!r}] = module\n"
        "spec.loader.exec_module(module)\n"
        f"import {PACKAGE}.plugin\n"
        "loaded = [m for m in sys.modules if m.startswith('vllm')"
        f" or m in ('{PACKAGE}.factory', '{PACKAGE}.model')]\n"
        "print(sorted(loaded))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]", out.stdout


def test_factory_is_text_generation_model(restore_registry):
    """vLLM sees a text generation model that takes no multimodal input."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
    )

    factory = _local_src.load().MolmoForCausalLM
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)
    assert not supports_multimodal(factory)

    # vLLM's own class for the architecture is multimodal.
    arch = restore_registry
    assert ModelRegistry.models[arch].inspect_model_cls().supports_multimodal

    # The registry resolves the architecture to the factory class.
    ModelRegistry.register_model(arch, factory)
    assert ModelRegistry.models[arch].load_model_cls() is factory
    info = ModelRegistry.models[arch].inspect_model_cls()
    assert info.is_text_generation_model
    assert not info.supports_multimodal


def test_vllm_parses_the_pinned_config_with_remote_code():
    """vLLM's config loader gives the remote config class, which the factory maps.

    The checkpoint's ``config.json`` names its config class through
    ``auto_map``. ``transformers`` has no ``molmo`` model type, so the config
    needs ``trust_remote_code``.
    """
    from vllm.transformers_utils.config import get_config

    config = get_config(
        _reference.local_checkpoint_dir() or _reference.MODEL_ID,
        trust_remote_code=True,
        revision=_reference.REVISION,
    )
    assert type(config).__name__ == "MolmoConfig"
    assert config.architectures == [_reference.ARCHITECTURE]

    text = _local_src.load("config").MolmoTextConfig.from_configs(config)
    raw = _reference.read_config_json()
    assert text.hidden_size == raw["hidden_size"] == 3584
    assert text.num_attention_heads == 28
    assert text.num_key_value_heads == 4
    assert text.head_dim == 128
    assert text.rope_theta == raw["rope_theta"] == 1e6
    assert text.vocab_size == text.embedding_size == 152064


def test_checkpoint_is_pinned_revision():
    """The tests and the README pin one 40-character revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    test_model = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_model
    for readme in (FOLDER / "README.md", FOLDER / "src" / "README.md"):
        found = set(re.findall(r"\b[0-9a-f]{40}\b", readme.read_text()))
        assert found <= {revision}, f"{readme.name} revisions: {sorted(found)}"
    assert revision in (FOLDER / "README.md").read_text()
