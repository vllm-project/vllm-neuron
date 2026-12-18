# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the Kanana-1.5-V contrib model. CPU only.

These tests check:

1. ``pyproject.toml`` declares one ``vllm.general_plugins`` entry point with a
   unique name, and maps the ``kanana_v_neuron`` package to ``src/``.
2. ``plugin.register()`` registers the factory of this folder for
   ``KananaVForConditionalGeneration`` through the lazy ``"module:Class"``
   string, in place of vLLM's own class, and the config class of
   ``hf_config.py`` for the ``kanana-1.5-v`` model type. A second call changes
   nothing. Importing the package does not import the factory or vLLM.
3. With the config class registered, ``transformers`` and vLLM parse the
   checkpoint config without the checkpoint's remote code, with or without
   ``trust_remote_code``. Without it, ``transformers`` refuses the config.
4. The factory passes vLLM's text generation checks and is not a multimodal
   model, so vLLM serves the checkpoint as a text model.
5. The tests and the README pin the same checkpoint revision.

A contrib model is not in ``vllm_neuron.model.registry.get_models()`` by
design, so the tests check vLLM's ``ModelRegistry`` and the entry point.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/kanana_v/test/unit -v
"""

import importlib.util
import json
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
    name = "contrib_kanana_v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("kanana_v_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = "kanana_v_neuron"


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


@pytest.fixture
def unregistered_config_class():
    """Remove a registered ``kanana-1.5-v`` config class during a test."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    extra = CONFIG_MAPPING._extra_content
    saved = extra.pop(_reference.MODEL_TYPE, None)
    yield
    extra.pop(_reference.MODEL_TYPE, None)
    if saved is not None:
        extra[_reference.MODEL_TYPE] = saved


@pytest.fixture
def config_dir(tmp_path):
    """A directory with a tiny kanana-1.5-v ``config.json`` and no Python files.

    The ``auto_map`` entry names the remote config class, whose file is not in
    the directory. A load that takes the remote-code path fails.
    """
    with open(tmp_path / "config.json", "w") as f:
        json.dump(_reference.tiny_kanana_v_config(), f)
    return str(tmp_path)


def test_entry_point_in_pyproject():
    """The folder installs one uniquely named general-plugin entry point."""
    with open(FOLDER / "pyproject.toml", "rb") as f:
        pyproject = tomllib.load(f)

    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {PACKAGE: f"{PACKAGE}.plugin:register"}
    # vLLM keys plugins by name. vllm-neuron's own entry point is "neuron".
    assert PACKAGE != "neuron"
    assert pyproject["project"]["name"] == "vllm-neuron-contrib-kanana-v"
    assert pyproject["tool"]["setuptools"]["package-dir"] == {PACKAGE: "src"}
    assert pyproject["tool"]["setuptools"]["packages"] == [PACKAGE]
    assert pyproject["project"]["dependencies"] == []


def test_src_is_one_flat_package():
    """``packages`` installs src/ only, so src/ must have no subpackage."""
    subdirs = [
        p.name
        for p in (FOLDER / "src").iterdir()
        if p.is_dir() and p.name != "__pycache__"
    ]
    assert subdirs == []


def test_register_is_lazy_and_idempotent(restore_registry, unregistered_config_class):
    """register() replaces vLLM's class by string and registers the config class."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm import ModelRegistry

    plugin = _local_src.load("plugin")
    hf_config = _local_src.load("hf_config")
    arch = restore_registry

    # The architecture and the model type are those of the checkpoint's
    # config.json.
    raw = _reference.read_config_json()
    assert raw["architectures"] == [plugin.ARCHITECTURE]
    assert plugin.ARCHITECTURE == arch
    assert raw["model_type"] == hf_config.KananaVHFConfig.model_type
    assert "AutoConfig" in raw["auto_map"]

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
    assert CONFIG_MAPPING[raw["model_type"]] is hf_config.KananaVHFConfig

    # The string names the factory class of src/factory.py.
    factory_module = _local_src.load("factory")
    assert hasattr(factory_module, entry.class_name)
    assert getattr(_local_src.load(), entry.class_name) is getattr(
        factory_module, entry.class_name
    )


def test_package_import_does_not_import_the_factory():
    """Importing the package and its plugin module leaves vLLM's model code alone.

    The entry point imports ``kanana_v_neuron.plugin`` in every vLLM process.
    The package names load on first use, so this import stays cheap. The check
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


def test_config_needs_the_registered_class(config_dir, unregistered_config_class):
    """Without the registered class, transformers refuses the config."""
    from transformers import AutoConfig

    with pytest.raises(ValueError, match="trust_remote_code"):
        AutoConfig.from_pretrained(config_dir, trust_remote_code=False)


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_registered_class_parses_the_config(
    config_dir, unregistered_config_class, trust_remote_code
):
    """The registered class wins over ``auto_map``, so no remote code runs.

    The directory has no remote code file, so the remote-code path would fail.
    """
    from transformers import AutoConfig, LlamaConfig

    plugin = _local_src.load("plugin")
    hf_config = _local_src.load("hf_config")
    plugin.register()

    config = AutoConfig.from_pretrained(config_dir, trust_remote_code=trust_remote_code)
    assert type(config) is hf_config.KananaVHFConfig
    assert isinstance(config.text_config, LlamaConfig)
    assert isinstance(config.vision_config, hf_config.KananaVVisionHFConfig)
    assert isinstance(config.projector_config, hf_config.KananaVProjectorHFConfig)
    assert config.get_text_config() is config.text_config
    text = _reference.TINY_TEXT_CONFIG
    assert config.text_config.hidden_size == text["hidden_size"]
    assert config.text_config.num_key_value_heads == text["num_key_value_heads"]
    assert config.text_config.vocab_size == text["vocab_size"]
    assert config.text_config.tie_word_embeddings is False
    assert config.hidden_size == text["hidden_size"]
    assert config.vision_config.embed_dim == _reference.TINY_VISION_CONFIG["embed_dim"]
    assert (
        config.projector_config.projector_type
        == _reference.TINY_PROJECTOR_CONFIG["projector_type"]
    )


def test_vllm_parses_the_config_without_remote_code(
    config_dir, unregistered_config_class
):
    """vLLM's config loader gives the registered class and its Llama text config."""
    from transformers import LlamaConfig
    from vllm.transformers_utils.config import get_config

    plugin = _local_src.load("plugin")
    hf_config = _local_src.load("hf_config")
    plugin.register()

    config = get_config(config_dir, trust_remote_code=False)
    assert type(config) is hf_config.KananaVHFConfig
    assert config.architectures == [_reference.ARCHITECTURE]
    text = config.get_text_config()
    assert isinstance(text, LlamaConfig)
    assert text.vocab_size == _reference.TINY_TEXT_CONFIG["vocab_size"]


def test_config_class_builds_with_no_arguments():
    """The class sets the three sub-configs also with no arguments."""
    hf_config = _local_src.load("hf_config")

    config = hf_config.KananaVHFConfig()
    assert config.text_config.model_type == "llama"
    assert config.vision_config.model_type == "kanana-1.5-v-visual-encoder"
    assert config.projector_config.model_type == "kanana-1.5-v-visual_projector"
    assert config.hidden_size == config.text_config.hidden_size
    # A round trip through the dict keeps the sub-configs.
    again = hf_config.KananaVHFConfig.from_dict(config.to_dict())
    assert again.text_config.hidden_size == config.text_config.hidden_size


def test_factory_is_text_generation_model(restore_registry):
    """vLLM sees a text generation model that takes no multimodal input."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
    )

    factory = _local_src.load().KananaVForConditionalGeneration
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
