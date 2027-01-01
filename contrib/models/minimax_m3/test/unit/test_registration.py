# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the MiniMax-M3 contrib model. CPU only.

1. ``pyproject.toml`` declares the ``vllm.general_plugins`` entry point and
   maps ``src/`` to the ``minimax_m3_neuron`` package.
2. ``register()`` registers the architecture of the checkpoint's
   ``config.json`` with vLLM's ``ModelRegistry`` in the lazy
   ``"<module>:<class>"`` form, and a second call is safe.
3. The registration replaces vLLM's own multimodal class for the architecture,
   and vLLM then sees a text generation model: the factory does not implement
   the multimodal interface, so vLLM accepts text prompts only.
4. The checkpoint revision is pinned to one 40-character SHA in the tests and
   the README.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/minimax_m3/test/unit/test_registration.py -v
"""

import pathlib
import re
import tomllib

import pytest
from minimax_m3_test_utils import ARCHITECTURE, REVISION, read_config_json

from _local_src import src_module, src_package

FOLDER = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entry of the architecture after a test."""
    from vllm import ModelRegistry

    saved = ModelRegistry.models.get(ARCHITECTURE)
    yield ARCHITECTURE
    if saved is None:
        ModelRegistry.models.pop(ARCHITECTURE, None)
    else:
        ModelRegistry.models[ARCHITECTURE] = saved


def test_pyproject_entry_point():
    with open(FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"minimax_m3_neuron": "minimax_m3_neuron.plugin:register"}
    assert project["project"]["name"] == "vllm-neuron-contrib-minimax-m3"
    assert project["project"]["dependencies"] == []
    setuptools = project["tool"]["setuptools"]
    assert setuptools["package-dir"] == {"minimax_m3_neuron": "src"}
    assert setuptools["packages"] == ["minimax_m3_neuron", "minimax_m3_neuron.kernels"]


def test_architecture_is_the_checkpoint_architecture():
    assert read_config_json()["architectures"] == [ARCHITECTURE]


def test_register_is_lazy_and_repeatable(restore_registry):
    from vllm import ModelRegistry

    plugin = src_module("plugin")
    assert plugin.ARCHITECTURE == restore_registry
    assert plugin.IMPLEMENTATION == "minimax_m3_neuron.factory:MiniMaxM3ForCausalLM"
    # vLLM ships its own class for the architecture string.
    assert restore_registry in ModelRegistry.get_supported_archs()
    plugin.register()
    plugin.register()
    entry = ModelRegistry.models[restore_registry]
    assert getattr(entry, "module_name", None) == "minimax_m3_neuron.factory"
    assert getattr(entry, "class_name", None) == "MiniMaxM3ForCausalLM"


def test_vllm_sees_a_text_model():
    """vLLM's multimodal class is replaced by a text generation model."""
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import is_text_generation_model

    factory = src_package().MiniMaxM3ForCausalLM
    assert not supports_multimodal(factory)
    assert is_text_generation_model(factory)


def test_revision_is_pinned_in_the_tests_and_readmes():
    assert re.fullmatch(r"[0-9a-f]{40}", REVISION)
    integration = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{REVISION}"' in integration
    for readme in (FOLDER / "README.md", FOLDER / "src" / "README.md"):
        text = readme.read_text()
        assert REVISION in text, readme
        for sha in re.findall(r"\b[0-9a-f]{40}\b", text):
            assert sha == REVISION, (readme, sha)
