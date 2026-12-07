# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the Step-3.5-Flash contrib folder (CPU only).

* ``pyproject.toml`` declares a ``vllm.general_plugins`` entry point with a
  unique name that resolves to ``plugin.register``.
* ``register()`` registers the architecture string of the checkpoint with the
  lazy ``"module:Class"`` form, so the registration imports no model code.
* The factory refuses the configurations that have no implementation and
  accepts the published config.
* ``src/`` imports no other model package of the plugin.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/step_3_5_flash/test/unit/test_registration.py -v
"""

import ast
import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest

from vllm_neuron.model.neuron_config import NeuronConfig

_LOADER = importlib.util.spec_from_file_location(
    "contrib_step_3_5_flash_local_src",
    Path(__file__).resolve().parents[1] / "_local_src.py",
)
_local_src = importlib.util.module_from_spec(_LOADER)
_LOADER.loader.exec_module(_local_src)

tiny = _local_src.load_helper("tiny")

PYPROJECT = _local_src.MODEL_DIR / "pyproject.toml"
PACKAGE = "step_3_5_flash_neuron"

# The shared plugin modules that a contrib model may import.
ALLOWED_PLUGIN_MODULES = (
    "vllm_neuron.functional",
    "vllm_neuron.nn",
    "vllm_neuron.model.neuron_config",
    "vllm_neuron.model.kv_cache",
    "vllm_neuron.parallel.neuron_parallel_state",
    "vllm_neuron.utils.checkpoints",
    "vllm_neuron.utils.weight_loader",
    "vllm_neuron.utils.neuron_utils",
)


def test_pyproject_entry_point():
    """The entry point names the plugin module of the package built from src/."""
    project = tomllib.loads(PYPROJECT.read_text())
    plugins = project["project"]["entry-points"]["vllm.general_plugins"]
    assert plugins == {PACKAGE: f"{PACKAGE}.plugin:register"}
    setuptools = project["tool"]["setuptools"]
    assert setuptools["package-dir"] == {PACKAGE: "src"}
    assert setuptools["packages"] == [PACKAGE]
    assert project["project"]["dependencies"] == []


def test_register_is_lazy(monkeypatch):
    """register() passes the lazy string form and imports no model code."""
    from vllm import ModelRegistry

    calls = []
    monkeypatch.setattr(
        ModelRegistry,
        "register_model",
        lambda arch, target: calls.append((arch, target)),
    )
    plugin = _local_src.load("plugin")
    before = {name for name in sys.modules if name.startswith(PACKAGE)}
    plugin.register()
    plugin.register()
    assert calls == [(tiny.ARCHITECTURE, f"{PACKAGE}.factory:{tiny.ARCHITECTURE}")] * 2
    after = {name for name in sys.modules if name.startswith(PACKAGE)}
    assert after == before


def test_factory_accepts_published_config_and_refuses_others():
    """The factory guards refuse each configuration that has no implementation."""
    factory = _local_src.load("factory").Step3p5ForCausalLM
    published = tiny.published_config()
    factory._validate_config(published, NeuronConfig())
    factory._validate_config(published, None)
    for override in (
        {"quantization_config": {"quant_method": "fp8"}},
        {"torch_dtype": "float16"},
        {"sink": True},
        {"use_head_wise_attn_gate": False},
        {"moe_router_activation": "softmax"},
        {"tie_word_embeddings": True},
    ):
        with pytest.raises(ValueError):
            factory._validate_config({**published, **override}, NeuronConfig())
    with pytest.raises(ValueError):
        factory._validate_config(published, NeuronConfig(quantization="fp8"))


def _plugin_imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    return {n for n in names if n.split(".")[0] == "vllm_neuron"}


def test_src_imports_only_shared_plugin_modules():
    """src/ imports no other model package and no other contrib folder."""
    for path in sorted(_local_src.SRC_DIR.glob("*.py")):
        for name in _plugin_imports(path):
            assert name.startswith(ALLOWED_PLUGIN_MODULES), (
                f"{path.name} imports {name}, which is not a shared plugin module."
            )
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("contrib"), (
                    f"{path.name} imports {node.module} from another contrib folder."
                )
