# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration contract of the Step-3.7-Flash contrib folder (CPU only).

* ``pyproject.toml`` declares a ``vllm.general_plugins`` entry point with a
  unique name that resolves to ``plugin.register``.
* ``register()`` registers the architecture string of the checkpoint with the
  lazy ``"module:Class"`` form, so the registration imports no model code.
* The factory refuses the configurations that have no implementation, and a
  chunked prefill without segmented prefill, and accepts the published config.
* The registered class does not declare vLLM's multimodal interface, so vLLM
  serves the checkpoint as a text model.
* ``src/`` imports no other model package of the plugin.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/step3p7/test/unit/test_registration.py -v
"""

import ast
import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest

from vllm_neuron.model.neuron_config import NeuronConfig

_LOADER = importlib.util.spec_from_file_location(
    "contrib_step3p7_local_src",
    Path(__file__).resolve().parents[1] / "_local_src.py",
)
_local_src = importlib.util.module_from_spec(_LOADER)
_LOADER.loader.exec_module(_local_src)

tiny = _local_src.load_helper("tiny")

PYPROJECT = _local_src.MODEL_DIR / "pyproject.toml"
PACKAGE = "step3p7_neuron"

# The shared plugin modules that a contrib model may import.
ALLOWED_PLUGIN_MODULES = (
    "vllm_neuron.envs",
    "vllm_neuron.functional",
    "vllm_neuron.nn",
    "vllm_neuron.model.neuron_config",
    "vllm_neuron.model.kv_cache",
    "vllm_neuron.utils.checkpoints",
    "vllm_neuron.utils.hardware_config",
    "vllm_neuron.utils.weight_loader",
    "vllm_neuron.utils.neuron_utils",
)


def _with_text(published: dict, **text_overrides) -> dict:
    cfg = dict(published)
    cfg["text_config"] = {**published["text_config"], **text_overrides}
    return cfg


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


def test_registered_class_is_a_text_model():
    """vLLM sees a text generation model, with no multimodal interface."""
    from vllm.model_executor.models.interfaces import supports_multimodal

    factory = getattr(_local_src.load(), tiny.ARCHITECTURE)
    assert not supports_multimodal(factory)
    for name in ("forward", "embed_input_ids", "compute_logits", "from_configs"):
        assert callable(getattr(factory, name))


def test_factory_accepts_published_config_and_refuses_others():
    """The factory guards refuse each configuration that has no implementation."""
    factory = getattr(_local_src.load("factory"), tiny.ARCHITECTURE)
    published = tiny.published_config()
    factory._validate_config(published, NeuronConfig())
    factory._validate_config(published, None)
    for override in (
        {"quantization_config": {"quant_method": "fp8"}},
        {"torch_dtype": "float16"},
        {"sink": True},
        {"use_head_wise_attn_gate": False},
        {"use_moe_router_bias": False},
        {"moe_router_activation": "softmax"},
        {"zero_centered": False},
        {"use_qk_norm": False},
        {"tie_word_embeddings": True},
    ):
        with pytest.raises(ValueError):
            factory._validate_config(_with_text(published, **override), NeuronConfig())
    with pytest.raises(ValueError):
        factory._validate_config(published, NeuronConfig(quantization="fp8"))
    with pytest.raises(ValueError):
        factory._validate_config(published, NeuronConfig(attention_dp_size=2))


def test_factory_rejects_chunked_prefill_without_segments():
    """A step budget below max_model_len needs segmented prefill."""
    check = _local_src.load("factory").check_prefill_chunking
    check(2048, 2048, None)
    check(4096, 2048, None)
    check(1024, 2048, [1024])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 2048, None)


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
            assert name == "vllm_neuron" or name.startswith(ALLOWED_PLUGIN_MODULES), (
                f"{path.name} imports {name}, which is not a shared plugin module."
            )
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("contrib"), (
                    f"{path.name} imports {node.module} from another contrib folder."
                )
