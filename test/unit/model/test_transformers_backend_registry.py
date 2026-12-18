"""CPU checks of how the Transformers backend is registered and resolved.

Run:  VLLM_NEURON_CPU_MODE=1 pytest -q test/unit/model/test_transformers_backend_registry.py
"""

import subprocess
import sys
from types import SimpleNamespace

import pytest

# In a process of its own: the registrations are global, and the point is what
# an import does to them.
_LAZY_IMPORT_CHECK = """
import sys
from transformers import AttentionInterface
from vllm.model_executor.models.registry import ModelRegistry
import vllm_neuron.model.registry as registry

assert "vllm_neuron.model.transformers.model" not in sys.modules
assert "neuron_paged" not in AttentionInterface._global_mapping
for arch, model_cls in registry.get_models():
    ModelRegistry.register_model(arch, model_cls)  # as the worker does
# vLLM picks the MoE class for --model-impl transformers on a MoE model.
for arch in ("TransformersForCausalLM", "TransformersMoEForCausalLM"):
    model_cls = ModelRegistry._try_load_model_cls(arch)
    assert model_cls.__module__ == "vllm_neuron.model.transformers.model", model_cls
assert "neuron_paged" in AttentionInterface._global_mapping
"""


def test_the_backend_is_imported_only_when_used():
    result = subprocess.run(
        [sys.executable, "-c", _LAZY_IMPORT_CHECK],
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]


class _NativeModel:
    @classmethod
    def from_configs(cls, hf_config, neuron_config):
        raise AssertionError("not built here")


class _GpuModel:
    pass


def _resolve(monkeypatch, model_cls, arch, model_impl="auto", runner_type="generate"):
    import vllm

    from vllm_neuron.model.registry import resolve_model_cls

    monkeypatch.setattr(
        vllm.ModelRegistry,
        "resolve_model_cls",
        lambda architecture, model_config: (model_cls, arch),
    )
    model_config = SimpleNamespace(
        architecture="SomeForCausalLM", model_impl=model_impl, runner_type=runner_type
    )
    return resolve_model_cls(model_config)


def test_resolves_a_native_model(monkeypatch):
    assert _resolve(monkeypatch, _NativeModel, "LlamaForCausalLM") is _NativeModel


@pytest.mark.parametrize(
    "model_cls, arch",
    [
        (_GpuModel, "SomeForCausalLM"),  # vLLM's GPU class
        (_NativeModel, "TransformersForCausalLM"),  # vLLM's own fallback
        (_NativeModel, "TransformersMoEForCausalLM"),
    ],
)
def test_the_backend_is_opt_in(monkeypatch, model_cls, arch):
    with pytest.raises(ValueError, match="pass --model-impl transformers"):
        _resolve(monkeypatch, model_cls, arch)


@pytest.mark.parametrize(
    "model_cls, arch",
    [
        (_NativeModel, "TransformersForCausalLM"),
        (_GpuModel, "TransformersMultiModalForCausalLM"),
    ],
)
def test_model_impl_transformers_selects_the_backend(monkeypatch, model_cls, arch):
    from vllm_neuron.model.transformers import TransformersForCausalLM

    resolved = _resolve(monkeypatch, model_cls, arch, model_impl="transformers")
    assert resolved is TransformersForCausalLM


def test_leaves_pooling_models_alone(monkeypatch):
    resolved = _resolve(monkeypatch, _GpuModel, "SomeModel", runner_type="pooling")
    assert resolved is _GpuModel
