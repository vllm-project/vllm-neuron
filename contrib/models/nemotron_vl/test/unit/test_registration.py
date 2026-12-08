# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration tests for the Llama-3.1-Nemotron-Nano-VL contrib model (CPU).

1. ``test_plugin_registration_contract``: the entry point registers the config
   class for the model type and the factory for the architecture string of
   the checkpoint, with the lazy ``"module:Class"`` form, and vLLM sees the
   factory as a text generation model without multimodal input.
2. ``test_front_end_resolves_text_model``: vLLM's ``ModelConfig`` of a tiny
   checkpoint with the layout of the real one resolves the factory, serves it
   as a text generation model, reads the text config, and runs no remote code.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/nemotron_vl/test/unit/test_registration.py -v
"""

import os
import sys
import tomllib

import pytest

from _local_src import src_module, src_package
from nemotron_vl_test_utils import (
    ARCHITECTURE,
    MODEL_TYPE,
    PINNED_CONFIG,
    TINY_TEXT_CONFIG,
    make_tiny_checkpoint,
    register_in_process,
)

_PYPROJECT = os.path.join(os.path.dirname(__file__), "..", "..", "pyproject.toml")


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_nemotron_vl")))


def _remote_code_modules() -> list[str]:
    return [m for m in sys.modules if m.startswith("transformers_modules")]


def test_plugin_registration_contract(monkeypatch):
    """The entry point registers the config class and the lazy factory."""
    from transformers import AutoConfig
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    plugin = src_module("plugin")
    config_cls = src_module("hf_config").LlamaNemotronNanoVLConfig
    factory_cls = src_package().LlamaNemotronNanoVLForCausalLM

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert PINNED_CONFIG["model_type"] == MODEL_TYPE
    assert plugin.ARCHITECTURE == ARCHITECTURE

    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    plugin.register()  # Safe to call more than once.
    expected = (
        ARCHITECTURE,
        "nemotron_vl_neuron.factory:LlamaNemotronNanoVLForCausalLM",
    )
    assert calls == [expected, expected]
    assert type(AutoConfig.for_model(MODEL_TYPE)) is config_cls

    # The lazy string names the package that pyproject.toml installs.
    with open(_PYPROJECT, "rb") as f:
        pyproject = tomllib.load(f)
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"nemotron_vl_neuron": "nemotron_vl_neuron.plugin:register"}
    assert pyproject["tool"]["setuptools"]["package-dir"] == {
        "nemotron_vl_neuron": "src"
    }

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    assert not supports_multimodal(factory_cls)


def test_front_end_resolves_text_model(tiny_checkpoint):
    """vLLM's ModelConfig serves the checkpoint as a text model, without remote code."""
    from vllm import ModelRegistry
    from vllm.config import ModelConfig

    factory_cls = register_in_process()
    model_config = ModelConfig(
        model=tiny_checkpoint,
        dtype="bfloat16",
        max_model_len=256,
        skip_tokenizer_init=True,
    )

    assert model_config.architectures == [ARCHITECTURE]
    assert model_config.runner_type == "generate"
    assert not model_config.is_multimodal_model
    model_cls, arch = ModelRegistry.resolve_model_cls(
        model_config.architectures, model_config=model_config
    )
    assert model_cls is factory_cls and arch == ARCHITECTURE

    hf_config = model_config.hf_config
    assert type(hf_config) is src_module("hf_config").LlamaNemotronNanoVLConfig
    # No vision_config attribute: the Neuron platform sets up no vision encoder.
    assert not hasattr(hf_config, "vision_config")
    text = model_config.hf_text_config
    assert text is hf_config.text_config
    assert text.num_hidden_layers == TINY_TEXT_CONFIG["num_hidden_layers"]
    assert model_config.get_vocab_size() == TINY_TEXT_CONFIG["vocab_size"]
    assert model_config.get_head_size() == TINY_TEXT_CONFIG["head_dim"]
    assert _remote_code_modules() == []
