# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration, config and factory tests for Step1 in CPU mode.

The tests check:
  1. The registration contract: the architecture of the pinned checkpoint, the
     factory that ``src/`` exports, vLLM's model protocol, the
     ``vllm.general_plugins`` entry point of ``pyproject.toml`` and
     ``src/plugin.py``, and that the registration replaces vLLM's own
     ``Step1ForCausalLM``.
  2. The config parse of the pinned ``config.json``.
  3. The configurations that the factory rejects, the engine configurations
     that it rejects, and the tensor-parallel degrees that the model accepts.

``config.json`` comes from ``STEP1_CHECKPOINT_PATH`` when it is set, and
otherwise from the Hugging Face Hub at the pinned revision (one small file).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/step1/test/unit/ -v
"""

import pathlib
import tomllib
from types import SimpleNamespace

import pytest
import torch

import step1_test_utils as U
from _local_src import SRC_PACKAGE_NAME, src_module, src_package

_FOLDER = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def hf_config_dict():
    return U.get_config_dict()


def test_registration_contract(hf_config_dict, monkeypatch):
    """The architecture string, the exported factory and the plugin entry point.

    A contrib model is not in ``vllm_neuron.model.registry.get_models()``, so
    this checks what registers it instead: the checkpoint names the
    architecture, ``src/`` exports the factory under that name, the factory
    satisfies vLLM's text-generation model protocol, and the entry point
    registers the installed package's factory under the same name, with the
    lazy string form. vLLM ships its own ``Step1ForCausalLM``, so the test also
    checks that a registration of the factory replaces vLLM's class.
    """
    import vllm
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
        is_vllm_model,
    )

    assert hf_config_dict["architectures"] == [U.ARCHITECTURE]
    factory = getattr(src_package(), U.ARCHITECTURE)
    assert factory is src_module("factory").Step1ForCausalLM
    assert factory.__module__ == f"{SRC_PACKAGE_NAME}.factory"

    assert is_vllm_model(factory)
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)

    pyproject = tomllib.loads((_FOLDER / "pyproject.toml").read_text())
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"step1_neuron": "step1_neuron.plugin:register"}
    assert pyproject["tool"]["setuptools"]["package-dir"] == {"step1_neuron": "src"}

    calls = []
    monkeypatch.setattr(
        vllm.ModelRegistry,
        "register_model",
        lambda arch, model_cls: calls.append((arch, model_cls)),
    )
    src_module("plugin").register()
    src_module("plugin").register()
    expected = (U.ARCHITECTURE, "step1_neuron.factory:Step1ForCausalLM")
    assert calls == [expected, expected]
    monkeypatch.undo()

    # vLLM's own class for the architecture, which the registration replaces.
    vllm_cls = ModelRegistry._try_load_model_cls(U.ARCHITECTURE)
    assert vllm_cls is not None and vllm_cls is not factory
    assert vllm_cls.__module__ == "vllm.model_executor.models.step1"
    ModelRegistry.register_model(U.ARCHITECTURE, factory)
    assert ModelRegistry._try_load_model_cls(U.ARCHITECTURE) is factory


def test_config_from_pinned_checkpoint(hf_config_dict):
    """The pinned config.json gives the Step-Audio-EditX geometry."""
    Step1Config = src_module("config").Step1Config

    assert hf_config_dict["model_type"] == "step1"
    for source in (hf_config_dict, U.hf_config_object(hf_config_dict)):
        config = Step1Config.from_configs(source)
        assert config.hidden_size == 3072
        assert config.intermediate_size == 8192
        assert config.num_hidden_layers == 32
        assert config.num_attention_heads == 48
        # HF Step1 calls the KV head count num_attention_groups.
        assert config.num_key_value_heads == 4
        assert config.head_dim == 64
        assert config.vocab_size == 74752
        # HF Step1 calls the context length max_seq_len.
        assert config.max_position_embeddings == 32768
        assert config.rms_norm_eps == pytest.approx(1e-5)
        assert config.tie_word_embeddings is False
        assert config.torch_dtype == torch.bfloat16

    # The pinned config passes the factory validation.
    src_module("factory").Step1ForCausalLM._validate_config(
        U.hf_config_object(hf_config_dict), None
    )


@pytest.mark.parametrize(
    "override, match",
    [
        ({"torch_dtype": "float16"}, "bfloat16"),
        ({"quantization_config": {"quant_method": "fp8"}}, "unquantized"),
        ({"attention_bias": True}, "without bias"),
        ({"mlp_bias": True}, "without bias"),
        ({"tie_word_embeddings": True}, "untied lm_head"),
        ({"hidden_size": 3000}, "does not divide"),
        ({"num_attention_groups": 5}, "does not divide"),
    ],
)
def test_factory_rejects_unsupported_config(hf_config_dict, override, match):
    """The factory stops at construction for a config it does not handle."""
    validate = src_module("factory").Step1ForCausalLM._validate_config
    config = U.hf_config_object({**hf_config_dict, **override})
    with pytest.raises(ValueError, match=match):
        validate(config, None)


def test_factory_rejects_segmented_prefill(hf_config_dict):
    """The segmented attention kernel has no bias input, so Step1 rejects it."""
    validate = src_module("factory").Step1ForCausalLM._validate_config
    config = U.hf_config_object(hf_config_dict)
    validate(config, SimpleNamespace(kv_segment_size_buckets=None))
    with pytest.raises(ValueError, match="segmented prefill"):
        validate(config, SimpleNamespace(kv_segment_size_buckets=[512]))


def test_factory_rejects_split_prefill(monkeypatch):
    """A prompt that can prefill in more than one step is rejected.

    The factory reads the engine config that the Neuron worker sets with
    ``set_current_vllm_config``. Without segmented prefill a later prefill
    step would attend only to its own tokens, so ``max_num_batched_tokens``
    must be at least ``max_model_len``. A smaller budget is rejected whether
    or not it is a supported segment size, because Step1 runs no segmented
    prefill.
    """
    import vllm.config

    factory_mod = src_module("factory")
    check = factory_mod.check_prefill_fits_one_step
    check(2048, 2048)
    check(2048, 4096)
    for budget in (1024, 1000, 2047):
        with pytest.raises(ValueError, match="max_num_batched_tokens"):
            check(2048, budget)

    # No engine config (a model built outside the model runner): no check.
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    factory_mod._validate_engine_config()

    def engine(max_model_len, budget):
        return SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=max_model_len),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=budget),
        )

    for max_model_len, budget, rejected in [
        (2048, 2048, False),
        (2048, 8192, False),
        (2048, 1024, True),
        (8192, 2048, True),
    ]:
        config = engine(max_model_len, budget)
        monkeypatch.setattr(
            vllm.config, "get_current_vllm_config_or_none", lambda c=config: c
        )
        if rejected:
            with pytest.raises(ValueError, match="max_num_batched_tokens"):
                factory_mod._validate_engine_config()
        else:
            factory_mod._validate_engine_config()


def test_tensor_parallel_sizes(hf_config_dict):
    """The model accepts the TP sizes that shard 48 heads, 4 KV heads and the MLP."""
    model_mod = src_module("model")
    config = src_module("config").Step1Config.from_configs(hf_config_dict)
    for tp_size in (1, 2, 4, 8, 16):
        model_mod._validate_tp_size(config, tp_size)
    # 3 and 6 do not divide or multiply the 4 KV heads; 12 does not divide the
    # 8192 MLP columns; 32 does not divide the 48 heads.
    for tp_size in (3, 6, 12, 32, 64):
        with pytest.raises(ValueError, match="not valid for Step1"):
            model_mod._validate_tp_size(config, tp_size)
