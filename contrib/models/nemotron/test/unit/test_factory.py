# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests for the Nemotron registration, factory and config.

1. ``test_registration_contract``: the checkpoint names the architecture,
   ``src/`` exports the factory under that name, the factory satisfies vLLM's
   text-generation model protocol, and ``src/plugin.py`` registers the
   installed package's factory under the same name. vLLM ships its own
   ``NemotronForCausalLM``, so the test also checks that a registration of the
   factory replaces vLLM's class for a Minitron-8B-Base ``config.json``.
2. The factory routes to the BF16 implementation and rejects the
   configurations that the implementation does not support, and the engine
   settings that it does not support: a TP size that does not split the
   heads, an FP8 KV cache, and a prompt that can prefill in more than one
   step without segmented prefill.
3. ``NemotronConfig.from_configs`` reads each Minitron-8B-Base field from a
   dict, a ``config.json`` file, the transformers >= 5 layout and a
   ``PretrainedConfig``.
4. The pinned revision: ``PINNED_CONFIG`` is the ``config.json`` of the
   pinned revision, the READMEs name that revision, and the integration
   prompts have the token counts that the READMEs state.

The tests need no weights and no Neuron hardware. Section 4 reads the config
and tokenizer files of the pinned revision from ``MINITRON_CHECKPOINT_PATH``,
or downloads only those files. Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/nemotron/test/unit/test_factory.py -v
"""

import json
import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from _local_src import SRC_PACKAGE_NAME, src_module, src_package
from nemotron_test_utils import (
    ARCHITECTURE,
    HF_REVISION,
    PINNED_CONFIG,
    pinned_metadata_dir,
)

_FOLDER = pathlib.Path(__file__).resolve().parents[2]


def _config(**overrides) -> dict:
    config = dict(PINNED_CONFIG)
    config.update(overrides)
    return config


# =============================================================================
# 1. Registration contract
# =============================================================================


def test_registration_contract(tmp_path, monkeypatch):
    import vllm
    from vllm import ModelRegistry
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import utils as loader_utils
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
        is_vllm_model,
    )

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    factory = getattr(src_package(), ARCHITECTURE)
    assert factory is src_module("factory").NemotronForCausalLM
    assert factory.__module__ == f"{SRC_PACKAGE_NAME}.factory"

    assert is_vllm_model(factory)
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)

    calls = []
    monkeypatch.setattr(
        vllm.ModelRegistry,
        "register_model",
        lambda arch, model_cls: calls.append((arch, model_cls)),
    )
    src_module("plugin").register()
    assert calls == [(ARCHITECTURE, "nemotron_neuron.factory:NemotronForCausalLM")]
    monkeypatch.undo()

    # Register on a copy of the registry, then resolve the architecture of a
    # Minitron-8B-Base config.json as the model loader does.
    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    monkeypatch.setattr(loader_utils, "_MODEL_ARCH_BY_HASH", {})
    ModelRegistry.register_model(ARCHITECTURE, factory)
    assert ModelRegistry._try_load_model_cls(ARCHITECTURE) is factory

    (tmp_path / "config.json").write_text(json.dumps(PINNED_CONFIG))
    model_config = (
        EngineArgs(model=str(tmp_path), skip_tokenizer_init=True)
        .create_engine_config()
        .model_config
    )
    model_cls, arch = loader_utils.get_model_architecture(model_config)
    assert arch == ARCHITECTURE
    assert model_cls is factory


# =============================================================================
# 2. Factory routing and config checks
# =============================================================================


def test_routes_to_bf16_implementation():
    factory_module = src_module("factory")
    model_module = src_module("model")
    neuron_config = MagicMock()
    hf_config = MagicMock()

    with patch.object(factory_module.NemotronForCausalLM, "_validate_config"):
        with patch.object(
            model_module.NemotronForCausalLM, "from_configs"
        ) as mock_from_configs:
            mock_from_configs.return_value = MagicMock()
            factory_module.NemotronForCausalLM.from_configs(hf_config, neuron_config)
            mock_from_configs.assert_called_once_with(hf_config, neuron_config)


def test_accepts_minitron_8b_config():
    factory = src_module("factory").NemotronForCausalLM
    factory._validate_config(_config(), None)


@pytest.mark.parametrize(
    "override,match",
    [
        ({"torch_dtype": "float16"}, "bfloat16"),
        ({"hidden_act": "gelu"}, "relu2"),
        ({"attention_bias": True}, "attention_bias"),
        ({"mlp_bias": True}, "mlp_bias"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 2.0}}, "rope_type"),
        ({"partial_rotary_factor": 0.3}, "even"),
    ],
)
def test_rejects_unsupported_config(override, match):
    factory = src_module("factory").NemotronForCausalLM
    with pytest.raises(ValueError, match=match):
        factory._validate_config(_config(**override), None)


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_accepts_tensor_parallel_sizes(tp_size):
    check = src_module("factory").check_tensor_parallel_size
    check(tp_size, 48, 8, 16384, 256000)


@pytest.mark.parametrize("tp_size", [3, 6, 12, 24, 32])
def test_rejects_tensor_parallel_sizes(tp_size):
    check = src_module("factory").check_tensor_parallel_size
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        check(tp_size, 48, 8, 16384, 256000)


def test_prefill_must_fit_one_step_without_segmented_prefill():
    check = src_module("factory").check_prefill_fits_one_step
    check(2048, 2048, segmented_prefill=False)
    check(1024, 2048, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(1000, 2048, segmented_prefill=False)


def _engine_config(
    cache_dtype="auto", tp=8, max_num_batched_tokens=2048, max_model_len=2048
):
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        additional_config={},
    )


@pytest.mark.parametrize(
    "engine,match",
    [
        ({"cache_dtype": "fp8_e4m3"}, "kv_cache_dtype"),
        ({"tp": 6}, "tensor_parallel_size"),
        # 1000 is not a segment size, so segmented prefill stays off.
        ({"max_num_batched_tokens": 1000}, "segmented prefill"),
    ],
)
def test_factory_rejects_unsupported_engine_settings(engine, match):
    """The factory reads the engine settings from vLLM's config context."""
    factory = src_module("factory")
    with patch(
        "vllm.config.get_current_vllm_config_or_none",
        return_value=_engine_config(**engine),
    ):
        with pytest.raises(ValueError, match=match):
            factory.NemotronForCausalLM.from_configs(_config(), None)


def test_factory_accepts_the_tested_engine_settings():
    factory = src_module("factory")
    with patch(
        "vllm.config.get_current_vllm_config_or_none",
        return_value=_engine_config(),
    ):
        factory._check_engine_config(_config())


# =============================================================================
# 3. NemotronConfig parse
# =============================================================================


def _check(config) -> None:
    assert config.vocab_size == 256000
    assert config.hidden_size == 4096
    assert config.intermediate_size == 16384
    assert config.num_hidden_layers == 32
    assert config.num_attention_heads == 48
    assert config.num_key_value_heads == 8
    assert config.head_dim == 128
    assert config.norm_eps == 1e-5
    assert config.rope_theta == 10000
    assert config.partial_rotary_factor == 0.5
    assert config.rotary_dim == 64
    assert config.hidden_act == "relu2"
    assert config.tie_word_embeddings is False
    assert config.torch_dtype == torch.bfloat16


def test_config_from_dict():
    NemotronConfig = src_module("config").NemotronConfig
    _check(NemotronConfig.from_configs(_config()))


def test_config_from_json_file(tmp_path):
    NemotronConfig = src_module("config").NemotronConfig
    path = tmp_path / "config.json"
    path.write_text(json.dumps(PINNED_CONFIG))
    _check(NemotronConfig.from_configs(str(path)))


def test_config_from_rope_parameters_and_dtype_key():
    """transformers >= 5 keeps the factor in rope_parameters and writes dtype."""
    NemotronConfig = src_module("config").NemotronConfig
    config = _config()
    config.pop("partial_rotary_factor")
    config.pop("rope_theta")
    config.pop("torch_dtype")
    config["dtype"] = "bfloat16"
    config["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 10000,
        "partial_rotary_factor": 0.5,
    }
    _check(NemotronConfig.from_configs(config))


def test_config_from_hf_pretrained_config():
    from transformers import AutoConfig

    NemotronConfig = src_module("config").NemotronConfig
    config = _config()
    model_type = config.pop("model_type")
    hf_config = AutoConfig.for_model(model_type, **config)
    _check(NemotronConfig.from_configs(hf_config))


# =============================================================================
# 4. Pinned revision
# =============================================================================


def test_checkpoint_is_pinned_revision():
    """PINNED_CONFIG is the config.json of the pinned revision."""
    assert len(HF_REVISION) == 40
    int(HF_REVISION, 16)
    config_path = pathlib.Path(pinned_metadata_dir()) / "config.json"
    config = json.loads(config_path.read_text())
    config.pop("_name_or_path", None)
    assert config == PINNED_CONFIG
    for readme in ("README.md", "src/README.md"):
        assert HF_REVISION in (_FOLDER / readme).read_text(), readme


def test_integration_prompts_token_counts():
    """The integration prompts are 6 and 11 tokens, as the READMEs state."""
    import importlib.util

    from transformers import AutoTokenizer

    spec = importlib.util.spec_from_file_location(
        "nemotron_integration_test_model",
        _FOLDER / "test" / "integration" / "test_model.py",
    )
    integration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(integration)

    tokenizer = AutoTokenizer.from_pretrained(pinned_metadata_dir())
    assert tokenizer.vocab_size == PINNED_CONFIG["vocab_size"]
    counts = [len(tokenizer(p).input_ids) for p in integration.PROMPTS]
    assert counts == [6, 11]
    assert integration.OUTPUT_LENGTH == 16
    assert max(counts) + integration.OUTPUT_LENGTH <= integration.MAX_MODEL_LEN
