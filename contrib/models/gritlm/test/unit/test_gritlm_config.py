# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GritLM registration, config and factory tests (CPU only, no checkpoint).

The tests read the pinned ``config.json`` from ``test/gritlm_test_utils.py``,
so they need no download and no Neuron device.

1. Registration: vLLM 0.32.0 ships no ``GritLM`` class; the plugin entry
   point registers this folder's factory, which vLLM sees as a
   text-generation model, and vLLM resolves the pinned config to it.
2. Config: ``GritLMConfig`` parses the transformers ``MistralConfig``, a raw
   ``config.json`` dictionary and a path to the file to the same GritLM-7B
   values, and rejects each option that ``model.py`` does not implement.
3. Factory: the engine checks refuse a ``max_model_len`` above the sliding
   window, the pooling runner, a chunked prefill without segmented prefill
   and a TP size that does not split the heads.
4. Pinned revision: the tests and README.md use the same 40-character
   checkpoint revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/gritlm/test/unit/test_gritlm_config.py -v
"""

import re
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_module, src_package
from gritlm_test_utils import (
    ARCHITECTURE,
    CHECKPOINT_ENV,
    FACTORY_CLASS,
    HF_REVISION,
    MODEL_ID,
    PINNED_CONFIG,
    hf_config,
    write_pinned_config,
)

_FOLDER = Path(__file__).resolve().parents[2]


# =============================================================================
# Registration
# =============================================================================


def test_vllm_ships_no_gritlm_class():
    """vLLM refuses ``GritLM`` without this folder, so no upstream class is replaced."""
    from vllm.model_executor.models import registry

    assert ARCHITECTURE not in registry._TEXT_GENERATION_MODELS
    assert ARCHITECTURE not in registry._EMBEDDING_MODELS
    assert registry._PREVIOUSLY_SUPPORTED_MODELS[ARCHITECTURE] == "0.28.0"


def test_registration_contract(monkeypatch):
    """The entry point registers the factory under the checkpoint's architecture."""
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
        is_vllm_model,
    )

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]

    factory_cls = getattr(src_package(), FACTORY_CLASS)
    assert factory_cls is src_module("factory").GritLMForCausalLM
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    assert not is_pooling_model(factory_cls)

    pyproject = tomllib.loads((_FOLDER / "pyproject.toml").read_text())
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"gritlm_neuron": "gritlm_neuron.plugin:register"}
    assert pyproject["tool"]["setuptools"]["package-dir"] == {"gritlm_neuron": "src"}

    calls = []

    class _FakeRegistry:
        @staticmethod
        def register_model(arch, target):
            calls.append((arch, target))

    import vllm

    monkeypatch.setattr(vllm, "ModelRegistry", _FakeRegistry)
    plugin = src_module("plugin")
    plugin.register()
    plugin.register()
    # Lazy string form: registering imports nothing, and a second call is safe.
    assert calls == [(ARCHITECTURE, f"gritlm_neuron.factory:{FACTORY_CLASS}")] * 2
    assert plugin.ARCHITECTURE == ARCHITECTURE


def test_vllm_resolves_the_neuron_factory(tmp_path):
    """vLLM resolves the pinned config to this factory, as a generate model."""
    from vllm import ModelRegistry
    from vllm.config import ModelConfig

    write_pinned_config(str(tmp_path))
    factory_cls = getattr(src_package(), FACTORY_CLASS)
    ModelRegistry.register_model(ARCHITECTURE, factory_cls)
    model_config = ModelConfig(
        model=str(tmp_path), dtype="bfloat16", max_model_len=4096
    )
    assert model_config.architecture == ARCHITECTURE
    assert not model_config.using_transformers_backend()
    # ``--runner auto`` resolves to text generation.
    assert model_config.runner_type == "generate"
    model_cls, arch = ModelRegistry.resolve_model_cls(
        model_config.architecture, model_config=model_config
    )
    assert arch == ARCHITECTURE
    assert model_cls is factory_cls
    assert model_config.get_vocab_size() == 32000
    assert model_config.get_sliding_window() == 4096


# =============================================================================
# Config
# =============================================================================


def _check_gritlm_7b(config) -> None:
    assert config.vocab_size == 32000
    assert config.hidden_size == 4096
    assert config.intermediate_size == 14336
    assert config.num_hidden_layers == 32
    assert config.num_attention_heads == 32
    assert config.num_key_value_heads == 8
    assert config.head_dim == 128
    assert config.max_position_embeddings == 32768
    assert config.rms_norm_eps == 1e-5
    assert config.rope_parameters == {"rope_type": "default", "rope_theta": 10000.0}
    assert config.sliding_window == 4096
    assert config.tie_word_embeddings is False
    assert config.torch_dtype == torch.bfloat16


@pytest.mark.parametrize("source", ["mistral_config", "dict", "path"])
def test_config_from_pinned_config(source, tmp_path):
    """The three config forms give the GritLM-7B values."""
    config_cls = src_module("config").GritLMConfig
    if source == "mistral_config":
        hf = hf_config()
    elif source == "dict":
        hf = dict(PINNED_CONFIG)
    else:
        hf = write_pinned_config(str(tmp_path))
    _check_gritlm_7b(config_cls.from_configs(hf, None))


def test_config_from_autoconfig(tmp_path):
    """``AutoConfig`` reads the checkpoint config into ``MistralConfig``."""
    from transformers import AutoConfig, MistralConfig

    write_pinned_config(str(tmp_path))
    hf = AutoConfig.from_pretrained(str(tmp_path))
    assert isinstance(hf, MistralConfig)
    _check_gritlm_7b(src_module("config").GritLMConfig.from_configs(hf, None))


_BAD_OVERRIDES = [
    ({"quantization_config": {"quant_method": "fp8"}}, "quantization_config"),
    ({"torch_dtype": "float16"}, "dtype"),
    ({"hidden_act": "gelu"}, "hidden_act"),
    ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "rope_type"),
    ({"attention_bias": True}, "attention_bias"),
    ({"num_key_value_heads": 5}, "num_key_value_heads"),
    ({"sliding_window": 0}, "sliding_window"),
    ({"vocab_size": None}, "vocab_size"),
]


@pytest.mark.parametrize("override, message", _BAD_OVERRIDES)
def test_config_rejects_unsupported(override, message):
    """Each option that ``model.py`` does not implement is refused."""
    config_dict = {**PINNED_CONFIG, **override}
    with pytest.raises(ValueError, match=message):
        src_module("config").GritLMConfig.from_configs(config_dict, None)


def test_config_without_sliding_window():
    """A config without a window parses to full causal attention."""
    config_dict = {**PINNED_CONFIG, "sliding_window": None}
    config = src_module("config").GritLMConfig.from_configs(config_dict, None)
    assert config.sliding_window is None


# =============================================================================
# Factory engine checks
# =============================================================================


def _engine_config(
    max_model_len=4096,
    max_num_batched_tokens=4096,
    tp=8,
    runner_type="generate",
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=max_model_len, runner_type=runner_type
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
    )


def _validate(vllm_config, neuron_config=None, **config_overrides):
    config = src_module("config").GritLMConfig.from_configs(
        {**PINNED_CONFIG, **config_overrides}, None
    )
    factory_cls = src_module("factory").GritLMForCausalLM
    factory_cls._validate_engine_config(config, neuron_config, vllm_config)


def test_factory_accepts_the_tested_configuration():
    """TP 8 with a 4096-token model length and one prefill step is accepted."""
    _validate(_engine_config())
    _validate(_engine_config(max_model_len=2048, max_num_batched_tokens=2048))
    # Outside an engine (no current vLLM config) nothing is checked.
    _validate(None)


def test_factory_refuses_context_beyond_sliding_window():
    """A ``max_model_len`` above the 4096-token window is refused."""
    with pytest.raises(ValueError, match="sliding window"):
        _validate(_engine_config(max_model_len=4097, max_num_batched_tokens=4097))
    # Without a window, the length is not limited by this check.
    _validate(
        _engine_config(max_model_len=8192, max_num_batched_tokens=8192),
        sliding_window=None,
    )


def test_factory_refuses_pooling_runner():
    """The GritLM embedding mode is not implemented."""
    with pytest.raises(ValueError, match="text generation only"):
        _validate(_engine_config(runner_type="pooling"))


def test_factory_refuses_chunked_prefill_without_segments():
    """A multi-step prefill must read the earlier steps from the KV cache."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    with pytest.raises(ValueError, match="segmented prefill"):
        _validate(_engine_config(max_num_batched_tokens=1024), NeuronConfig())
    _validate(
        _engine_config(max_num_batched_tokens=1024),
        NeuronConfig(kv_segment_size_buckets=[1024]),
    )


@pytest.mark.parametrize("tp, ok", [(1, True), (8, True), (16, True), (3, False)])
def test_factory_tensor_parallel_sizes(tp, ok):
    """TP must divide the 32 query heads and divide or be a multiple of 8 KV heads."""
    if ok:
        _validate(_engine_config(tp=tp))
    else:
        with pytest.raises(ValueError, match="tensor-parallel size"):
            _validate(_engine_config(tp=tp))


# =============================================================================
# Pinned revision
# =============================================================================


def test_checkpoint_is_pinned_revision():
    """The tests, README.md and the serve example pin the same revision."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    assert MODEL_ID == "parasail-ai/GritLM-7B-vllm"
    assert CHECKPOINT_ENV == "GRITLM_CHECKPOINT_PATH"
    readme = (_FOLDER / "README.md").read_text()
    assert f"--revision {HF_REVISION}" in readme
    assert f'revision="{HF_REVISION}"' in readme
    revisions = set(re.findall(r"\b[0-9a-f]{40}\b", readme))
    assert revisions == {HF_REVISION}
