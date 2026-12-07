# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration, config and factory tests for Bloom in CPU mode.

The tests check:
  1. The registration contract: the architecture of the pinned checkpoint, the
     factory that ``src/`` exports, vLLM's model protocol, and the
     ``vllm.general_plugins`` entry point of ``pyproject.toml`` and
     ``src/plugin.py``.
  2. The config parse of the pinned ``config.json``.
  3. The configurations that the factory rejects.

``config.json`` comes from ``BLOOM_CHECKPOINT_PATH`` when it is set, and
otherwise from the HuggingFace Hub at the pinned revision (one small file).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/bloom/test/unit/ -v
"""

import pathlib
import tomllib
from types import SimpleNamespace

import pytest
import torch

import bloom_test_utils as U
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
    lazy string form. vLLM ships its own ``BloomForCausalLM``, so the test also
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
    assert factory is src_module("factory").BloomForCausalLM
    assert factory.__module__ == f"{SRC_PACKAGE_NAME}.factory"

    assert is_vllm_model(factory)
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)

    pyproject = tomllib.loads((_FOLDER / "pyproject.toml").read_text())
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"bloom_neuron": "bloom_neuron.plugin:register"}
    assert pyproject["tool"]["setuptools"]["package-dir"] == {"bloom_neuron": "src"}

    calls = []
    monkeypatch.setattr(
        vllm.ModelRegistry,
        "register_model",
        lambda arch, model_cls: calls.append((arch, model_cls)),
    )
    src_module("plugin").register()
    src_module("plugin").register()
    expected = (U.ARCHITECTURE, "bloom_neuron.factory:BloomForCausalLM")
    assert calls == [expected, expected]
    monkeypatch.undo()

    ModelRegistry.register_model(U.ARCHITECTURE, factory)
    assert ModelRegistry._try_load_model_cls(U.ARCHITECTURE) is factory


def test_config_from_pinned_checkpoint(hf_config_dict):
    """The pinned config.json gives the bloom-560m geometry."""
    from transformers import BloomConfig as HFBloomConfig

    BloomConfig = src_module("config").BloomConfig

    for source in (hf_config_dict, HFBloomConfig(**hf_config_dict)):
        config = BloomConfig.from_configs(source)
        assert config.hidden_size == 1024
        assert config.num_hidden_layers == 24
        assert config.num_attention_heads == 16
        assert config.head_dim == 64
        assert config.intermediate_size == 4096
        assert config.vocab_size == 250880
        assert config.layer_norm_epsilon == pytest.approx(1e-5)
        assert config.apply_residual_connection_post_layernorm is False
        assert config.tie_word_embeddings is True
        # The checkpoint stores float16 weights. The model computes in bf16.
        assert config.torch_dtype == torch.bfloat16

    # config.json of this checkpoint has no length field, so vLLM derives no
    # maximum length from it (see the README).
    assert not {"seq_length", "max_position_embeddings", "n_positions"} & set(
        hf_config_dict
    )

    # The pinned config passes the factory validation.
    src_module("factory").BloomForCausalLM._validate_config(
        HFBloomConfig(**hf_config_dict), None
    )


def test_factory_rejects_unsupported_config(hf_config_dict):
    """Quantized checkpoints and heads wider than the ALiBi layout allows."""
    from transformers import BloomConfig as HFBloomConfig

    factory_mod = src_module("factory")
    validate = factory_mod.BloomForCausalLM._validate_config

    quantized = HFBloomConfig(**hf_config_dict)
    quantized.quantization_config = {"quant_method": "fp8"}
    with pytest.raises(ValueError, match="unquantized"):
        validate(quantized, None)

    # The geometry of bigscience/bloom-7b1: 32 heads of 128 dims. The ALiBi
    # layout needs 5 free dims of the 128-dim padded head.
    wide_dict = {
        k: v
        for k, v in hf_config_dict.items()
        if k not in ("n_head", "num_attention_heads", "n_embed", "hidden_size")
    }
    wide = HFBloomConfig(**wide_dict, n_embed=4096, n_head=32)
    assert wide.hidden_size // wide.num_attention_heads == 128
    with pytest.raises(ValueError, match="head_dim"):
        validate(wide, None)
    assert factory_mod.PADDED_HEAD_DIM - factory_mod.ALIBI_EXTRA_DIMS == 123

    odd = HFBloomConfig(**wide_dict, n_embed=1000, n_head=16)
    with pytest.raises(ValueError, match="does not divide"):
        validate(odd, None)


def test_factory_rejects_unsupported_engine_config(monkeypatch):
    """A split prefill without segmented prefill, and too long a model length.

    Without segmented prefill, the prefill path attends only to the tokens of
    its own step, so a prompt that can prefill in two steps needs segmented
    prefill. The ALiBi position features are exact below 65,536 positions.
    The factory reads the engine config that the model runner sets with
    ``set_current_vllm_config``.
    """
    import vllm.config

    factory_mod = src_module("factory")
    factory_mod.check_max_model_len(2048)
    factory_mod.check_max_model_len(65536)
    with pytest.raises(ValueError, match="ALiBi position features"):
        factory_mod.check_max_model_len(65537)

    check = factory_mod.check_prefill_fits_one_step

    check(2048, 2048, segmented_prefill=False)
    check(2048, 4096, segmented_prefill=False)
    check(2048, 1024, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(2048, 1000, segmented_prefill=False)

    def engine(max_model_len, budget, neuron_config=None, cache_dtype="auto"):
        return SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=max_model_len),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=budget),
            cache_config=SimpleNamespace(cache_dtype=cache_dtype),
            additional_config={"neuron_config": neuron_config or {}},
        )

    # No engine config (a model built outside the model runner): no check.
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    factory_mod._validate_engine_config()

    cases = [
        # (max_model_len, budget, neuron_config, cache dtype, rejected)
        (2048, 2048, None, "auto", False),
        # 1024 is a supported segment size, so segmented prefill is on.
        (2048, 1024, None, "auto", False),
        # 1000 is not a segment size, so segmented prefill stays off.
        (2048, 1000, None, "auto", True),
        # An FP8 KV cache without the packed layout keeps segmented prefill off.
        (2048, 1024, None, "fp8_e4m3", True),
        # Explicit segment buckets turn segmented prefill on.
        (2048, 1000, {"kv_segment_size_buckets": [1024]}, "auto", False),
        # Positions from 65,536 on are not exact in the ALiBi features.
        (70000, 70000, None, "auto", True),
    ]
    for max_model_len, budget, neuron_config, cache_dtype, rejected in cases:
        config = engine(max_model_len, budget, neuron_config, cache_dtype)
        monkeypatch.setattr(
            vllm.config, "get_current_vllm_config_or_none", lambda c=config: c
        )
        if rejected:
            with pytest.raises(ValueError, match="segmented prefill|ALiBi position"):
                factory_mod._validate_engine_config()
        else:
            factory_mod._validate_engine_config()
