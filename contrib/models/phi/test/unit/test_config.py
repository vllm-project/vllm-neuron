# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests for the registration contract, the config and the factory checks.

These tests need no Neuron device and no checkpoint download.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/phi/test/unit/test_config.py -v
"""

import tomllib
from pathlib import Path

import pytest
import torch

from phi_test_utils import (
    ARCHITECTURE,
    HEAD_DIM,
    NUM_CHECKPOINT_TENSORS,
    NUM_LAYERS,
    PINNED_CONFIG,
    ROTARY_DIM,
    src_module,
    src_package,
)

_FOLDER = Path(__file__).resolve().parents[2]


# =============================================================================
# Registration contract
# =============================================================================


def test_plugin_entry_point_and_lazy_registration(monkeypatch):
    """The entry point calls register(), which registers the lazy string form."""
    with open(_FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)["project"]
    entry_points = project["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"phi_neuron": "phi_neuron.plugin:register"}

    from vllm import ModelRegistry

    calls = []
    monkeypatch.setattr(
        ModelRegistry,
        "register_model",
        lambda arch, impl: calls.append((arch, impl)),
    )
    plugin = src_module("plugin")
    # Safe to call more than once: vLLM runs the plugin in every process.
    plugin.register()
    plugin.register()
    assert calls == [(ARCHITECTURE, "phi_neuron.factory:PhiForCausalLM")] * 2
    assert plugin.ARCHITECTURE == PINNED_CONFIG["architectures"][0]


def test_factory_class_registers_with_vllm():
    """The factory class satisfies vLLM's ModelRegistry checks."""
    from vllm import ModelRegistry

    factory_cls = src_package().PhiForCausalLM
    ModelRegistry.register_model(ARCHITECTURE, factory_cls)
    assert ARCHITECTURE in ModelRegistry.get_supported_archs()
    assert issubclass(factory_cls, torch.nn.Module)


# =============================================================================
# Config
# =============================================================================


def test_config_from_pinned_json():
    """The pinned config.json parses to the phi-2 geometry and BF16 compute."""
    config_module = src_module("config")
    cfg = config_module.PhiConfig.from_configs(dict(PINNED_CONFIG))
    assert cfg.hidden_size == 2560
    assert cfg.intermediate_size == 10240
    assert cfg.num_hidden_layers == NUM_LAYERS
    assert cfg.num_attention_heads == 32
    assert cfg.num_key_value_heads == 32
    assert cfg.head_dim == HEAD_DIM
    assert cfg.rotary_dim == ROTARY_DIM
    assert cfg.rope_theta == 10000.0
    assert cfg.layer_norm_eps == 1e-5
    assert cfg.vocab_size == 51200
    assert cfg.tie_word_embeddings is False
    assert cfg.rope_scaling is None
    # The checkpoint is float16. The model computes in bfloat16.
    assert cfg.torch_dtype == config_module.PHI_COMPUTE_DTYPE == torch.bfloat16


def test_config_rope_parameters_form():
    """A null num_key_value_heads gives MHA, and rope_parameters gives RoPE."""
    raw = dict(PINNED_CONFIG)
    raw["num_key_value_heads"] = None
    del raw["partial_rotary_factor"]
    raw["rope_theta"] = None
    raw["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 20000.0,
        "partial_rotary_factor": 0.4,
    }
    cfg = src_module("config").PhiConfig.from_configs(raw)
    assert cfg.num_key_value_heads == 32
    assert cfg.rotary_dim == ROTARY_DIM
    assert cfg.rope_theta == 20000.0


def test_config_from_hf_pretrained_config():
    """The HF PhiConfig of the installed transformers parses the same way."""
    from transformers import PhiConfig as HFPhiConfig

    values = {
        k: v
        for k, v in PINNED_CONFIG.items()
        if k
        not in (
            "_name_or_path",
            "architectures",
            "model_type",
            "torch_dtype",
            "transformers_version",
            "rope_scaling",
            "partial_rotary_factor",
            "rope_theta",
        )
    }
    hf = HFPhiConfig(
        **values,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.4,
        },
    )
    cfg = src_module("config").PhiConfig.from_configs(hf)
    assert cfg.head_dim == HEAD_DIM
    assert cfg.rotary_dim == ROTARY_DIM
    assert cfg.rope_theta == 10000.0
    assert cfg.num_key_value_heads == 32


# =============================================================================
# Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"hidden_act": "relu"}, "hidden_act"),
        ({"qk_layernorm": True}, "qk_layernorm"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"num_key_value_heads": 8}, "num_key_value_heads"),
        ({"partial_rotary_factor": 0.0}, "rotary_dim"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "rope_type"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
    ],
)
def test_factory_rejects_unsupported_config(override, message):
    """The factory stops at construction for a configuration it cannot run."""
    raw = dict(PINNED_CONFIG)
    raw.update(override)
    with pytest.raises(ValueError, match=message):
        src_package().PhiForCausalLM._validate_config(raw, None)


def test_factory_accepts_pinned_config():
    src_package().PhiForCausalLM._validate_config(dict(PINNED_CONFIG), None)


def _engine_config(max_num_batched_tokens, max_model_len, cache_dtype="auto"):
    """Return the engine settings that ``_validate_engine_config`` reads."""
    from types import SimpleNamespace

    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        model_config=SimpleNamespace(max_model_len=max_model_len),
        additional_config={},
    )


@pytest.mark.parametrize(
    "max_num_batched_tokens, max_model_len, cache_dtype, message",
    [
        # One prefill step per prompt: accepted.
        (2048, 2048, "auto", None),
        # A supported segment size turns segmented prefill on: accepted.
        (512, 2048, "auto", None),
        # Two prefill steps without segmented prefill: refused.
        (1000, 2048, "auto", "segmented prefill is off"),
        # The KV cache stays in bfloat16: an FP8 KV cache is refused.
        (2048, 2048, "fp8_e4m3", "kv_cache_dtype"),
    ],
)
def test_factory_engine_checks(
    max_num_batched_tokens, max_model_len, cache_dtype, message
):
    factory_cls = src_package().PhiForCausalLM
    engine = _engine_config(max_num_batched_tokens, max_model_len, cache_dtype)
    if message is None:
        factory_cls._validate_engine_config(engine)
    else:
        with pytest.raises(ValueError, match=message):
            factory_cls._validate_engine_config(engine)


def test_weight_mappings_cover_checkpoint_keys():
    """The mapped checkpoint keys follow the HF phi-2 names, with no duplicate."""
    model_cls = src_module("model").PhiForCausalLM
    mappings = model_cls.build_weight_mappings(NUM_LAYERS)
    keys = []
    for value in mappings.values():
        keys.extend(value if isinstance(value, list) else [value])
    assert len(keys) == len(set(keys)) == NUM_CHECKPOINT_TENSORS
    for layer in (0, NUM_LAYERS - 1):
        p = f"model.layers.{layer}"
        for name in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.dense",
            "mlp.fc1",
            "mlp.fc2",
            "input_layernorm",
        ):
            assert f"{p}.{name}.weight" in keys
            assert f"{p}.{name}.bias" in keys
