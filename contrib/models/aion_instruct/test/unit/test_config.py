# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config tests of the Aion Instruct contrib model. CPU only.

1. ``test_hf_config_matches_checkpoint_code``: the fields, the defaults and
   the default RoPE of ``hf_config.AionInstructHFConfig`` are those of the
   checkpoint's ``configuration_aion_instruct.py``. The test reads that file
   as text with ``ast``; it does not run it.
2. ``test_pinned_config``: config.json at the pinned revision is the copy in
   the tests, and every way to read it gives the same ``AionInstructConfig``:
   21 sliding-window layers with a 2,048-token window and 7 full-attention
   layers, YaRN on the full layers.
3. The RoPE layouts: no ``rope_parameters``, a flat dict, a legacy
   ``rope_scaling`` with ``rope_theta``, and a layer type without an entry.
4. The settings that the model does not implement raise ``ValueError``.
5. The factory checks: quantization, the KV cache dtype and chunked prefill.

Tests 1 and 2 read config.json and the configuration code of the pinned
revision (from ``AION_INSTRUCT_CHECKPOINT_PATH`` or the Hub), no weights.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/aion_instruct/test/unit/test_config.py -v
"""

import ast
import copy
import dataclasses
import importlib.util
import json
import pathlib
import sys
import types

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_aion_instruct_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("aion_instruct_test_utils")
hf_config = _local_src.load("hf_config")
config_module = _local_src.load("config")
factory = _local_src.load("factory")
AionInstructConfig = config_module.AionInstructConfig
AionInstructHFConfig = hf_config.AionInstructHFConfig


def _pinned(**overrides) -> dict:
    return {**copy.deepcopy(utils.PINNED_CONFIG), **overrides}


def _checkpoint_code_fields() -> tuple[dict, dict, float, tuple]:
    """Read the field defaults, the default RoPE, the default base and the layer
    types from the checkpoint's configuration code, without running it."""
    with open(utils.pinned_file("configuration_aion_instruct.py")) as f:
        tree = ast.parse(f.read())
    (cls,) = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AionInstructConfig"
    ]
    fields = {
        node.target.id: ast.literal_eval(node.value)
        for node in cls.body
        if isinstance(node, ast.AnnAssign) and node.value is not None
    }
    (theta,) = [
        ast.literal_eval(node.value)
        for node in cls.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "default_theta"
    ]
    (default_rope,) = [
        ast.literal_eval(node.value)
        for node in ast.walk(cls)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "rope_parameters"
        and isinstance(node.value, ast.Dict)
    ]
    (layer_types,) = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and node.targets[0].id == "ATTENTION_LAYER_TYPES"
    ]
    return fields, default_rope, theta, layer_types


def test_hf_config_matches_checkpoint_code():
    fields, default_rope, theta, layer_types = _checkpoint_code_fields()
    ours = {
        name: getattr(AionInstructHFConfig, name)
        for name in AionInstructHFConfig.__annotations__
    }
    assert ours == fields
    assert len(fields) == 21
    assert hf_config.default_rope_parameters() == default_rope
    assert AionInstructHFConfig.default_theta == theta == hf_config.DEFAULT_ROPE_THETA
    assert set(hf_config.ATTENTION_LAYER_TYPES) == set(layer_types)
    assert AionInstructHFConfig.model_type == utils.PINNED_CONFIG["model_type"]


def test_pinned_config(tmp_path):
    pinned = utils.pinned_config()
    assert pinned == utils.PINNED_CONFIG
    path = tmp_path / "config.json"
    path.write_text(json.dumps(pinned))

    from_path = AionInstructConfig.from_configs(str(path))
    from_dict = AionInstructConfig.from_configs(pinned)
    from_hf = AionInstructConfig.from_configs(AionInstructHFConfig(**pinned))
    assert from_path == from_dict == from_hf

    cfg = from_dict
    assert cfg.layer_types.count("sliding_attention") == 21
    assert cfg.layer_types.count("full_attention") == 7
    assert [i for i in range(28) if not cfg.is_sliding_layer(i)] == [
        2,
        3,
        4,
        9,
        13,
        15,
        16,
    ]
    assert cfg.sliding_window == 2048
    assert cfg.rope_parameters["full_attention"]["rope_type"] == "yarn"
    assert cfg.rope_parameters["full_attention"]["factor"] == 16.0
    assert cfg.rope_parameters["sliding_attention"] == {
        "rope_type": "default",
        "rope_theta": 32000,
    }
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (
        24,
        8,
        128,
    )


def test_default_rope_parameters():
    """No rope_parameters gives YaRN on the full layers and the default RoPE."""
    config = _pinned()
    del config["rope_parameters"]
    cfg = AionInstructConfig.from_configs(config)
    hf = AionInstructHFConfig(**config)
    expected = {
        "full_attention": {
            "rope_type": "yarn",
            "factor": 16.0,
            "original_max_position_embeddings": 2048,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "rope_theta": 32000.0,
        },
        "sliding_attention": {"rope_type": "default", "rope_theta": 32000.0},
    }
    assert cfg.rope_parameters == expected
    assert hf.rope_parameters == expected


def test_flat_and_legacy_rope_parameters():
    """A flat dict applies to every type; rope_scaling and rope_theta fold in."""
    flat = _pinned(rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
    cfg = AionInstructConfig.from_configs(flat)
    assert cfg.rope_parameters == {
        "full_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
    }
    assert AionInstructHFConfig(**flat).rope_parameters == cfg.rope_parameters

    legacy = _pinned(rope_theta=50000.0, rope_scaling={"rope_type": "default"})
    del legacy["rope_parameters"]
    cfg = AionInstructConfig.from_configs(legacy)
    assert cfg.rope_parameters["sliding_attention"]["rope_theta"] == 50000.0
    assert AionInstructHFConfig(**legacy).rope_parameters == cfg.rope_parameters


def test_layer_types_in_use_only():
    """Only the layer types in use keep a RoPE dict; a missing one is default."""
    full_only = _pinned(layer_types=None)
    cfg = AionInstructConfig.from_configs(full_only)
    assert cfg.layer_types == ["full_attention"] * 28
    assert list(cfg.rope_parameters) == ["full_attention"]
    assert AionInstructHFConfig(**full_only).layer_types == cfg.layer_types

    no_sliding_entry = _pinned(
        rope_parameters={"full_attention": {"rope_type": "default"}}
    )
    cfg = AionInstructConfig.from_configs(no_sliding_entry)
    assert cfg.rope_parameters["sliding_attention"] == {
        "rope_type": "default",
        "rope_theta": 32000.0,
    }


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"dtype": "float32"}, "bfloat16"),
        ({"layer_types": ["full_attention"] * 27}, "layer_types has 27"),
        ({"layer_types": ["chunked_attention"] * 28}, "not supported"),
        ({"sliding_window": None}, "sliding_window"),
        ({"num_key_value_heads": 5}, "multiple"),
        (
            {
                "rope_parameters": {
                    "full_attention": {"rope_type": "yarn", "factor": 4.0},
                    "sliding_attention": {"rope_type": "yarn", "factor": 4.0},
                }
            },
            "sliding_attention layers",
        ),
        (
            {"rope_parameters": {"full_attention": {"rope_type": "llama3"}}},
            "llama3",
        ),
        (
            {
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "default",
                        "partial_rotary_factor": 0.5,
                    }
                }
            },
            "partial_rotary_factor",
        ),
        (
            {
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "yarn",
                        "factor": 16.0,
                        "original_max_position_embeddings": 2048,
                        "low_freq_factor": 1.0,
                    }
                }
            },
            "low_freq_factor",
        ),
    ],
)
def test_rejects_unsupported(overrides, match):
    with pytest.raises(ValueError, match=match):
        AionInstructConfig.from_configs(_pinned(**overrides))


def test_hf_config_rejects_bad_layout():
    with pytest.raises(ValueError, match="layer_types entries"):
        AionInstructHFConfig(**_pinned(layer_types=["local"] * 28))
    with pytest.raises(ValueError, match="sliding_window must be set"):
        AionInstructHFConfig(**_pinned(sliding_window=None))


def test_dataclass_fields_are_known():
    """Every AionInstructConfig field is a config.json key or the NeuronConfig."""
    names = {f.name for f in dataclasses.fields(AionInstructConfig)}
    assert names - set(utils.PINNED_CONFIG) == {"torch_dtype", "neuron_config"}


def test_factory_rejects_quantization():
    factory.validate_config(_pinned(), NeuronConfig())
    with pytest.raises(ValueError, match="Quantization 'fp8'"):
        factory.validate_config(_pinned(), types.SimpleNamespace(quantization="fp8"))
    with pytest.raises(ValueError, match="quantization_config"):
        factory.validate_config(
            _pinned(quantization_config={"quant_method": "fp8"}), None
        )


def test_engine_kv_cache_dtype():
    engine = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="fp8")
    )
    with pytest.raises(ValueError, match="bfloat16"):
        factory.check_engine_config(engine)
    factory.check_engine_config(None)
    factory.check_engine_config(
        types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="auto"))
    )


def test_prefill_chunking():
    factory.check_prefill_chunking(4096, 4096, False)
    factory.check_prefill_chunking(512, 4096, True)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory.check_prefill_chunking(512, 4096, False)
