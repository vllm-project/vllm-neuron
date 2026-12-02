# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config parsing and factory checks of the Step3 contrib model. CPU only.

- ``Step3Config.from_configs`` maps the ``config.json`` of the pinned
  checkpoint from each form the engine and the tests use: a dict, a path,
  and vLLM's ``Step3VLConfig``.
- The factory rejects the configurations that this folder does not
  implement, and accepts the multimodal call form of ``from_configs`` that
  the model runner uses for a checkpoint with a ``vision_config``.
- The engine checks: the prefill chunking rule, the KV cache dtype and
  speculative decoding.
- The TP and EP checks of the model modules.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/step3/test/unit -v
"""

import importlib.util
import json
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_step3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("step3_reference")


def _assert_real_config(config) -> None:
    assert config.hidden_size == 7168
    assert config.intermediate_size == 18432
    assert config.num_hidden_layers == 61
    assert config.num_attention_heads == 64
    assert config.num_key_value_heads == 1
    assert config.head_dim == 256
    assert config.share_q_dim == 2048
    assert config.vocab_size == 128815
    assert config.max_position_embedding == 65536
    assert config.moe_num_experts == 48
    assert config.moe_top_k == 3
    assert config.moe_intermediate_size == 5120
    assert config.share_expert_dim == 5120
    assert config.norm_expert_weight is False
    assert config.rope_theta == 500000
    assert config.rope_scaling is None
    assert config.rms_norm_eps == 1e-5
    assert config.torch_dtype == torch.bfloat16
    assert config.moe_layers_enum == tuple(range(4, 60))
    dense = [i for i in range(61) if not config.is_moe_layer(i)]
    assert dense == [0, 1, 2, 3, 60]


def test_config_from_checkpoint_dict():
    config = _local_src.load("config").Step3Config
    _assert_real_config(config.from_configs(_reference.real_config()))


def test_config_from_checkpoint_path():
    config = _local_src.load("config").Step3Config
    _assert_real_config(config.from_configs(_reference.checkpoint_file("config.json")))


def test_config_from_vllm_step3_vl_config(tmp_path):
    """vLLM reads ``model_type`` ``step3_vl`` with its ``Step3VLConfig``."""
    from vllm.transformers_utils.configs.step3_vl import Step3VLConfig

    with open(tmp_path / "config.json", "w") as f:
        json.dump(_reference.real_config(), f)
    hf_config = Step3VLConfig.from_pretrained(str(tmp_path))
    config = _local_src.load("config").Step3Config.from_configs(hf_config)
    _assert_real_config(config)


def _tiny(**overrides):
    config = _local_src.load("config").Step3Config
    return config.from_configs(
        {"text_config": _reference.tiny_text_config(**overrides)}
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"torch_dtype": "float32"}, "bfloat16"),
        ({"num_attention_groups": 2}, "1 KV head"),
        (
            {
                "rope_parameters": {
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "rope_theta": 1e4,
                }
            },
            "default RoPE",
        ),
        ({"norm_expert_weight": True}, "norm_expert_weight"),
        ({"moe_layers_enum": "1,2,7"}, "outside"),
        ({"moe_top_k": 0}, "moe_top_k"),
    ],
)
def test_factory_rejects_unsupported_config(overrides, message):
    factory = _local_src.load().Step3VLForConditionalGeneration
    with pytest.raises(ValueError, match=message):
        factory._validate_config(_tiny(**overrides))


def test_factory_rejects_quantization():
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load().Step3VLForConditionalGeneration
    config = _tiny()
    config.neuron_config = NeuronConfig(quantization="fp8")
    with pytest.raises(ValueError, match="Quantization 'fp8'"):
        factory._validate_config(config)


def test_factory_accepts_tiny_and_real_config():
    factory = _local_src.load().Step3VLForConditionalGeneration
    factory._validate_config(_tiny())
    config = _local_src.load("config").Step3Config
    factory._validate_config(config.from_configs(_reference.real_config()))


def test_factory_builds_from_the_multimodal_call_form(monkeypatch):
    """The model runner passes text_neuron_config and encoder_neuron_config."""
    model_module = _local_src.load("model")
    _reference.patch_world(monkeypatch, model_module, 1, 0)
    _reference.patch_ep(monkeypatch, 1)
    factory = _local_src.load().Step3VLForConditionalGeneration
    hf_config = _reference.full_config(_reference.tiny_text_config())
    with torch.device("meta"):
        model = factory.from_configs(
            hf_config=hf_config,
            text_neuron_config=None,
            encoder_neuron_config=object(),
        )
    assert isinstance(model, model_module.Step3ForCausalLM)
    assert model.config.num_hidden_layers == 3


def test_prefill_chunking_rule():
    factory_module = _local_src.load("factory")
    factory_module.check_prefill_chunking(2048, 2048, None)
    factory_module.check_prefill_chunking(512, 2048, [512])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module.check_prefill_chunking(512, 2048, None)


def test_kv_cache_dtype_rule():
    factory_module = _local_src.load("factory")
    factory_module.check_kv_cache_dtype("auto")
    factory_module.check_kv_cache_dtype("bfloat16")
    factory_module.check_kv_cache_dtype(None)
    with pytest.raises(ValueError, match="fp8"):
        factory_module.check_kv_cache_dtype("fp8")


def _engine_config(**overrides):
    values = {
        "cache_config": SimpleNamespace(cache_dtype="auto"),
        "speculative_config": None,
        "model_config": SimpleNamespace(max_model_len=2048),
        "scheduler_config": SimpleNamespace(max_num_batched_tokens=2048),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"cache_config": SimpleNamespace(cache_dtype="fp8")}, "kv_cache_dtype"),
        ({"speculative_config": object()}, "Speculative decoding"),
        (
            {"scheduler_config": SimpleNamespace(max_num_batched_tokens=512)},
            "segmented prefill is off",
        ),
    ],
)
def test_factory_engine_checks(monkeypatch, overrides, message):
    import vllm.config as vllm_config_module

    factory_module = _local_src.load("factory")
    monkeypatch.setattr(
        vllm_config_module,
        "get_current_vllm_config_or_none",
        lambda: _engine_config(**overrides),
    )
    with pytest.raises(ValueError, match=message):
        factory_module._check_vllm_config(None)


def test_factory_engine_checks_pass_for_the_tested_setup(monkeypatch):
    import vllm.config as vllm_config_module

    factory_module = _local_src.load("factory")
    monkeypatch.setattr(
        vllm_config_module, "get_current_vllm_config_or_none", _engine_config
    )
    factory_module._check_vllm_config(None)


def test_attention_rejects_tp_that_does_not_divide_the_heads(monkeypatch):
    model_module = _local_src.load("model")
    config = _tiny()
    _reference.patch_world(monkeypatch, model_module, 16, 0)
    with pytest.raises(ValueError, match="does not divide the 8 attention heads"):
        model_module.Step3Attention(config, 0)


def test_mlp_rejects_tp_that_does_not_divide_the_intermediate_size(monkeypatch):
    model_module = _local_src.load("model")
    config = _tiny()
    _reference.patch_world(monkeypatch, model_module, 8, 0)
    with pytest.raises(ValueError, match="MLP intermediate size 100"):
        model_module.Step3MLP(config, 100)


def test_moe_rejects_bad_ep_degree(monkeypatch):
    model_module = _local_src.load("model")
    config = _tiny(moe_num_experts=8)
    _reference.patch_world(monkeypatch, model_module, 8, 0)
    _reference.patch_ep(monkeypatch, 4, 0, 2, 0)
    model_module.Step3MoE(config)
    config = _tiny(moe_num_experts=6)
    with pytest.raises(ValueError, match="does not divide by the EP degree"):
        model_module.Step3MoE(config)
    _reference.patch_ep(monkeypatch, 4, 0, 1, 0)
    with pytest.raises(ValueError, match="is not equal to the TP degree"):
        model_module.Step3MoE(_tiny(moe_num_experts=8))


def test_tiny_checkpoint_config_has_the_real_layout():
    """The tiny checkpoints copy every top-level field of the real config.json."""
    real = _reference.real_config()
    tiny = _reference.full_config(_reference.tiny_text_config())
    assert {k: v for k, v in tiny.items() if k != "text_config"} == {
        k: v for k, v in real.items() if k != "text_config"
    }
    # The tiny text_config has every field of the real one.
    assert set(_reference.tiny_text_config()) == set(real["text_config"])
