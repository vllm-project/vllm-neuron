# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config mapping and factory checks of the Qwen3.6-35B-A3B-FP8 contrib model.

CPU only. The tests check that ``Qwen36MoeConfig.from_configs`` reads the
``text_config`` of the pinned checkpoint (a copy of its ``config.json`` in
``test/qwen36_test_utils.py``), that the linear-attention state size at TP 16
is the number that the READMEs give, and that the factory rejects the configs
that the implementation does not compute.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/qwen3_6_35b_a3b_fp8/test/unit/test_config.py -v
"""

import copy
import importlib.util
import pathlib
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_qwen3_6_35b_a3b_fp8_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("qwen36_test_utils")
config_mod = _local_src.load("config")
factory_mod = _local_src.load("factory")
model_mod = _local_src.load("model")


def _pinned_hf_config():
    from transformers import Qwen3_5MoeConfig

    return Qwen3_5MoeConfig.from_dict(utils.pinned_config_dict())


def test_from_configs_reads_pinned_text_config():
    """Every field comes from the text_config of the pinned checkpoint."""
    for source in (utils.pinned_config_dict(), _pinned_hf_config()):
        cfg = config_mod.Qwen36MoeConfig.from_configs(source)
        assert cfg.vocab_size == 248320
        assert cfg.hidden_size == 2048
        assert cfg.num_hidden_layers == 40
        assert (cfg.num_attention_heads, cfg.num_key_value_heads) == (16, 2)
        assert cfg.head_dim == 256
        assert cfg.rope_theta == 10000000
        assert cfg.partial_rotary_factor == 0.25
        assert cfg.rotary_dim == 64
        assert cfg.rope_type == "default"
        assert cfg.attn_output_gate is True
        assert cfg.tie_word_embeddings is False
        assert cfg.torch_dtype == torch.bfloat16
        assert (cfg.linear_num_key_heads, cfg.linear_num_value_heads) == (16, 32)
        assert (cfg.linear_key_head_dim, cfg.linear_value_head_dim) == (128, 128)
        assert cfg.linear_conv_kernel_dim == 4
        assert (cfg.num_experts, cfg.num_experts_per_tok) == (256, 8)
        assert cfg.moe_intermediate_size == 512
        assert cfg.shared_expert_intermediate_size == 512
        assert cfg.full_attention_layers == list(range(3, 40, 4))
        assert cfg.layer_types.count("linear_attention") == 30
        assert cfg.fp8_block_size == (128, 128)
        factory_mod.validate_model_config(cfg)


def test_hidden_quantization_config_gives_no_block_size():
    """An empty quantization config (the serve override) reads as no FP8 config."""
    top = utils.pinned_config_dict()
    for hidden in ({}, {"quant_method": ""}):
        top["quantization_config"] = hidden
        assert config_mod.Qwen36MoeConfig.from_configs(top).fp8_block_size is None
    del top["quantization_config"]
    assert config_mod.Qwen36MoeConfig.from_configs(top).fp8_block_size is None


@pytest.mark.parametrize(
    "quant, message",
    [
        ({"quant_method": "gptq", "bits": 4}, "is not supported"),
        (dict(utils.PINNED_QUANTIZATION_CONFIG, weight_block_size=[64, 64]), "64"),
        ({"quant_method": "fp8"}, "weight_block_size"),
    ],
    ids=["gptq", "block64", "no_block"],
)
def test_rejects_other_quantization(quant, message):
    top = utils.pinned_config_dict()
    top["quantization_config"] = quant
    with pytest.raises(ValueError, match=message):
        config_mod.Qwen36MoeConfig.from_configs(top)


def test_layer_types_length_must_match():
    top = utils.pinned_config_dict()
    top["text_config"]["layer_types"] = top["text_config"]["layer_types"][:-1]
    with pytest.raises(ValueError, match="layer_types has 39 entries"):
        config_mod.Qwen36MoeConfig.from_configs(top)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"dtype": "float32"}, "dtype"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"attn_output_gate": False}, "attn_output_gate"),
        ({"head_dim": 1024}, "head_dim 1024"),
        ({"linear_num_value_heads": 24}, "linear_num_value_heads 24"),
    ],
    ids=["fp32", "tied", "no_gate", "head_dim", "value_heads"],
)
def test_factory_rejects_unsupported_config(change, message):
    top = utils.pinned_config_dict()
    top["text_config"].update(change)
    cfg = config_mod.Qwen36MoeConfig.from_configs(top)
    with pytest.raises(ValueError, match=message):
        factory_mod.validate_model_config(cfg)


def test_factory_rejects_other_rope_type():
    top = utils.pinned_config_dict()
    rope = copy.deepcopy(top["text_config"]["rope_parameters"])
    rope.update(rope_type="yarn", factor=4.0)
    top["text_config"]["rope_parameters"] = rope
    cfg = config_mod.Qwen36MoeConfig.from_configs(top)
    with pytest.raises(ValueError, match="rope_type 'yarn'"):
        factory_mod.validate_model_config(cfg)


def _vllm_config(
    prefix_caching=False, tp=16, pp=1, speculative=None, cache_dtype="auto", lora=None
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=prefix_caching, cache_dtype=cache_dtype
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, pipeline_parallel_size=pp
        ),
        speculative_config=speculative,
        lora_config=lora,
    )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"prefix_caching": True}, "Prefix caching is on"),
        ({"tp": 32}, "Tensor parallel size 32"),
        ({"tp": 3}, "Tensor parallel size 3"),
        ({"pp": 2}, "Pipeline parallelism"),
        ({"speculative": object()}, "Speculative decoding"),
        ({"cache_dtype": "fp8"}, "KV cache dtype 'fp8'"),
        ({"lora": object()}, "LoRA is not supported"),
    ],
    ids=["prefix_caching", "tp32", "tp3", "pp2", "speculative", "fp8_kv", "lora"],
)
def test_factory_rejects_unsupported_vllm_config(kwargs, message):
    with mock.patch(
        "vllm.config.get_current_vllm_config",
        return_value=_vllm_config(**kwargs),
    ):
        with pytest.raises(ValueError, match=message):
            factory_mod._validate_vllm_config()


def test_factory_accepts_tested_vllm_config():
    with mock.patch("vllm.config.get_current_vllm_config", return_value=_vllm_config()):
        factory_mod._validate_vllm_config()


def test_linear_state_size_at_tp16():
    """One state row is 4,024,320 bytes at TP 16, about 1.9 GiB for 512 blocks."""
    cfg = config_mod.Qwen36MoeConfig.from_configs(utils.pinned_config_dict())
    per_row = model_mod.linear_state_bytes_per_row(cfg, 16)
    # 30 linear layers. Each rank holds 1 key head and 2 value heads of 128:
    # conv state (2 * 128 + 2 * 128) * 3 * 2 bytes, recurrent state
    # 2 * 128 * 128 * 4 bytes.
    assert per_row == 30 * (512 * 3 * 2 + 2 * 128 * 128 * 4) == 4024320
    total = per_row * (512 + 1)
    assert 1.9 < total / 1024**3 < 2.0
    assert total < model_mod.MAX_STATE_BYTES
