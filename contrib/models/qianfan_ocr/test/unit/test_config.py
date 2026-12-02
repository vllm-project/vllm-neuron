# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config mapping and rejection rules of the Qianfan-OCR text decoder. CPU only.

1. ``QianfanOCRTextConfig.from_configs`` maps the ``config.json`` of the
   pinned checkpoint: as a dict, as a path, and as the transformers config
   object that vLLM builds from it.
2. The config and the factory reject the settings that the model does not
   implement (text model type, activation, attention bias, sliding window,
   RoPE type and scaling, tied embeddings, quantized checkpoints, quantization
   modes and a KV cache dtype other than BF16).
3. The TP layout of the heads and of the padded vocabulary, and the prefill
   chunking rule: without segmented prefill a prompt must prefill in one step.

The checkpoint's ``config.json`` comes from ``QIANFAN_OCR_CHECKPOINT_DIR`` or
from the HuggingFace Hub at the pinned revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/qianfan_ocr/test/unit -v
"""

import copy
import importlib.util
import os
import pathlib
import shutil
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_qianfan_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qianfan_ocr_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")
_model = _local_src.load("model")


def _check_checkpoint(cfg) -> None:
    """The text fields of baidu/Qianfan-OCR."""
    assert (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers) == (
        2560,
        9728,
        36,
    )
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (
        32,
        8,
        128,
    )
    assert cfg.vocab_size == 153678
    assert cfg.max_position_embeddings == 32768
    assert cfg.rms_norm_eps == 1e-6
    assert cfg.rope_theta == 5000000.0
    assert cfg.tie_word_embeddings is False
    assert cfg.torch_dtype == torch.bfloat16


@pytest.fixture(scope="module")
def checkpoint_config() -> dict:
    return _reference.read_config_json()


@pytest.fixture(scope="module")
def config_dir(tmp_path_factory) -> str:
    """A directory with the checkpoint's config.json."""
    path = tmp_path_factory.mktemp("qianfan_ocr_config")
    shutil.copy(_reference.checkpoint_file("config.json"), path / "config.json")
    return str(path)


def test_from_configs_maps_checkpoint_dict(checkpoint_config):
    assert checkpoint_config["architectures"] == [_reference.ARCHITECTURE]
    _check_checkpoint(_config.QianfanOCRTextConfig.from_configs(checkpoint_config))


def test_from_configs_maps_checkpoint_path(config_dir):
    _check_checkpoint(
        _config.QianfanOCRTextConfig.from_configs(
            os.path.join(config_dir, "config.json")
        )
    )


def test_from_configs_maps_transformers_config(config_dir):
    """vLLM reads config.json with the transformers class of ``qianfan_ocr``."""
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(config_dir)
    assert type(hf_config).__name__ == "QianfanOCRConfig"
    _check_checkpoint(_config.QianfanOCRTextConfig.from_configs(hf_config))


@pytest.mark.parametrize(
    "text_override, top_override, match",
    [
        ({"model_type": "llama"}, {}, "model_type"),
        ({"hidden_act": "gelu"}, {}, "hidden_act"),
        ({"attention_bias": True}, {}, "attention_bias"),
        ({"use_sliding_window": True}, {}, "use_sliding_window"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, {}, "RoPE type"),
        ({"rope_scaling": {"rope_type": "default", "factor": 2.0}}, {}, "factor"),
        ({}, {"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({}, {"quantization_config": {"quant_method": "fp8"}}, "quantized"),
    ],
)
def test_config_rejects_unsupported(
    checkpoint_config, text_override, top_override, match
):
    config = copy.deepcopy(checkpoint_config)
    config["text_config"].update(text_override)
    config.update(top_override)
    with pytest.raises(ValueError, match=match):
        _config.QianfanOCRTextConfig.from_configs(config)


def test_config_needs_text_config():
    with pytest.raises(ValueError, match="no text_config"):
        _config.QianfanOCRTextConfig.from_configs({"model_type": "qianfan_ocr"})


def test_factory_rejects_quantization_and_kv_dtype():
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _factory.QianfanOCRForConditionalGeneration
    with pytest.raises(ValueError, match="Quantization 'fp8'"):
        factory._validate_config(NeuronConfig(quantization="fp8"))
    factory._validate_config(NeuronConfig(quantization="bf16"))
    factory._validate_config(None)

    _factory.check_kv_cache_dtype("auto")
    _factory.check_kv_cache_dtype("bfloat16")
    _factory.check_kv_cache_dtype(None)
    with pytest.raises(ValueError, match="kv_cache_dtype 'fp8'"):
        _factory.check_kv_cache_dtype("fp8")


def test_tp_head_layout():
    layout = _model.tp_head_layout
    # 32 Q heads and 8 KV heads. TP 8 gives 4 Q heads and 1 KV head per rank.
    assert layout(32, 8, 8) == (4, 1, 1)
    assert layout(32, 8, 4) == (8, 2, 1)
    assert layout(32, 8, 16) == (2, 1, 2)
    with pytest.raises(ValueError, match="does not divide by the TP degree 3"):
        layout(32, 8, 3)
    with pytest.raises(ValueError, match="does not divide by the TP degree 64"):
        layout(32, 8, 64)


def test_padded_vocab_layout():
    layout = _model.padded_vocab_layout
    # 153,678 ids do not divide by 8: each rank holds 19,210 columns and the
    # last rank 2 pad columns.
    assert layout(153678, 8) == (19210, 153680)
    assert layout(153678, 1) == (153678, 153678)
    assert layout(1022, 8) == (128, 1024)


def test_prefill_chunking_rule():
    check = _factory.check_prefill_chunking
    check(2048, 2048, None)
    check(512, 2048, [512])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 2048, None)
