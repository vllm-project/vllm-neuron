# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the Fun-ASR-Nano contrib model. CPU only.

These tests check:

1. ``FunASRTextConfig.from_configs`` maps the decoder config of the pinned
   checkpoint, from each form that callers give (the ``Qwen3Config`` that vLLM
   loads, a dict and a checkpoint path), and ignores the audio encoder entry.
2. The config and the factory reject what this model does not implement:
   a model type other than ``qwen3``, a sliding window, an attention bias, an
   activation other than SiLU, a RoPE type other than ``default``, a
   quantization other than BF16, an encoder config, and a chunked prefill
   without segmented prefill.
3. The TP head layout at the tested TP 8, and the TP degrees that the model
   rejects.
4. The tests and the README pin the same checkpoint revision.

The tests read the configs of the pinned revision from
``FUN_ASR_CHECKPOINT_DIR``, or download them from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/fun_asr/test/unit -v
"""

import importlib.util
import pathlib
import re
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_fun_asr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("fun_asr_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The text decoder of Fun-ASR-Nano-2512.
EXPECTED = {
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 40960,
}


def _hf_config():
    """Return the config as vLLM loads it (a transformers ``Qwen3Config``)."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(_reference.config_dir())


def _check_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"
    assert cfg.rms_norm_eps == pytest.approx(1e-6)
    assert cfg.rope_theta == pytest.approx(1_000_000.0)
    assert cfg.rope_scaling is None
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings is True
    assert cfg.use_sliding_window is False
    assert cfg.attention_bias is False
    assert cfg.hidden_act == "silu"
    assert cfg.model_type == "qwen3"


def test_config_from_pinned_checkpoint():
    """Each config form of the pinned checkpoint gives the same text config."""
    from transformers import Qwen3Config

    from vllm_neuron.model.neuron_config import NeuronConfig

    Config = _local_src.load().FunASRTextConfig
    config_json = _reference.read_config_json()
    assert config_json["architectures"] == [_reference.ARCHITECTURE]
    assert config_json["model_type"] == "qwen3"
    # The flat config also holds the audio encoder entry, which the text
    # config does not read.
    assert "audio_encoder_conf" in config_json

    hf_config = _hf_config()
    assert isinstance(hf_config, Qwen3Config)
    assert hf_config.architectures == [_reference.ARCHITECTURE]
    neuron_config = NeuronConfig()
    sources = {
        "Qwen3Config": hf_config,
        "config.json dict": config_json,
        "checkpoint path": _reference.config_dir(),
    }
    for label, source in sources.items():
        cfg = Config.from_configs(source, neuron_config)
        _check_fields(cfg)
        assert cfg.neuron_config is neuron_config, label
        assert not hasattr(cfg, "audio_encoder_conf"), label


def _config_dict(**overrides) -> dict:
    config_json = dict(_reference.read_config_json())
    config_json.update(overrides)
    return config_json


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"model_type": "llama"}, "Only 'qwen3'"),
        ({"use_sliding_window": True}, "use_sliding_window"),
        ({"attention_bias": True}, "attention_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        (
            {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
            "RoPE type 'yarn'",
        ),
        ({"num_key_value_heads": 5}, "num_key_value_heads"),
    ],
    ids=["model_type", "sliding_window", "bias", "gelu", "yarn", "heads"],
)
def test_config_rejects_unsupported(overrides, match):
    """The text config rejects a feature that the model does not implement."""
    Config = _local_src.load().FunASRTextConfig
    with pytest.raises(ValueError, match=match):
        Config.from_configs(_config_dict(**overrides))


def test_config_reads_untied_head():
    """An untied config keeps tie_word_embeddings False (the head is read)."""
    Config = _local_src.load().FunASRTextConfig
    assert Config.from_configs(_config_dict()).tie_word_embeddings is True
    cfg = Config.from_configs(_config_dict(tie_word_embeddings=False))
    assert cfg.tie_word_embeddings is False


def test_factory_rejects_unsupported(monkeypatch):
    """The factory rejects a quantization, an encoder and an unsafe chunked prefill."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_module = _local_src.load("factory")
    Factory = factory_module.FunASRForConditionalGeneration

    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig())
    bad = NeuronConfig()
    bad.quantization = "fp8_typo"
    with pytest.raises(ValueError, match="Quantization 'fp8_typo'"):
        Factory._validate_config(bad)

    with pytest.raises(ValueError, match="encoder_neuron_config"):
        Factory.from_configs(_hf_config(), NeuronConfig(), encoder_neuron_config={})

    # Segmented prefill attends to the cached context, and a one-step prefill
    # has no earlier chunk.
    factory_module.check_prefill_chunking(1024, 8192, [1024])
    factory_module.check_prefill_chunking(2048, 2048, None)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module.check_prefill_chunking(1024, 2048, None)

    # The factory reads the token budget from the vLLM config of the process.
    import vllm.config

    class _Fake:
        def __init__(self, max_num_batched_tokens, max_model_len):
            self.scheduler_config = type(
                "S", (), {"max_num_batched_tokens": max_num_batched_tokens}
            )()
            self.model_config = type("M", (), {"max_model_len": max_model_len})()

    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config", lambda: _Fake(1024, 2048)
    )
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module._check_vllm_prefill_config(NeuronConfig())
    segmented = NeuronConfig()
    segmented.kv_segment_size_buckets = [1024]
    factory_module._check_vllm_prefill_config(segmented)


def test_tp_layout():
    """TP 8 gives 2 Q heads and 1 KV head per rank, and divides the weights."""
    model = _local_src.load("model")

    assert model.tp_head_layout(16, 8, 8) == (2, 1, 1)
    assert model.tp_head_layout(16, 8, 4) == (4, 2, 1)
    assert model.tp_head_layout(16, 8, 1) == (16, 8, 1)
    for tp in (3, 6, 12):
        with pytest.raises(ValueError, match="num_attention_heads"):
            model.tp_head_layout(16, 8, tp)
    with pytest.raises(ValueError, match="num_attention_heads"):
        model.tp_head_layout(16, 8, 32)

    assert EXPECTED["intermediate_size"] % 8 == 0
    assert EXPECTED["vocab_size"] % 8 == 0


def test_checkpoint_is_pinned_revision():
    """The integration test, the README and the helpers pin one revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)

    test_source = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_source
    assert f'MODEL_ID = "{_reference.MODEL_ID}"' in test_source
    assert f'"{_reference.CHECKPOINT_ENV}"' in test_source

    readme = (FOLDER / "README.md").read_text()
    assert f"--revision {revision}" in readme
    assert f"tree/{revision}" in readme
