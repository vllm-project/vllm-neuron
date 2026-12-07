# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the Fun-Audio-Chat contrib model. CPU only.

These tests check:

1. ``FunAudioChatTextConfig.from_configs`` maps the ``text_config`` of the
   pinned checkpoint, from each form that callers give (the
   ``FunAudioChatConfig`` that vLLM loads, a dict and a checkpoint path), and
   ignores the ``audio_config``.
2. The config and the factory reject what this model does not implement: a
   config without ``text_config``, a text model type other than ``qwen3``, a
   sliding window, an attention bias, an activation other than SiLU, a RoPE
   type other than ``default``, a quantization other than BF16, an FP8 KV
   cache, an encoder config, and a chunked prefill without segmented prefill.
3. The TP head layout at the tested TP 8, and the TP degrees that the model
   rejects.
4. The tests and the README pin the same checkpoint revision, and the README
   states the token counts of the integration test prompts.

The tests read the configs and the tokenizer of the pinned revision from
``FUNAUDIOCHAT_CHECKPOINT_PATH``, or download them (no weights) from the
HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/funaudiochat/test/unit -v
"""

import ast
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
    name = "contrib_funaudiochat_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("funaudiochat_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The text decoder of Fun-Audio-Chat-8B.
EXPECTED = {
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 262144,
}


def _hf_config():
    """Return the config as vLLM loads it (vLLM's ``FunAudioChatConfig``)."""
    from vllm.transformers_utils.configs.funaudiochat import FunAudioChatConfig

    return FunAudioChatConfig(**_reference.read_config_json())


def _check_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"
    assert cfg.rms_norm_eps == pytest.approx(1e-6)
    assert cfg.rope_theta == pytest.approx(5_000_000.0)
    assert cfg.rope_scaling is None
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings is False
    assert cfg.use_sliding_window is False
    assert cfg.attention_bias is False
    assert cfg.hidden_act == "silu"
    assert cfg.model_type == "qwen3"


def test_config_from_pinned_checkpoint():
    """Each config form of the pinned checkpoint gives the same text config."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Config = _local_src.load().FunAudioChatTextConfig
    config_json = _reference.read_config_json()
    assert config_json["architectures"] == [_reference.ARCHITECTURE]
    assert config_json["model_type"] == "funaudiochat"
    assert config_json["text_config"]["model_type"] == "qwen3"
    # The text_config of the checkpoint does not set tie_word_embeddings.
    assert "tie_word_embeddings" not in config_json["text_config"]
    assert "audio_config" in config_json

    hf_config = _hf_config()
    assert type(hf_config).__name__ == "FunAudioChatConfig"
    # transformers 5 keeps the RoPE theta of this form in rope_parameters.
    assert hf_config.text_config.rope_parameters["rope_theta"] == 5000000
    neuron_config = NeuronConfig()
    sources = {
        "FunAudioChatConfig": hf_config,
        "config.json dict": config_json,
        "checkpoint path": _reference.config_dir(),
    }
    for label, source in sources.items():
        cfg = Config.from_configs(source, neuron_config)
        _check_fields(cfg)
        assert cfg.neuron_config is neuron_config, label


def _config_dict(**text_overrides) -> dict:
    config_json = dict(_reference.read_config_json())
    config_json["text_config"] = dict(config_json["text_config"], **text_overrides)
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
    Config = _local_src.load().FunAudioChatTextConfig
    with pytest.raises(ValueError, match=match):
        Config.from_configs(_config_dict(**overrides))


def test_config_needs_text_config():
    """A config without text_config is rejected, and audio_config is not read."""
    Config = _local_src.load().FunAudioChatTextConfig
    config_json = dict(_reference.read_config_json())
    config_json.pop("text_config")
    with pytest.raises(ValueError, match="no text_config"):
        Config.from_configs(config_json)

    # The audio_config does not change the text config.
    without_audio = dict(_reference.read_config_json())
    without_audio.pop("audio_config")
    assert Config.from_configs(without_audio) == Config.from_configs(
        _reference.read_config_json()
    )


def test_config_reads_tied_head():
    """tie_word_embeddings is False by default, and a tied config keeps True."""
    Config = _local_src.load().FunAudioChatTextConfig
    assert Config.from_configs(_config_dict()).tie_word_embeddings is False
    cfg = Config.from_configs(_config_dict(tie_word_embeddings=True))
    assert cfg.tie_word_embeddings is True


def test_factory_rejects_unsupported(monkeypatch):
    """The factory rejects a quantization, an FP8 KV cache, an encoder and an unsafe chunked prefill."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_module = _local_src.load("factory")
    Factory = factory_module.FunAudioChatForConditionalGeneration

    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig())
    bad = NeuronConfig()
    bad.quantization = "fp8_typo"
    with pytest.raises(ValueError, match="Quantization 'fp8_typo'"):
        Factory._validate_config(bad)

    with pytest.raises(ValueError, match="encoder_neuron_config"):
        Factory.from_configs(_hf_config(), NeuronConfig(), encoder_neuron_config={})

    factory_module.check_kv_cache_dtype("auto")
    factory_module.check_kv_cache_dtype(None)
    with pytest.raises(ValueError, match="no KV cache scales"):
        factory_module.check_kv_cache_dtype("fp8_e4m3")

    # Segmented prefill attends to the cached context, and a one-step prefill
    # has no earlier chunk.
    factory_module.check_prefill_chunking(1024, 8192, [1024])
    factory_module.check_prefill_chunking(2048, 2048, None)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module.check_prefill_chunking(1024, 2048, None)

    # The factory reads the KV cache dtype and the token budget from the vLLM
    # config of the process.
    import vllm.config

    class _Fake:
        def __init__(self, max_num_batched_tokens, max_model_len, cache_dtype):
            self.scheduler_config = type(
                "S", (), {"max_num_batched_tokens": max_num_batched_tokens}
            )()
            self.model_config = type("M", (), {"max_model_len": max_model_len})()
            self.cache_config = type("C", (), {"cache_dtype": cache_dtype})()

    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config", lambda: _Fake(1024, 2048, "auto")
    )
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module._check_vllm_config(NeuronConfig())
    segmented = NeuronConfig()
    segmented.kv_segment_size_buckets = [1024]
    factory_module._check_vllm_config(segmented)

    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config", lambda: _Fake(2048, 2048, "fp8")
    )
    with pytest.raises(ValueError, match="no KV cache scales"):
        factory_module._check_vllm_config(NeuronConfig())


def test_tp_layout():
    """TP 8 gives 4 Q heads and 1 KV head per rank, and divides the weights."""
    model = _local_src.load("model")

    assert model.tp_head_layout(32, 8, 8) == (4, 1, 1)
    assert model.tp_head_layout(32, 8, 4) == (8, 2, 1)
    assert model.tp_head_layout(32, 8, 16) == (2, 1, 2)
    assert model.tp_head_layout(32, 8, 1) == (32, 8, 1)
    for tp in (3, 6, 12):
        with pytest.raises(ValueError, match="num_attention_heads"):
            model.tp_head_layout(32, 8, tp)
    with pytest.raises(ValueError, match="num_attention_heads"):
        model.tp_head_layout(32, 8, 64)

    assert EXPECTED["intermediate_size"] % 8 == 0
    assert EXPECTED["vocab_size"] % 8 == 0


def _integration_prompts() -> list[str]:
    """Return ``PROMPTS`` of the integration test, read from its source."""
    source = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PROMPTS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("The integration test has no PROMPTS list.")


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


def test_prompt_token_counts():
    """The README gives the token counts of the integration test prompts."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(_reference.config_dir())
    counts = [len(tokenizer(p)["input_ids"]) for p in _integration_prompts()]
    # The tokenizer adds no BOS token.
    assert counts == [6, 11]
    # Compare with the line breaks of the README folded to spaces.
    readme = " ".join((FOLDER / "README.md").read_text().split())
    assert "two short prompts (6 and 11 tokens)" in readme
