# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, factory checks and pinned revision of the Ovis contrib model. CPU only.

These tests check:

1. ``OvisTextConfig.from_configs`` reads the decoder of the pinned
   checkpoint the same way from each config form: the ``config.json`` dict,
   its path, and vLLM's ``OvisConfig``, which is what the model runner passes.
2. The config rejects what the model does not implement: a decoder other than
   Qwen2, an activation other than SiLU, a RoPE type other than ``default``, a
   sliding window, a config with no decoder, and a padded hidden size smaller
   than the hidden size.
3. ``check_tp_degree`` accepts the TP degrees that divide the decoder and
   rejects the others.
4. The factory rejects a quantization other than BF16, an
   ``encoder_neuron_config``, and a chunked prefill without segmented
   prefill.
5. The tests and the README pin the same 40-character revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ovis/test/unit -v
"""

import dataclasses
import importlib.util
import os
import pathlib
import re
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
    name = "contrib_ovis_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ovis_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")

FOLDER = pathlib.Path(__file__).resolve().parents[2]


def _fields(cfg) -> dict:
    out = dataclasses.asdict(cfg)
    out.pop("neuron_config")
    return out


def test_config_of_pinned_checkpoint():
    """Each config form gives the decoder of Ovis2-1B."""
    from vllm.transformers_utils.configs.ovis import OvisConfig

    config_path = _reference.checkpoint_file("config.json")
    raw = _reference.read_config_json()
    llm = raw["llm_config"]
    assert raw["architectures"] == [_reference.ARCHITECTURE]

    from_dict = _config.OvisTextConfig.from_configs(raw)
    from_path = _config.OvisTextConfig.from_configs(config_path)
    from_vllm = _config.OvisTextConfig.from_configs(
        OvisConfig.from_pretrained(os.path.dirname(config_path))
    )
    assert _fields(from_dict) == _fields(from_path) == _fields(from_vllm)

    cfg = from_vllm
    assert cfg.model_type == llm["model_type"] == "qwen2"
    assert (cfg.hidden_size, cfg.padded_hidden_size) == (llm["hidden_size"], 1024)
    assert cfg.num_hidden_layers == llm["num_hidden_layers"] == 24
    assert (cfg.num_attention_heads, cfg.num_key_value_heads) == (14, 2)
    assert cfg.head_dim == 64
    assert cfg.intermediate_size == llm["intermediate_size"] == 4864
    assert cfg.vocab_size == llm["vocab_size"] == 151936
    assert cfg.max_position_embeddings == llm["max_position_embeddings"] == 32768
    assert cfg.rope_theta == llm["rope_theta"] == 1000000.0
    assert cfg.rms_norm_eps == llm["rms_norm_eps"]
    assert cfg.tie_word_embeddings is True
    assert cfg.use_sliding_window is False
    assert cfg.torch_dtype == torch.bfloat16


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"model_type": "gemma2"}, "decoder type 'gemma2' is not supported"),
        ({"hidden_act": "gelu"}, "Activation 'gelu' is not supported"),
        (
            {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
            "rope_scaling .* is not supported",
        ),
        (
            {"rope_parameters": {"rope_type": "linear", "factor": 2.0}},
            "rope_scaling .* is not supported",
        ),
        ({"use_sliding_window": True}, "use_sliding_window is not supported"),
        ({"padded_hidden_size": 768}, "smaller than hidden_size"),
    ],
)
def test_config_rejects_unsupported(overrides, match):
    """The config stops at construction with a clear error."""
    raw = _reference.tiny_ovis_config(**overrides)
    with pytest.raises(ValueError, match=match):
        _config.OvisTextConfig.from_configs(raw)


def test_config_accepts_default_rope_dict():
    """A ``default`` RoPE dict, as transformers 5 writes it, is plain RoPE."""
    raw = _reference.tiny_ovis_config(
        rope_scaling=None,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    raw["llm_config"].pop("rope_theta")
    cfg = _config.OvisTextConfig.from_configs(raw)
    assert cfg.rope_theta == 10000.0
    assert cfg.rope_scaling is None


def test_config_needs_a_decoder():
    raw = _reference.tiny_ovis_config()
    raw.pop("llm_config")
    with pytest.raises(ValueError, match="no text_config or llm_config"):
        _config.OvisTextConfig.from_configs(raw)


@pytest.mark.parametrize("tp", [1, 2])
def test_tp_degree_accepted(tp):
    _config.check_tp_degree(_config.OvisTextConfig(), tp)


@pytest.mark.parametrize(
    "tp, match",
    [
        (3, r"num_attention_heads \(14\)"),
        (4, r"num_attention_heads \(14\)"),
        (7, r"num_key_value_heads \(2\)"),
        (14, r"intermediate_size \(4864\)"),
    ],
)
def test_tp_degree_rejected(tp, match):
    """Ovis2-1B has 14 Q heads, 2 KV heads and an intermediate size of 4864."""
    with pytest.raises(ValueError, match=match):
        _config.check_tp_degree(_config.OvisTextConfig(), tp)


def test_factory_rejects_quantization():
    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load().Ovis
    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match="Quantization 'fp8' is not supported"):
        Factory._validate_config(NeuronConfig(quantization="fp8"))


def test_factory_rejects_encoder_config():
    """The model has no visual encoder, so an encoder config is an error."""
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

    Factory = _local_src.load().Ovis
    with pytest.raises(ValueError, match="Remove encoder_neuron_config"):
        Factory.from_configs(
            _reference.tiny_ovis_config(),
            text_neuron_config=NeuronConfig(),
            encoder_neuron_config=EncoderNeuronConfig(),
        )


def test_prefill_chunking_check():
    check = _factory.check_prefill_chunking
    check(9216, 9216, None)  # one-step prefill
    check(16384, 9216, None)
    check(1024, 9216, [1024])  # segmented prefill
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(4096, 9216, None)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 9216, [])


def test_prefill_chunking_check_reads_vllm_config(monkeypatch):
    """The factory runs the check on the vLLM config of the engine."""
    import vllm.config

    from vllm_neuron.model.neuron_config import NeuronConfig

    engine_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=9216),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
    )
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="segmented prefill is off"):
        _factory._check_vllm_prefill_config(NeuronConfig())
    _factory._check_vllm_prefill_config(NeuronConfig(kv_segment_size_buckets=[1024]))

    # Outside of an engine no vLLM config is set, and the check does not apply.
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    _factory._check_vllm_prefill_config(NeuronConfig())


def test_checkpoint_is_pinned_revision():
    """The tests and the README pin the same 40-character revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)

    test_source = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_source
    assert f'MODEL_ID = "{_reference.MODEL_ID}"' in test_source
    assert f'"{_reference.CHECKPOINT_ENV}"' in test_source

    readme = (FOLDER / "README.md").read_text()
    assert revision in readme
    other = set(re.findall(r"\b[0-9a-f]{40}\b", readme)) - {revision}
    assert not other, f"README.md names other revisions: {sorted(other)}"
