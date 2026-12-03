# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config parsing and the configs that the model rejects. CPU only.

These tests check:

1. ``Mistral3TextConfig.from_configs`` maps the ``text_config`` of the pinned
   ``config.json`` (as a dict and as the transformers ``Mistral3Config``),
   including the explicit ``head_dim`` of 128 and ``rope_theta`` 1e9.
2. The config rejects the text features that the decoder does not implement.
3. The factory rejects the Neuron options and the engine settings that the
   model does not implement, including every setting under which a prompt
   would not prefill in one step.
4. The head split at the tested TP 16 and the KV replication rule.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/mistral3/test/unit -v
"""

import copy
import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_mistral3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("mistral3_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")
_text_model = _local_src.load("text_model")


def _with(**changes) -> dict:
    """Return the pinned config with ``text_config`` or top-level changes.

    A key ``text__<name>`` changes ``text_config[<name>]``.
    """
    config = copy.deepcopy(_reference.PINNED_CONFIG)
    for key, value in changes.items():
        if key.startswith("text__"):
            config["text_config"][key[len("text__") :]] = value
        else:
            config[key] = value
    return config


def test_pinned_config_maps_to_text_config():
    """The pinned text_config maps to the fields that the decoder reads."""
    nc = NeuronConfig()
    cfg = _config.Mistral3TextConfig.from_configs(_reference.PINNED_CONFIG, nc)
    text = _reference.PINNED_CONFIG["text_config"]
    assert cfg.vocab_size == text["vocab_size"] == 131072
    assert cfg.hidden_size == 5120
    assert cfg.intermediate_size == 32768
    assert cfg.num_hidden_layers == 40
    assert (cfg.num_attention_heads, cfg.num_key_value_heads) == (32, 8)
    # head_dim is explicit and not hidden_size / num_attention_heads (160).
    assert cfg.head_dim == 128
    assert cfg.hidden_size // cfg.num_attention_heads == 160
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.rope_parameters == {"rope_theta": 1e9, "rope_type": "default"}
    assert cfg.max_position_embeddings == 131072
    assert cfg.tie_word_embeddings is False
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.neuron_config is nc


def test_transformers_config_gives_the_same_fields():
    """The transformers ``Mistral3Config`` gives the same text config as the dict."""
    hf = _reference.hf_config(_reference.PINNED_CONFIG)
    # transformers 5 folds rope_theta into rope_parameters, and the top-level
    # config sets tie_word_embeddings, while the text config does not tie.
    assert hf.text_config.rope_parameters["rope_theta"] == 1e9
    from_hf = _config.Mistral3TextConfig.from_configs(hf)
    from_dict = _config.Mistral3TextConfig.from_configs(_reference.PINNED_CONFIG)
    assert from_hf == from_dict


@pytest.mark.parametrize(
    "changes",
    [
        {"text__sliding_window": 4096},
        {"text__rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
        {"text__hidden_act": "gelu"},
        {"text__tie_word_embeddings": True},
        {"text__attention_bias": True},
        {"text__num_key_value_heads": 7},
        {"quantization_config": {"quant_method": "fp8"}},
    ],
    ids=[
        "sliding_window",
        "rope_yarn",
        "gelu",
        "tied_embeddings",
        "attention_bias",
        "kv_heads",
        "quantized",
    ],
)
def test_config_rejects_unsupported_text_features(changes):
    """Each text feature that the decoder does not implement raises."""
    with pytest.raises(ValueError):
        _config.Mistral3TextConfig.from_configs(_with(**changes))


def test_config_requires_text_config():
    config = {k: v for k, v in _reference.PINNED_CONFIG.items() if k != "text_config"}
    with pytest.raises(ValueError, match="text_config"):
        _config.Mistral3TextConfig.from_configs(config)


@pytest.mark.parametrize(
    "neuron_config",
    [
        NeuronConfig(quantization="fp8"),
        NeuronConfig(attention_dp_size=2),
        NeuronConfig(mlp_dp_size=2),
        NeuronConfig(embedding_dp_size=2),
        NeuronConfig(lm_head_dp_size=2),
        NeuronConfig(fp8_packed_kv=True),
        NeuronConfig(gk_decode=True),
    ],
    ids=[
        "fp8",
        "attention_dp",
        "mlp_dp",
        "embedding_dp",
        "lm_head_dp",
        "fp8_packed_kv",
        "gk_decode",
    ],
)
def test_factory_rejects_unsupported_neuron_config(neuron_config):
    """Each Neuron option that the model does not implement raises."""
    with pytest.raises(ValueError):
        _factory.check_neuron_config(neuron_config)


def test_factory_accepts_bf16_neuron_config():
    _factory.check_neuron_config(NeuronConfig())
    _factory.check_neuron_config(NeuronConfig(quantization="bf16"))
    _factory.check_neuron_config(None)


def test_prefill_must_fit_one_step():
    """Segmented prefill, chunked prefill and prefix caching are rejected."""
    check = _factory.check_prefill_in_one_step
    check(2048, 2048, None, False)
    check(4096, 2048, [], False)
    with pytest.raises(ValueError, match="Segmented prefill"):
        check(2048, 2048, [512], False)
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        check(1024, 2048, None, False)
    with pytest.raises(ValueError, match="Prefix caching"):
        check(2048, 2048, None, True)


def test_engine_config_checks():
    """The engine checks read the vLLM config and skip outside an engine."""

    def engine(**overrides):
        base = {
            "cache_config": SimpleNamespace(
                cache_dtype="auto", enable_prefix_caching=False
            ),
            "speculative_config": None,
            "lora_config": None,
            "parallel_config": SimpleNamespace(decode_context_parallel_size=1),
            "model_config": SimpleNamespace(max_model_len=2048),
            "scheduler_config": SimpleNamespace(max_num_batched_tokens=2048),
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    check = _factory.check_engine_config
    check(None, None)
    check(engine(), NeuronConfig())
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        check(
            engine(
                cache_config=SimpleNamespace(
                    cache_dtype="fp8_e4m3", enable_prefix_caching=False
                )
            ),
            NeuronConfig(),
        )
    with pytest.raises(ValueError, match="Prefix caching"):
        check(
            engine(
                cache_config=SimpleNamespace(
                    cache_dtype="auto", enable_prefix_caching=True
                )
            ),
            NeuronConfig(),
        )
    with pytest.raises(ValueError, match="Speculative"):
        check(engine(speculative_config=object()), NeuronConfig())
    with pytest.raises(ValueError, match="LoRA"):
        check(engine(lora_config=object()), NeuronConfig())
    with pytest.raises(ValueError, match="Decode context"):
        check(
            engine(parallel_config=SimpleNamespace(decode_context_parallel_size=2)),
            NeuronConfig(),
        )
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        check(
            engine(scheduler_config=SimpleNamespace(max_num_batched_tokens=1024)),
            NeuronConfig(),
        )
    with pytest.raises(ValueError, match="Segmented prefill"):
        check(engine(), NeuronConfig(kv_segment_size_buckets=[512]))


def test_head_split_at_tp16():
    """32 Q heads and 8 KV heads at TP 16: 2 Q heads and 1 KV head per rank."""
    text = _reference.PINNED_CONFIG["text_config"]
    tp = 16
    assert text["num_attention_heads"] % tp == 0
    assert text["num_attention_heads"] // tp == 2
    assert _text_model.tp_kv_layout(text["num_key_value_heads"], tp) == (1, 2)
    assert text["intermediate_size"] % tp == 0
    assert text["vocab_size"] % tp == 0
    assert _text_model.tp_kv_layout(8, 8) == (1, 1)
    assert _text_model.tp_kv_layout(8, 2) == (4, 1)
    with pytest.raises(ValueError):
        _text_model.tp_kv_layout(8, 12)
    with pytest.raises(ValueError):
        _text_model.tp_kv_layout(8, 3)
