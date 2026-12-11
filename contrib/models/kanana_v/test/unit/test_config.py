# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, factory and TP checks of the Kanana-1.5-V text decoder. CPU only.

The tests read the ``config.json`` of the pinned checkpoint (the local
snapshot of ``KANANA_V_CHECKPOINT_DIR``, or the one file from the HuggingFace
Hub) and check that:

1. Each form of the config (the top-level dict, the file, its directory, the
   text dict, and the ``transformers`` config of the registered class) gives
   the text decoder of kanana-1.5-v-3b-instruct.
2. The config rejects the text decoder features that the model does not
   implement (another activation, scaled RoPE, projection bias, a non-BF16
   dtype, a head count that the KV heads do not divide).
3. ``check_tp_degree`` accepts TP 1, 2, 4, 8 and 16 and rejects the others,
   and ``padded_vocab_size`` pads the 128,259-token vocabulary.
4. The factory rejects a quantization, the data-parallel options, the packed
   FP8 KV cache, structured outputs, a chunked prefill without segments, an
   FP8 KV cache and decode context parallelism, and it does not use an encoder
   config.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/kanana_v/test/unit -v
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
    name = "contrib_kanana_v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("kanana_v_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")
_model = _local_src.load("model")

TextConfig = _config.KananaVTextConfig
Factory = _factory.KananaVForConditionalGeneration


def _fields(cfg) -> dict:
    out = dataclasses.asdict(cfg)
    out.pop("neuron_config")
    return out


def test_config_of_pinned_checkpoint():
    """Each config form gives the text decoder of the 3B checkpoint."""
    from transformers import AutoConfig

    config_path = _reference.checkpoint_file("config.json")
    raw = _reference.read_config_json()
    assert raw["architectures"] == [_reference.ARCHITECTURE]
    assert raw["model_type"] == _reference.MODEL_TYPE
    assert raw["text_config"]["architectures"] == ["LlamaForCausalLM"]

    _reference.register_config_class()
    from_dict = TextConfig.from_configs(raw)
    forms = [
        TextConfig.from_configs(config_path),
        TextConfig.from_configs(os.path.dirname(config_path)),
        TextConfig.from_configs(raw["text_config"]),
        TextConfig.from_configs(
            AutoConfig.from_pretrained(os.path.dirname(config_path))
        ),
    ]
    for cfg in forms:
        assert _fields(cfg) == _fields(from_dict)

    cfg = from_dict
    text = raw["text_config"]
    assert (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers) == (
        2048,
        9216,
        32,
    )
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (
        32,
        8,
        128,
    )
    assert cfg.vocab_size == text["vocab_size"] == 128259
    assert cfg.rope_theta == text["rope_theta"] == 8000000.0
    assert cfg.rope_type == "default"
    assert cfg.rms_norm_eps == text["rms_norm_eps"] == 1e-5
    assert cfg.max_position_embeddings == text["max_position_embeddings"] == 32768
    assert cfg.tie_word_embeddings is False
    assert (cfg.attention_bias, cfg.mlp_bias) == (False, False)
    assert cfg.hidden_act == "silu"
    assert cfg.torch_dtype == torch.bfloat16


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"hidden_act": "gelu"}, "hidden_act 'gelu' is not supported"),
        (
            {"rope_scaling": {"rope_type": "llama3", "factor": 8.0}},
            "RoPE type 'llama3'",
        ),
        (
            {"rope_scaling": {"type": "linear", "factor": 2.0}},
            "RoPE type 'linear'",
        ),
        ({"attention_bias": True}, "attention_bias=True is not supported"),
        ({"mlp_bias": True}, "mlp_bias=True is not supported"),
        ({"torch_dtype": "float32"}, "dtype torch.float32 is not supported"),
        ({"num_key_value_heads": 7}, "not a multiple of num_key_value_heads"),
    ],
)
def test_config_rejects_unsupported(overrides, match):
    """A feature that the model does not implement fails at config time."""
    raw = _reference.read_config_json()
    raw["text_config"] = dict(raw["text_config"], **overrides)
    with pytest.raises(ValueError, match=re.escape(match)):
        TextConfig.from_configs(raw)


def test_check_tp_degree():
    """TP 1, 2, 4, 8 and 16 shard the decoder. Other degrees are rejected."""
    cfg = TextConfig.from_configs(_reference.read_config_json())
    for tp in (1, 2, 4, 8, 16):
        _model.check_tp_degree(cfg, tp)
    with pytest.raises(ValueError, match="not divisible by the TP size 3"):
        _model.check_tp_degree(cfg, 3)
    with pytest.raises(ValueError, match="not divisible by the TP size 12"):
        _model.check_tp_degree(cfg, 12)
    # 24 Q heads divide by 12, but 12 is not a multiple of the 8 KV heads.
    odd_kv = TextConfig(num_attention_heads=24, num_key_value_heads=8)
    with pytest.raises(ValueError, match="not a multiple of num_key_value_heads"):
        _model.check_tp_degree(odd_kv, 12)
    # 6 KV heads at TP 4.
    six_kv = TextConfig(num_attention_heads=24, num_key_value_heads=6)
    with pytest.raises(ValueError, match="num_key_value_heads 6 is not divisible"):
        _model.check_tp_degree(six_kv, 4)
    odd_mlp = TextConfig(intermediate_size=9218)
    with pytest.raises(ValueError, match="intermediate_size 9218 is not divisible"):
        _model.check_tp_degree(odd_mlp, 4)


def test_padded_vocab_size():
    """The vocabulary pads to a multiple of the TP size, by less than one row per rank."""
    vocab = TextConfig.from_configs(_reference.read_config_json()).vocab_size
    expected = {1: 128259, 2: 128260, 4: 128260, 8: 128264, 16: 128272}
    for tp, padded in expected.items():
        assert _model.padded_vocab_size(vocab, tp) == padded
        assert padded % tp == 0 and 0 <= padded - vocab < tp


def test_factory_rejects_unsupported_neuron_config():
    """Quantization, data parallelism, packed FP8 KV and structured outputs fail."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    for ok in (None, "bf16"):
        nc = NeuronConfig()
        nc.quantization = ok
        Factory._validate_config(nc)
    Factory._validate_config(None)

    nc = NeuronConfig()
    nc.quantization = "fp8"
    with pytest.raises(ValueError, match="Quantization 'fp8' is not supported"):
        Factory._validate_config(nc)
    for name in (
        "attention_dp_size",
        "mlp_dp_size",
        "embedding_dp_size",
        "lm_head_dp_size",
    ):
        nc = NeuronConfig()
        setattr(nc, name, 2)
        with pytest.raises(ValueError, match=f"{name} 2 is not supported"):
            Factory._validate_config(nc)
    nc = NeuronConfig()
    nc.fp8_packed_kv = True
    with pytest.raises(ValueError, match="fp8_packed_kv is not supported"):
        Factory._validate_config(nc)
    nc = NeuronConfig()
    nc.enable_structured_outputs = True
    with pytest.raises(ValueError, match="Structured outputs are not supported"):
        Factory._validate_config(nc)


def test_factory_does_not_use_an_encoder_config(monkeypatch):
    """from_configs builds the text decoder from text_neuron_config only."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    seen = []
    monkeypatch.setattr(
        Factory,
        "_select_implementation",
        classmethod(lambda cls, hf, nc: seen.append((hf, nc)) or "model"),
    )
    raw = _reference.read_config_json()
    text_nc = NeuronConfig()
    assert (
        Factory.from_configs(
            raw, text_neuron_config=text_nc, encoder_neuron_config=object()
        )
        == "model"
    )
    assert seen == [(raw, text_nc)]
    nc = NeuronConfig()
    Factory.from_configs(raw, nc)
    assert seen[-1] == (raw, nc)


def test_check_prefill_chunking():
    """A chunked prefill needs segmented prefill."""
    _factory.check_prefill_chunking(2048, 2048, None)
    _factory.check_prefill_chunking(4096, 2048, None)
    _factory.check_prefill_chunking(512, 2048, [512])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        _factory.check_prefill_chunking(512, 2048, None)


def test_check_kv_cache_dtype_and_dcp():
    """Only a BF16 KV cache and no decode context parallelism are accepted."""
    for ok in ("auto", "bfloat16"):
        _factory.check_kv_cache_dtype(ok)
    for bad in ("fp8", "fp8_e4m3"):
        with pytest.raises(ValueError, match=f"KV cache dtype '{bad}'"):
            _factory.check_kv_cache_dtype(bad)
    _factory.check_decode_context_parallel(1)
    with pytest.raises(ValueError, match="decode_context_parallel_size 2"):
        _factory.check_decode_context_parallel(2)


def test_vllm_config_checks_run_at_build(monkeypatch):
    """The factory runs the prefill, KV dtype and DCP checks on the vLLM config."""
    import vllm.config

    cfg = TextConfig.from_configs(_reference.read_config_json())

    def vllm_config(max_num_batched_tokens=2048, cache_dtype="auto", dcp=1):
        return SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=2048),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=max_num_batched_tokens
            ),
            cache_config=SimpleNamespace(cache_dtype=cache_dtype),
            parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        )

    cases = [
        (vllm_config(max_num_batched_tokens=1024), "segmented prefill is off"),
        (vllm_config(cache_dtype="fp8"), "KV cache dtype 'fp8'"),
        (vllm_config(dcp=2), "decode_context_parallel_size 2"),
    ]
    for config, match in cases:
        monkeypatch.setattr(
            vllm.config, "get_current_vllm_config_or_none", lambda c=config: c
        )
        with pytest.raises(ValueError, match=re.escape(match)):
            _factory._check_vllm_config(cfg)
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: vllm_config()
    )
    _factory._check_vllm_config(cfg)
    # Outside of a vLLM engine the checks do not apply.
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    _factory._check_vllm_config(cfg)
