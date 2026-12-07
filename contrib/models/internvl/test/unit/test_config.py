# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, factory checks and pinned revision of the InternVL contrib model. CPU only.

These tests check:

1. ``InternVLTextConfig.from_configs`` reads the text decoder of the pinned
   checkpoint the same way from each config form: the ``config.json`` dict,
   its path, its directory, the ``text_config`` dict, and the
   ``transformers`` ``InternVLConfig``, which is what the model runner passes.
   The ``transformers`` form keeps the RoPE settings in ``rope_parameters``.
2. The config rejects what the model does not implement: a text decoder other
   than Qwen2, an activation other than SiLU, a sliding window, a RoPE type
   other than ``default`` or ``dynamic``, a dtype other than bfloat16, and a
   padded hidden size smaller than the hidden size.
3. ``check_tp_degree`` accepts the TP degrees that shard the decoder (1 and 2
   for InternVL3-1B) and rejects the others.
4. The factory rejects a quantization other than BF16, an
   ``encoder_neuron_config``, a chunked prefill without segmented prefill, and
   a model length beyond the range of the unscaled RoPE.
5. The tests and the README pin the same 40-character revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/internvl/test/unit -v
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
    name = "contrib_internvl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("internvl_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")
_model = _local_src.load("model")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
TextConfig = _config.InternVLTextConfig


def _fields(cfg) -> dict:
    out = dataclasses.asdict(cfg)
    out.pop("neuron_config")
    return out


def test_config_of_pinned_checkpoint():
    """Each config form gives the text decoder of InternVL3-1B."""
    from transformers import AutoConfig

    config_path = _reference.checkpoint_file("config.json")
    raw = _reference.read_config_json()
    assert raw["architectures"] == [_reference.ARCHITECTURE]
    assert raw["model_type"] == "internvl"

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
    assert cfg.model_type == "qwen2"
    assert (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers) == (
        896,
        4864,
        24,
    )
    # 896 is 7 tiles of 128. The decoder pads it to 1024 (8 tiles).
    assert cfg.hidden_size_padded == 1024
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (
        14,
        2,
        64,
    )
    assert cfg.vocab_size == text["vocab_size"] == 151674
    assert cfg.rope_theta == text["rope_theta"] == 1000000.0
    assert cfg.rms_norm_eps == text["rms_norm_eps"]
    assert cfg.rope_type == "dynamic"
    assert cfg.rope_scaling == {"factor": 2.0, "rope_type": "dynamic"}
    assert cfg.max_position_embeddings == 32768
    assert cfg.unscaled_rope_max_len == 32768
    # config.json leaves text_config.tie_word_embeddings unset (untied), while
    # the top-level transformers config reports True. The text config wins.
    assert "tie_word_embeddings" not in text
    assert cfg.tie_word_embeddings is False
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.use_sliding_window is False


@pytest.mark.parametrize(
    "hidden, padded", [(896, 1024), (1024, 1024), (1536, 1536), (2048, 2048)]
)
def test_hidden_padding(hidden, padded):
    """The padded hidden size is the next multiple of 256."""
    cfg = TextConfig(hidden_size=hidden, num_attention_heads=hidden // 64)
    assert cfg.hidden_size_padded == padded
    assert cfg.head_dim == 64


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"model_type": "qwen3"}, "Only 'qwen2' is supported"),
        ({"hidden_act": "gelu"}, "hidden_act 'gelu' is not supported"),
        ({"use_sliding_window": True}, "use_sliding_window=True"),
        (
            {"rope_scaling": {"rope_type": "linear", "factor": 2.0}},
            "RoPE type 'linear'",
        ),
        (
            {"rope_scaling": {"type": "yarn", "factor": 4.0}},
            "RoPE type 'yarn'",
        ),
        ({"torch_dtype": "float32"}, "dtype torch.float32 is not supported"),
        ({"num_key_value_heads": 3}, "not a multiple of num_key_value_heads"),
        ({"hidden_size_padded": 768}, "hidden_size_padded 768 is smaller"),
    ],
)
def test_config_rejects_unsupported(overrides, match):
    """A feature that the model does not implement fails at config time."""
    raw = _reference.read_config_json()
    raw["text_config"] = dict(raw["text_config"], **overrides)
    with pytest.raises(ValueError, match=re.escape(match)):
        TextConfig.from_configs(raw)


def test_check_tp_degree():
    """TP 1 and TP 2 shard the decoder. Other degrees are rejected."""
    cfg = TextConfig.from_configs(_reference.read_config_json())
    for tp in (1, 2):
        _model.check_tp_degree(cfg, tp)
    with pytest.raises(ValueError, match="not divisible by the TP size 4"):
        _model.check_tp_degree(cfg, 4)
    with pytest.raises(ValueError, match="not a multiple of num_key_value_heads"):
        _model.check_tp_degree(cfg, 7)
    with pytest.raises(ValueError, match="intermediate_size 4864"):
        _model.check_tp_degree(cfg, 14)
    # Head padding of an odd query head count needs one KV head on each rank:
    # 18 Q heads and 6 KV heads at TP 2 give 9 Q heads and 3 KV heads per rank.
    odd = TextConfig(num_attention_heads=18, num_key_value_heads=6, hidden_size=1152)
    with pytest.raises(ValueError, match="Head padding needs one KV head"):
        _model.check_tp_degree(odd, 2)


def test_factory_rejects_quantization():
    """A quantized NeuronConfig is not valid for the BF16 checkpoint."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    nc = NeuronConfig()
    nc.quantization = "fp8"
    with pytest.raises(ValueError, match="not supported for InternVL"):
        _factory.InternVLForConditionalGeneration._validate_config(nc)
    for ok in (None, "bf16"):
        nc.quantization = ok
        _factory.InternVLForConditionalGeneration._validate_config(nc)


def test_factory_rejects_encoder_config():
    """The folder has no vision tower, so an encoder config is an error."""
    with pytest.raises(ValueError, match="has no vision tower"):
        _factory.InternVLForConditionalGeneration.from_configs(
            _reference.read_config_json(), encoder_neuron_config=object()
        )


def test_check_prefill_chunking():
    """A chunked prefill needs segmented prefill."""
    _factory.check_prefill_chunking(2048, 2048, None)
    _factory.check_prefill_chunking(4096, 2048, None)
    _factory.check_prefill_chunking(512, 2048, [512])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        _factory.check_prefill_chunking(512, 2048, None)


def test_check_max_model_len():
    """The model length stays within the unscaled RoPE range (32768)."""
    cfg = TextConfig.from_configs(_reference.read_config_json())
    _factory.check_max_model_len(cfg, 2048)
    _factory.check_max_model_len(cfg, 32768)
    with pytest.raises(ValueError, match="longer than 32768"):
        _factory.check_max_model_len(cfg, 65536)


def test_vllm_config_checks_run_at_build(monkeypatch):
    """The factory runs the prefill and length checks on the vLLM config."""
    import vllm.config

    raw = _reference.read_config_json()
    cfg = TextConfig.from_configs(raw)

    def vllm_config(max_model_len, max_num_batched_tokens):
        return SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=max_model_len),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=max_num_batched_tokens
            ),
        )

    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config", lambda: vllm_config(2048, 1024)
    )
    with pytest.raises(ValueError, match="segmented prefill is off"):
        _factory._check_vllm_config(cfg)
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config", lambda: vllm_config(65536, 65536)
    )
    with pytest.raises(ValueError, match="longer than 32768"):
        _factory._check_vllm_config(cfg)
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config", lambda: vllm_config(2048, 2048)
    )
    _factory._check_vllm_config(cfg)


def test_pinned_revision_is_consistent():
    """The tests and the README pin the same 40-character revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    integration = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in integration
    for readme in ("README.md", "src/README.md"):
        text = (FOLDER / readme).read_text()
        assert revision in text, readme
        assert set(re.findall(r"\b[0-9a-f]{40}\b", text)) == {revision}, readme
