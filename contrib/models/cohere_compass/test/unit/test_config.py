# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the Cohere Compass text decoder. CPU only.

These tests check:

1. ``CohereCompassTextConfig.from_configs`` reads the ``text_config`` of the
   pinned ``config.json`` from a dict, from the file path and from the
   transformers ``CohereCompassConfig``, and all three give the same config:
   the head layout, the 21 sliding layers with RoPE and the 7 full layers
   without RoPE, the M-RoPE parameters, the logit scale and the tied LM head.
2. The config follows the HF defaults (every layer a full layer when
   ``layer_types`` is missing; the top-level ``tie_word_embeddings``), and it
   refuses a layer list of the wrong length, an unknown layer type, attention
   bias, an activation other than SiLU, a RoPE type other than default, bad
   M-RoPE sections, a layer type without a RoPE entry, a head_dim that HF
   would not use, and a dtype other than BF16.
3. The factory refuses a quantization, a quantized checkpoint, a KV cache
   dtype other than BF16 and a chunked prefill without segmented prefill, and
   it accepts the tested engine setup.
4. The attention, the MLP and the LM head refuse a TP size that does not
   divide the heads, the KV heads, the intermediate size or the vocabulary.
   At TP 8, a rank has 2 Q heads and 1 KV head.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/cohere_compass/test/unit/test_config.py -v
"""

import copy
import importlib.util
import json
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_cohere_compass_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("cohere_compass_test_utils")
config_module = _local_src.load("config")
factory_module = _local_src.load("factory")
model_module = _local_src.load("model")
CohereCompassTextConfig = config_module.CohereCompassTextConfig


class FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp(monkeypatch, world_size: int) -> None:
    monkeypatch.setattr(model_module, "get_tp_group", lambda: FakeTPGroup(world_size))


@pytest.fixture(scope="module")
def pinned():
    """config.json of the pinned revision, as a dict."""
    return utils.pinned_config()


def _config(tie_word_embeddings: bool = True, **overrides) -> dict:
    return {
        "architectures": [utils.ARCHITECTURE],
        "model_type": "cohere_compass",
        "tie_word_embeddings": tie_word_embeddings,
        "text_config": {**copy.deepcopy(utils.PINNED_TEXT_CONFIG), **overrides},
    }


def _check_pinned(cfg) -> None:
    assert cfg.hidden_size == 2048
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 8
    assert cfg.head_dim == 128
    assert cfg.intermediate_size == 6144
    assert cfg.num_hidden_layers == 28
    assert cfg.vocab_size == 262144
    assert cfg.layer_norm_eps == 1e-5
    assert cfg.logit_scale == 0.25
    assert cfg.sliding_window == 4096
    assert cfg.max_position_embeddings == 500000
    assert cfg.tie_word_embeddings is True
    assert cfg.attention_bias is False
    assert cfg.torch_dtype == torch.bfloat16
    rope = cfg.shared_rope_parameters
    assert rope["rope_type"] == "default"
    assert rope["rope_theta"] == 50000
    assert list(rope["mrope_section"]) == [24, 20, 20]
    sliding = [i for i in range(28) if cfg.is_sliding_layer(i)]
    full = [i for i in range(28) if not cfg.is_sliding_layer(i)]
    assert len(sliding) == 21
    assert full == list(range(3, 28, 4))
    # A sliding layer uses RoPE, a full layer uses none (NoPE).
    assert all(cfg.uses_rope(i) for i in sliding)
    assert not any(cfg.uses_rope(i) for i in full)


def test_text_config_from_pinned_config(pinned, tmp_path):
    """The dict, the file path and the transformers config give one config."""
    from transformers import CohereCompassConfig

    assert pinned["text_config"] == utils.PINNED_TEXT_CONFIG
    assert pinned["tie_word_embeddings"] is True
    from_dict = CohereCompassTextConfig.from_configs(pinned)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(pinned))
    from_path = CohereCompassTextConfig.from_configs(str(path))
    from_hf = CohereCompassTextConfig.from_configs(CohereCompassConfig(**pinned))
    for cfg in (from_dict, from_path, from_hf):
        _check_pinned(cfg)
    assert from_dict == from_path
    assert from_hf.layer_types == from_dict.layer_types
    assert from_hf.shared_rope_parameters == from_dict.shared_rope_parameters


def test_text_config_defaults_follow_hf():
    """The NeuronConfig is attached, and the HF defaults apply."""
    nc = NeuronConfig()
    cfg = CohereCompassTextConfig.from_configs(_config(), nc)
    assert cfg.neuron_config is nc
    # Without layer_types, HF makes every layer a full-attention layer.
    text = copy.deepcopy(utils.PINNED_TEXT_CONFIG)
    text.pop("layer_types")
    cfg = CohereCompassTextConfig.from_configs(text)
    assert cfg.layer_types == ["full_attention"] * 28
    assert not any(cfg.is_sliding_layer(i) or cfg.uses_rope(i) for i in range(28))
    # The top-level tie_word_embeddings of the multimodal config decides, and
    # it defaults to False as in HF.
    cfg = CohereCompassTextConfig.from_configs(_config(tie_word_embeddings=False))
    assert cfg.tie_word_embeddings is False
    no_tie = _config()
    no_tie.pop("tie_word_embeddings")
    assert CohereCompassTextConfig.from_configs(no_tie).tie_word_embeddings is False
    # Without a sliding window a sliding_attention layer keeps its RoPE.
    cfg = CohereCompassTextConfig.from_configs(_config(sliding_window=None))
    assert not cfg.is_sliding_layer(0) and cfg.uses_rope(0)


_FLAT_ROPE = {"rope_type": "default", "rope_theta": 50000.0}


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"layer_types": ["sliding_attention"] * 27}, "27 entries"),
        (
            {"layer_types": ["chunked_attention"] + ["full_attention"] * 27},
            "not supported",
        ),
        ({"attention_bias": True}, "attention_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        (
            {
                "rope_parameters": {
                    "sliding_attention": {"rope_type": "yarn", "rope_theta": 5e4},
                    "full_attention": None,
                }
            },
            "rope_type",
        ),
        (
            {
                "rope_parameters": {
                    "sliding_attention": {**_FLAT_ROPE, "mrope_section": [24, 24, 24]},
                    "full_attention": None,
                }
            },
            "mrope_section",
        ),
        ({"rope_parameters": _FLAT_ROPE}, "no entry for the layer types"),
        ({"head_dim": 64}, "head_dim"),
        ({"dtype": "float16"}, "bfloat16 only"),
    ],
)
def test_text_config_rejects_unsupported(overrides, message):
    with pytest.raises(ValueError, match=message):
        CohereCompassTextConfig.from_configs(_config(**overrides))


@pytest.mark.parametrize(
    "neuron_config, hf_extra, message",
    [
        (NeuronConfig(quantization="fp8"), {}, "Quantization 'fp8'"),
        (NeuronConfig(), {"quantization_config": {"quant_method": "fp8"}}, "BF16"),
    ],
)
def test_factory_rejects_quantization(neuron_config, hf_extra, message):
    factory = _local_src.load().CohereCompassForConditionalGeneration
    with pytest.raises(ValueError, match=message):
        factory.from_configs({**_config(), **hf_extra}, neuron_config)


def _engine(cache_dtype="auto", max_num_batched_tokens=8192, neuron_config=None):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        model_config=SimpleNamespace(max_model_len=8192),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        additional_config={"neuron_config": neuron_config or {}},
    )


def test_engine_checks():
    """The KV cache dtype and the prefill chunking checks of the factory."""
    check = factory_module.check_engine_config
    # The tested setup: one-step prefill of up to 8192 tokens, BF16 KV cache.
    check(_engine())
    check(_engine(cache_dtype="bfloat16"))
    check(None)
    with pytest.raises(ValueError, match="kv_cache_dtype='fp8'"):
        check(_engine(cache_dtype="fp8"))
    # A smaller token budget turns segmented prefill on by default.
    check(_engine(max_num_batched_tokens=1024))
    check(
        _engine(
            max_num_batched_tokens=1024,
            neuron_config={"kv_segment_size_buckets": [1024]},
        )
    )
    # Without segmented prefill, a prompt must prefill in one step.
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module.check_prefill_chunking(1024, 8192, False)
    factory_module.check_prefill_chunking(8192, 8192, False)


def test_factory_builds_text_model(monkeypatch):
    """The factory builds the text decoder from the runner's two config forms."""
    _patch_tp(monkeypatch, 8)
    factory = _local_src.load().CohereCompassForConditionalGeneration
    with torch.device("meta"):
        model = factory.from_configs(
            _config(),
            text_neuron_config=NeuronConfig(),
            encoder_neuron_config=object(),
        )
        assert isinstance(model, model_module.CohereCompassTextForCausalLM)
        model = factory.from_configs(_config(), NeuronConfig(quantization="bf16"))
    assert len(model.language_model.layers) == 28
    assert not hasattr(model, "visual")
    assert model.logit_scale == 0.25
    attn = model.language_model.layers[0].self_attn
    assert attn.num_attention_heads_per_rank == 2
    assert attn.num_key_value_heads_per_rank == 1
    assert attn.num_kv_replicas == 1
    assert attn.sliding_window == 4096 and attn.use_rope
    full = model.language_model.layers[3].self_attn
    assert full.sliding_window is None and not full.use_rope
    assert tuple(attn.qkv_proj_weight.shape) == (2048, 2 * 128 + 2 * 128)
    assert tuple(attn.o_proj_weight.shape) == (256, 2048)
    mlp = model.language_model.layers[0].mlp
    assert tuple(mlp.gate_proj_weight.shape) == (2048, 768)
    assert tuple(mlp.down_proj_weight.shape) == (768, 2048)
    spec = model.get_kv_spec()
    assert len(spec.layers) == 28
    assert [layer.sliding_window_size for layer in spec.layers[:4]] == [
        4096,
        4096,
        4096,
        None,
    ]
    assert {layer.num_kv_heads for layer in spec.layers} == {1}
    assert {layer.head_size for layer in spec.layers} == {128}


@pytest.mark.parametrize("tp", [3, 6, 32])
def test_attention_rejects_tp(monkeypatch, tp):
    _patch_tp(monkeypatch, tp)
    cfg = CohereCompassTextConfig.from_configs(_config())
    with torch.device("meta"), pytest.raises(ValueError, match="num_attention_heads"):
        model_module.CohereCompassAttention(cfg, layer_idx=0)


def test_kv_head_layout_checks(monkeypatch):
    """TP sizes that neither divide nor are a multiple of the KV heads fail."""
    cfg = CohereCompassTextConfig.from_configs(
        _config(num_attention_heads=24, hidden_size=3072, head_dim=128)
    )
    _patch_tp(monkeypatch, 12)
    with torch.device("meta"), pytest.raises(ValueError, match="multiple of"):
        model_module.CohereCompassAttention(cfg, layer_idx=0)
    cfg = CohereCompassTextConfig.from_configs(
        _config(num_attention_heads=24, hidden_size=3072, num_key_value_heads=6)
    )
    _patch_tp(monkeypatch, 4)
    with torch.device("meta"), pytest.raises(ValueError, match="num_key_value_heads"):
        model_module.CohereCompassAttention(cfg, layer_idx=0)
    # TP 4: 4 Q heads and 2 KV heads per rank. TP 2: 8 Q heads and 4 KV heads.
    cfg = CohereCompassTextConfig.from_configs(_config())
    for tp, layout in ((4, (4, 2)), (2, (8, 4))):
        _patch_tp(monkeypatch, tp)
        with torch.device("meta"):
            attn = model_module.CohereCompassAttention(cfg, layer_idx=0)
        assert (
            attn.num_attention_heads_per_rank,
            attn.num_key_value_heads_per_rank,
        ) == layout


def test_mlp_and_vocab_tp_checks(monkeypatch):
    cfg = CohereCompassTextConfig.from_configs(_config(intermediate_size=6143))
    _patch_tp(monkeypatch, 8)
    with torch.device("meta"), pytest.raises(ValueError, match="intermediate_size"):
        model_module.CohereCompassMLP(cfg)
    cfg = CohereCompassTextConfig.from_configs(
        _config(vocab_size=262145, num_hidden_layers=4, layer_types=None)
    )
    with torch.device("meta"), pytest.raises(ValueError, match="vocab_size"):
        model_module.CohereCompassTextForCausalLM(cfg)
