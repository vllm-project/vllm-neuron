# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, factory checks, head layout and RoPE of the MiniCPM-V text decoder.

CPU only. The tests read ``config.json`` and ``model.safetensors.index.json``
of the pinned revision from ``MINICPMV_CHECKPOINT_DIR``, or download them
from the Hub (no weights). No code of the checkpoint runs: the HF config
object of the tests is the transformers ``LlamaConfig``, the base class of
the checkpoint's ``MiniCPMVConfig``, built from the same ``config.json``.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/minicpmv/test/unit -v
"""

import copy
import importlib.util
import math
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
    name = "contrib_minicpmv_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("minicpmv_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
# TP degree of the integration test.
DEVICE_TP = 4


@pytest.fixture(scope="module")
def config_json() -> dict:
    return _reference.read_config_json()


def _text_config(config_source, **kwargs):
    return _local_src.load("config").MiniCPMVTextConfig.from_configs(
        copy.deepcopy(config_source)
        if isinstance(config_source, dict)
        else config_source,
        **kwargs,
    )


def _llama_config_object(config_json: dict):
    """The HF config object as transformers 5 builds the checkpoint's config.

    ``MiniCPMVConfig`` is a ``LlamaConfig`` subclass, so its RoPE settings
    and its Llama fields are those of ``LlamaConfig`` on the same dict; the
    other fields become attributes.
    """
    from transformers import LlamaConfig

    data = copy.deepcopy(config_json)
    for key in ("auto_map", "model_type", "transformers_version"):
        data.pop(key, None)
    return LlamaConfig(**data)


# =============================================================================
# Config of the pinned checkpoint
# =============================================================================


def _assert_minicpmv4_text_config(config) -> None:
    assert config.vocab_size == 73448
    assert config.hidden_size == 2560
    assert config.intermediate_size == 10240
    assert config.num_hidden_layers == 32
    assert config.num_attention_heads == 32
    assert config.num_key_value_heads == 2
    assert config.head_dim == 128
    assert config.max_position_embeddings == 32768
    assert config.rms_norm_eps == 1e-6
    assert config.rope_theta == 10000.0
    assert config.hidden_act == "silu"
    assert config.attention_bias is False and config.mlp_bias is False
    assert config.tie_word_embeddings is False
    assert float(config.version) == 4.0
    assert config.torch_dtype == torch.bfloat16
    # LongRoPE with factor 1.0, equal short and long factors and an original
    # length above max_position_embeddings.
    assert config.rope_type == "longrope"
    assert len(config.rope_short_factor) == 64
    assert config.rope_scaling["original_max_position_embeddings"] == 32786
    assert config.rope_attention_factor == 1.0
    assert config.rope_exact_positions is None


def test_config_from_config_json(config_json):
    """The text config of the pinned config.json dict."""
    _assert_minicpmv4_text_config(_text_config(config_json))
    assert config_json["architectures"] == [_reference.ARCHITECTURE]


def test_config_from_hf_config_object(config_json):
    """The text config of the HF config object (transformers 5 rope_parameters)."""
    hf_config = _llama_config_object(config_json)
    # transformers 5 keeps the RoPE settings in rope_parameters.
    assert hf_config.rope_parameters["rope_type"] == "longrope"
    config = _text_config(hf_config)
    _assert_minicpmv4_text_config(config)
    assert config.rope_short_factor == [
        float(x) for x in config_json["rope_scaling"]["short_factor"]
    ]


def test_config_from_path(tmp_path, config_json):
    """The text config of a checkpoint directory and of a config.json path."""
    import json

    (tmp_path / "config.json").write_text(json.dumps(config_json))
    _assert_minicpmv4_text_config(_text_config(str(tmp_path)))
    _assert_minicpmv4_text_config(_text_config(str(tmp_path / "config.json")))


@pytest.mark.parametrize(
    "update, message",
    [
        ({"version": 2.6}, "version 2.6"),
        ({"version": 4.5}, "version 4.5"),
        ({"version": None}, "version None"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "yarn"),
    ],
)
def test_config_refuses(config_json, update, message):
    """The config refuses other MiniCPM-V versions and other RoPE types."""
    data = copy.deepcopy(config_json)
    data.update(update)
    with pytest.raises(ValueError, match=re.escape(message)):
        _text_config(data)


def test_config_refuses_missing_version(config_json):
    """A config without a version (an older MiniCPM-V checkpoint) is refused."""
    data = copy.deepcopy(config_json)
    del data["version"]
    with pytest.raises(ValueError, match="version None"):
        _text_config(data)


@pytest.mark.parametrize(
    "rope_update, message",
    [
        ({"short_factor": [1.0] * 32}, "short_factor has 32 entries"),
        ({"long_factor": None}, "long_factor has None entries"),
        ({"original_max_position_embeddings": None}, "original_max_position"),
    ],
)
def test_config_refuses_longrope_settings(config_json, rope_update, message):
    data = copy.deepcopy(config_json)
    data["rope_scaling"] = {**data["rope_scaling"], **rope_update}
    with pytest.raises(ValueError, match=message):
        _text_config(data)


def test_rope_limits(config_json):
    """The LongRoPE attention factor and exact length follow the HF rules."""
    data = copy.deepcopy(config_json)
    short = data["rope_scaling"]["short_factor"]
    data["rope_scaling"] = {
        **data["rope_scaling"],
        "long_factor": [2.0 * x for x in short],
        "factor": 4.0,
    }
    config = _text_config(data)
    assert config.rope_exact_positions == 32786
    assert config.rope_attention_factor == pytest.approx(
        math.sqrt(1 + math.log(4.0) / math.log(32786))
    )
    # An explicit attention factor wins.
    data["rope_scaling"]["attention_factor"] = 0.5
    assert _text_config(data).rope_attention_factor == 0.5
    # Without a factor, the ratio max_position_embeddings / original applies
    # (32768 / 32786 <= 1, so 1.0).
    del data["rope_scaling"]["factor"]
    del data["rope_scaling"]["attention_factor"]
    assert _text_config(data).rope_attention_factor == 1.0


# =============================================================================
# Factory checks
# =============================================================================


def _factory():
    return _local_src.load().MiniCPMV


@pytest.mark.parametrize(
    "update, message",
    [
        ({"attention_bias": True}, "attention_bias=True"),
        ({"mlp_bias": True}, "mlp_bias=True"),
        ({"tie_word_embeddings": True}, "untied LM head"),
        ({"hidden_act": "gelu"}, "hidden_act='silu'"),
        ({"torch_dtype": "float32"}, "only bfloat16"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized checkpoints"),
        ({"version": 2.6}, "version 2.6"),
    ],
)
def test_factory_refuses_unsupported_config(config_json, update, message):
    from vllm_neuron.model.neuron_config import NeuronConfig

    data = copy.deepcopy(config_json)
    data.update(update)
    with pytest.raises(ValueError, match=re.escape(message)):
        _factory()._validate_config(data, NeuronConfig())


@pytest.mark.parametrize(
    "neuron_update, message",
    [
        ({"quantization": "fp8"}, "quantization 'fp8'"),
        ({"attention_dp_size": 2}, "attention_dp_size=2"),
        ({"fp8_packed_kv": True}, "fp8_packed_kv"),
    ],
)
def test_factory_refuses_neuron_config(config_json, neuron_update, message):
    neuron_config = SimpleNamespace(
        quantization=None, fp8_packed_kv=False, kv_segment_size_buckets=None
    )
    for key, value in neuron_update.items():
        setattr(neuron_config, key, value)
    with pytest.raises(ValueError, match=re.escape(message)):
        _factory()._validate_config(copy.deepcopy(config_json), neuron_config)


def _engine(max_model_len=2048, max_num_batched_tokens=2048, cache_dtype="auto", dcp=1):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
    )


def test_factory_accepts_the_tested_engine_config(config_json):
    """The integration test setup: 2048-token model length, one-step prefill."""
    _factory()._validate_engine_config(copy.deepcopy(config_json), None, _engine())
    # No engine (a unit test that builds the model directly).
    _factory()._validate_engine_config(copy.deepcopy(config_json), None, None)


@pytest.mark.parametrize(
    "engine_kwargs, message",
    [
        ({"cache_dtype": "fp8"}, "kv_cache_dtype='fp8'"),
        ({"dcp": 2}, "decode_context_parallel_size=2"),
        ({"max_num_batched_tokens": 1024}, "needs segmented prefill"),
    ],
)
def test_factory_checks_engine_config(config_json, engine_kwargs, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        _factory()._validate_engine_config(
            copy.deepcopy(config_json), None, _engine(**engine_kwargs)
        )


def test_factory_accepts_chunked_prefill_with_segments(config_json):
    neuron_config = SimpleNamespace(kv_segment_size_buckets=[512])
    _factory()._validate_engine_config(
        copy.deepcopy(config_json),
        neuron_config,
        _engine(max_model_len=4096, max_num_batched_tokens=1024),
    )


def test_model_length_limit_follows_the_long_factors(config_json):
    """Different long factors limit the model length to the original length."""
    data = copy.deepcopy(config_json)
    short = data["rope_scaling"]["short_factor"]
    data["rope_scaling"] = {
        **data["rope_scaling"],
        "long_factor": [2.0 * x for x in short],
    }
    factory = _factory()
    factory._validate_engine_config(data, None, _engine(32786, 32786))
    with pytest.raises(ValueError, match="up to 32786 positions"):
        factory._validate_engine_config(data, None, _engine(32787, 32787))
    # The pinned checkpoint has equal factors: no limit from the RoPE tables.
    factory._validate_engine_config(
        copy.deepcopy(config_json), None, _engine(32768, 32768)
    )


def test_from_configs_ignores_the_encoder_config(config_json, monkeypatch):
    """The runner passes text_neuron_config and encoder_neuron_config."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _factory()
    seen = {}

    def fake_select(cls, hf_config, neuron_config):
        seen["neuron_config"] = neuron_config
        return "model"

    monkeypatch.setattr(factory, "_select_implementation", classmethod(fake_select))
    text = NeuronConfig()
    out = factory.from_configs(
        hf_config=config_json, text_neuron_config=text, encoder_neuron_config=object()
    )
    assert out == "model" and seen["neuron_config"] is text
    assert factory.from_configs(config_json, text) == "model"


# =============================================================================
# Head layout and TP shapes
# =============================================================================


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp_group(monkeypatch, world_size: int) -> None:
    monkeypatch.setattr(
        _local_src.load("model"), "get_tp_group", lambda: _FakeTPGroup(world_size)
    )


@pytest.mark.parametrize(
    "tp_size, expected",
    [(1, (32, 2, 1)), (2, (16, 1, 1)), (4, (8, 1, 2)), (8, (4, 1, 4))],
)
def test_attention_head_split(tp_size, expected):
    """32 Q heads and 2 KV heads: (Q heads per rank, KV heads per rank, replicas)."""
    assert _local_src.load("model").attention_head_split(32, 2, tp_size) == expected


@pytest.mark.parametrize("tp_size", [3, 64])
def test_attention_head_split_refused(tp_size):
    with pytest.raises(ValueError, match="num_attention_heads"):
        _local_src.load("model").attention_head_split(32, 2, tp_size)


@pytest.mark.parametrize("tp_size", [2, DEVICE_TP, 8])
def test_tp_shapes(monkeypatch, config_json, tp_size):
    """The per-rank weight shapes of the model at TP 2, 4 and 8."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    _patch_tp_group(monkeypatch, tp_size)
    config = _text_config(config_json, neuron_config=NeuronConfig())
    with torch.device("meta"):
        model = _local_src.load("model").MiniCPMVTextForCausalLM(config)
    attn = model.model.layers[0].self_attn
    q_heads = 32 // tp_size
    assert attn.num_attention_heads_per_rank == q_heads
    assert attn.num_key_value_heads_per_rank == 1
    assert attn.num_kv_replicas == tp_size // 2
    assert attn.qkv_proj_weight.shape == (2560, (q_heads + 2) * 128)
    assert attn.o_proj_weight.shape == (q_heads * 128, 2560)
    mlp = model.model.layers[0].mlp
    assert mlp.gate_proj_weight.shape == (2560, 10240 // tp_size)
    assert mlp.down_proj_weight.shape == (10240 // tp_size, 2560)
    assert len(model.model.layers) == 32
    # The RoPE frequencies are a CPU buffer, not a parameter to load.
    rotary = model.model.rotary_emb
    assert rotary.inv_freq.device.type == "cpu"
    assert "model.rotary_emb.inv_freq" not in dict(model.named_parameters())


def test_vocab_not_divisible_refused(monkeypatch, config_json):
    _patch_tp_group(monkeypatch, DEVICE_TP)
    data = copy.deepcopy(config_json)
    data["vocab_size"] = 73448 + 2  # not a multiple of 4
    config = _text_config(data)
    with pytest.raises(ValueError, match="vocab_size"):
        with torch.device("meta"):
            _local_src.load("model").MiniCPMVTextForCausalLM(config)


# =============================================================================
# RoPE against the transformers Llama rotary embedding
# =============================================================================


def _hf_rotary(config_dict: dict, positions: torch.Tensor):
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    hf = LlamaRotaryEmbedding(_reference.hf_text_config(config_dict))
    x = torch.zeros(1, positions.numel(), 8, dtype=torch.float32)
    cos, sin = hf(x, positions[None])
    return cos[0], sin[0]


def _our_rotary(config_dict: dict, positions: torch.Tensor):
    rotary = _local_src.load("model").MiniCPMVTextRotaryEmbedding(
        _text_config(config_dict)
    )
    return rotary(positions, device=torch.device("cpu"), dtype=torch.float32)


@pytest.mark.parametrize(
    "positions",
    [torch.arange(0, 4096), torch.arange(32640, 32768)],
    ids=["first_4096", "last_128"],
)
def test_rope_matches_hf(config_json, positions):
    """The cos/sin tables equal the HF LongRoPE tables, and differ from plain RoPE."""
    cos, sin = _our_rotary(config_json, positions)
    hf_cos, hf_sin = _hf_rotary(config_json, positions)
    torch.testing.assert_close(cos, hf_cos, rtol=0, atol=1e-6)
    torch.testing.assert_close(sin, hf_sin, rtol=0, atol=1e-6)

    default = copy.deepcopy(config_json)
    default.pop("rope_scaling")
    plain_cos, _ = _our_rotary(default, positions)
    hf_plain_cos, _ = _hf_rotary(default, positions)
    torch.testing.assert_close(plain_cos, hf_plain_cos, rtol=0, atol=1e-6)
    assert (cos - plain_cos).abs().max() > 0.1


def test_rope_attention_factor_matches_hf(config_json):
    """With factor 4, both sides scale cos and sin by the same attention factor."""
    data = copy.deepcopy(config_json)
    data["rope_scaling"] = {**data["rope_scaling"], "factor": 4.0}
    positions = torch.arange(0, 1024)
    cos, sin = _our_rotary(data, positions)
    hf_cos, hf_sin = _hf_rotary(data, positions)
    torch.testing.assert_close(cos, hf_cos, rtol=0, atol=1e-6)
    torch.testing.assert_close(sin, hf_sin, rtol=0, atol=1e-6)
    assert cos.abs().max() > 1.0


# =============================================================================
# Pinned revision
# =============================================================================


def test_checkpoint_is_pinned_revision():
    """The README, the tests and the helper pin one 40-hex revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    assert _reference.MODEL_ID == "openbmb/MiniCPM-V-4"
    for path in (
        FOLDER / "README.md",
        FOLDER / "test" / "integration" / "test_model.py",
    ):
        text = path.read_text()
        assert revision in text, f"{path.name} does not pin {revision}"
        found = set(re.findall(r"\b[0-9a-f]{40}\b", text))
        assert found == {revision}, f"{path.name} names other revisions: {found}"
