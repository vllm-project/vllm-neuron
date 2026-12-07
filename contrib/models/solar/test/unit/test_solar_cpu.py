# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the Solar contrib model that need no checkpoint and no engine.

- Registration: ``plugin.register()`` maps ``SolarForCausalLM`` to the lazy
  ``solar_neuron.factory`` class, and ``pyproject.toml`` declares the entry
  point that calls it.
- Config: ``SolarConfig.from_configs`` maps the pinned ``config.json``.
- Factory: it refuses the configurations that the implementation does not
  support, and it accepts the tested one.
- Zero-padded KV groups: the head counts for each TP degree, and the QKV and
  o_proj loaders that place the real heads and fill the padded ones with zeros.
- Block skip connections, against the layer loop of the remote
  ``SolarModel.forward`` (copied below).
- The padded-vocabulary logit mask.
- The prefill KV write sends padding slots (-1) to the null block.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/solar/test/unit/test_solar_cpu.py -v
"""

import math
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from _local_src import src_module
from solar_test_utils import ARCHITECTURE, DEVICE_TP, PINNED_CONFIG, tiny_config_dict

_FOLDER = Path(__file__).resolve().parents[2]


def _fake_tp_group(world_size: int, rank: int = 0):
    return SimpleNamespace(world_size=world_size, rank_in_group=rank, device_group=None)


# =============================================================================
# Registration and config
# =============================================================================


def test_plugin_registers_lazy_factory():
    """register() maps the architecture to the lazy factory string."""
    from vllm import ModelRegistry

    plugin = src_module("plugin")
    assert plugin.ARCHITECTURE == ARCHITECTURE == PINNED_CONFIG["architectures"][0]
    assert plugin.IMPLEMENTATION == "solar_neuron.factory:SolarForCausalLM"

    with patch.object(ModelRegistry, "register_model") as register_model:
        plugin.register()
        plugin.register()
    assert register_model.call_count == 2
    register_model.assert_called_with(ARCHITECTURE, plugin.IMPLEMENTATION)


def test_pyproject_entry_point_calls_register():
    """pyproject.toml installs src/ as solar_neuron and points the plugin at register()."""
    with open(_FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    plugins = project["project"]["entry-points"]["vllm.general_plugins"]
    assert plugins == {"solar_neuron": "solar_neuron.plugin:register"}
    assert project["tool"]["setuptools"]["package-dir"] == {"solar_neuron": "src"}
    # The lazy factory string of plugin.py resolves inside that package.
    module, cls = src_module("plugin").IMPLEMENTATION.split(":")
    assert module == "solar_neuron.factory"
    assert hasattr(src_module("factory"), cls)


def test_config_maps_pinned_config():
    """SolarConfig.from_configs reads every model field of config.json."""
    cfg = src_module("config").SolarConfig.from_configs(PINNED_CONFIG)
    assert cfg.vocab_size == 32128
    assert cfg.hidden_size == 5120
    assert cfg.intermediate_size == 17920
    assert cfg.num_hidden_layers == 64
    assert cfg.num_attention_heads == 40
    assert cfg.num_key_value_heads == 10
    assert cfg.head_dim == 128
    assert cfg.max_position_embeddings == 4096
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.rope_theta == 10000.0
    assert cfg.rope_type == "default"
    assert cfg.sliding_window == 2047
    assert cfg.tie_word_embeddings is False
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.bskcn_1 == [12, 20, 32, 44]
    assert cfg.bskcn_2 == [20, 32]
    assert cfg.bskcn_3 == [16, 24, 36, 48]
    assert cfg.bskcn_4 == [28, 40]
    assert cfg.bskcn_eval_tv == 0.8


def test_config_reads_transformers5_rope_parameters():
    """A transformers 5 config keeps rope_theta under rope_parameters."""
    config_dict = dict(PINNED_CONFIG)
    config_dict.pop("rope_theta")
    config_dict.pop("rope_scaling")
    config_dict["rope_parameters"] = {"rope_type": "default", "rope_theta": 5e5}
    cfg = src_module("config").SolarConfig.from_configs(config_dict)
    assert cfg.rope_theta == 5e5
    assert cfg.rope_type == "default"
    assert cfg.rope_scaling is None

    # A default-RoPE rope_scaling with rope_theta copied in is no scaling.
    config_dict = {
        **PINNED_CONFIG,
        "rope_scaling": {"rope_type": "default", "rope_theta": 10000.0},
    }
    cfg = src_module("config").SolarConfig.from_configs(config_dict)
    assert cfg.rope_scaling is None
    assert cfg.rope_type == "default"


# =============================================================================
# Factory
# =============================================================================


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"torch_dtype": "float16"}, "supports only bfloat16"),
        ({"torch_dtype": "float32"}, "supports only bfloat16"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ({"rope_scaling": {"type": "linear", "factor": 2.0}}, "default RoPE"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"mlp_bias": True}, "mlp_bias"),
        ({"tie_word_embeddings": True}, "untied"),
        ({"hidden_size": 5000, "num_attention_heads": 40}, "multiple of 128"),
        ({"bskcn_1": [12, 64]}, "contains layer 64"),
        ({"bskcn_1": [20], "bskcn_3": [16]}, "no earlier layer"),
        ({"bskcn_2": [32], "bskcn_4": [28]}, "no earlier layer"),
        ({"bskcn_tv": [0.9, 0.8, 0.7]}, "2 values"),
    ],
)
def test_factory_rejects_unsupported_config(overrides, message):
    factory = src_module("factory").SolarForCausalLM
    config_dict = {**PINNED_CONFIG, **overrides}
    with pytest.raises(ValueError, match=message):
        factory._validate_config(config_dict, None)


@pytest.mark.parametrize(
    "neuron_overrides, message",
    [
        ({"quantization": "fp8"}, "quantization"),
        ({"attention_dp_size": 2}, "attention_dp_size"),
        ({"mlp_dp_size": 2}, "mlp_dp_size"),
        ({"embedding_dp_size": 2}, "embedding_dp_size"),
        ({"lm_head_dp_size": 2}, "lm_head_dp_size"),
        ({"fp8_packed_kv": True}, "fp8_packed_kv"),
    ],
)
def test_factory_rejects_unsupported_neuron_config(neuron_overrides, message):
    factory = src_module("factory").SolarForCausalLM
    neuron_config = SimpleNamespace(**neuron_overrides)
    with pytest.raises(ValueError, match=message):
        factory._validate_config(PINNED_CONFIG, neuron_config)


def test_factory_accepts_pinned_config():
    factory = src_module("factory").SolarForCausalLM
    factory._validate_config(PINNED_CONFIG, None)
    factory._validate_config(PINNED_CONFIG, SimpleNamespace(quantization="bf16"))


def _engine_config(
    max_model_len=2040, max_num_batched_tokens=2040, cache_dtype="auto", dcp=1
):
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )


@pytest.mark.parametrize(
    "engine_kwargs, segments, message",
    [
        ({"max_model_len": 2048, "max_num_batched_tokens": 2048}, None, "sliding"),
        ({"max_model_len": 4096, "max_num_batched_tokens": 1024}, [1024], "sliding"),
        ({"max_model_len": 2040, "max_num_batched_tokens": 1024}, None, "segmented"),
        ({"cache_dtype": "fp8"}, None, "kv_cache_dtype"),
        ({"dcp": 2}, None, "decode context parallelism"),
    ],
)
def test_factory_rejects_unsupported_engine_config(engine_kwargs, segments, message):
    factory = src_module("factory").SolarForCausalLM
    neuron_config = SimpleNamespace(kv_segment_size_buckets=segments)
    with pytest.raises(ValueError, match=message):
        factory._validate_engine_config(
            PINNED_CONFIG, neuron_config, _engine_config(**engine_kwargs)
        )


@pytest.mark.parametrize(
    "engine_kwargs, segments",
    [
        # The tested setup: one prefill step of up to the model length.
        ({"max_model_len": 2040, "max_num_batched_tokens": 2040}, None),
        # The largest model length at which the sliding window masks no key.
        ({"max_model_len": 2047, "max_num_batched_tokens": 2047}, None),
        # Chunked prefill with segmented prefill on.
        ({"max_model_len": 2040, "max_num_batched_tokens": 1024}, [1024]),
    ],
)
def test_factory_accepts_engine_config(engine_kwargs, segments):
    factory = src_module("factory").SolarForCausalLM
    neuron_config = SimpleNamespace(kv_segment_size_buckets=segments)
    factory._validate_engine_config(
        PINNED_CONFIG, neuron_config, _engine_config(**engine_kwargs)
    )
    # Outside an engine (no config), the engine checks are skipped.
    factory._validate_engine_config(PINNED_CONFIG, neuron_config, None)


# =============================================================================
# Zero-padded KV groups
# =============================================================================


@pytest.mark.parametrize(
    "tp, expected",
    [
        (1, (40, 10)),
        (2, (40, 10)),
        (4, (48, 12)),
        (5, (40, 10)),
        (8, (64, 16)),
        (10, (40, 10)),
        (16, (64, 16)),
        (20, (40, 10)),
        (32, (64, 16)),
    ],
)
def test_padded_head_counts(tp, expected):
    padded_head_counts = src_module("model").padded_head_counts
    q, kv = padded_head_counts(40, 10, tp)
    assert (q, kv) == expected
    # The group size stays 4, and the heads split over the ranks.
    assert q // kv == 4
    assert q % tp == 0
    assert kv % tp == 0 or tp % kv == 0


class _FakeSlice:
    """Minimal safetensors slice: get_shape() and 2D slicing."""

    def __init__(self, tensor):
        self._t = tensor

    def get_shape(self):
        return list(self._t.shape)

    def __getitem__(self, idx):
        return self._t[idx]


# Toy geometry with the Solar head counts: 40 query heads, 10 KV heads.
_HEADS, _KV_HEADS, _HD, _HIDDEN = 40, 10, 2, 3


def _toy_qkv():
    torch.manual_seed(42)
    q = torch.randn(_HEADS * _HD, _HIDDEN, dtype=torch.bfloat16)
    k = torch.randn(_KV_HEADS * _HD, _HIDDEN, dtype=torch.bfloat16)
    v = torch.randn(_KV_HEADS * _HD, _HIDDEN, dtype=torch.bfloat16)
    return q, k, v


@pytest.mark.parametrize("world_size", [2, 4, DEVICE_TP, 20])
def test_padded_qkv_loader_matches_head_layout(world_size):
    """Each rank gets its own query heads and the KV heads of their groups.

    The reference is the HF GQA rule: query head h reads KV head
    h // (num_heads // num_kv_heads). A padded head (h >= 40, or a KV head
    >= 10) must be zero.
    """
    model = src_module("model")
    q, k, v = _toy_qkv()
    padded_q, padded_kv = model.padded_head_counts(_HEADS, _KV_HEADS, world_size)
    q_heads = padded_q // world_size
    kv_heads = max(1, padded_kv // world_size)
    replicas = max(1, world_size // padded_kv)
    loader = model.padded_qkv_weight_loader(
        q_size=q_heads * _HD,
        kv_size=kv_heads * _HD,
        num_shards=world_size,
        num_kv_replicas=replicas,
    )
    group = _HEADS // _KV_HEADS
    slices = [_FakeSlice(q), _FakeSlice(k), _FakeSlice(v)]
    zero_q_heads = 0
    for rank in range(world_size):
        out = loader.transform(slices, rank)
        assert out.shape == (_HIDDEN, (q_heads + 2 * kv_heads) * _HD)
        assert out.dtype == torch.bfloat16
        q_out, k_out, v_out = torch.split(
            out, [q_heads * _HD, kv_heads * _HD, kv_heads * _HD], dim=1
        )
        heads = list(range(rank * q_heads, (rank + 1) * q_heads))
        for i, h in enumerate(heads):
            got = q_out[:, i * _HD : (i + 1) * _HD]
            if h < _HEADS:
                assert torch.equal(got, q[h * _HD : (h + 1) * _HD].T), (rank, h)
            else:
                assert not got.any(), (rank, h)
                zero_q_heads += 1
        # Local query head i reads local KV head i // (q_heads // kv_heads).
        # That KV head must be the HF KV head of the global query head.
        for j in range(kv_heads):
            kv_head = heads[j * (q_heads // kv_heads)] // group
            got_k = k_out[:, j * _HD : (j + 1) * _HD]
            got_v = v_out[:, j * _HD : (j + 1) * _HD]
            if kv_head < _KV_HEADS:
                ref = slice(kv_head * _HD, (kv_head + 1) * _HD)
                assert torch.equal(got_k, k[ref].T), (rank, kv_head)
                assert torch.equal(got_v, v[ref].T), (rank, kv_head)
            else:
                assert not got_k.any() and not got_v.any(), (rank, kv_head)
    assert zero_q_heads == padded_q - _HEADS


def test_tp8_layout_has_three_zero_ranks():
    """At TP 8, ranks 0-4 hold the 40 real query heads and ranks 5-7 hold zeros."""
    model = src_module("model")
    q, k, v = _toy_qkv()
    padded_q, padded_kv = model.padded_head_counts(_HEADS, _KV_HEADS, DEVICE_TP)
    loader = model.padded_qkv_weight_loader(
        q_size=padded_q // DEVICE_TP * _HD,
        kv_size=padded_kv // DEVICE_TP * _HD,
        num_shards=DEVICE_TP,
        num_kv_replicas=1,
    )
    slices = [_FakeSlice(q), _FakeSlice(k), _FakeSlice(v)]
    real = [bool(loader.transform(slices, r).any()) for r in range(DEVICE_TP)]
    assert real == [True] * 5 + [False] * 3


@pytest.mark.parametrize("world_size", [4, DEVICE_TP])
def test_padded_o_proj_loader_exact(world_size):
    """The sum over ranks of (attention shard @ o_proj shard) equals the full o_proj."""
    model = src_module("model")
    torch.manual_seed(42)
    o = torch.randn(_HIDDEN, _HEADS * _HD, dtype=torch.float32)
    attn = torch.randn(5, _HEADS * _HD, dtype=torch.float32)
    padded_q, _ = model.padded_head_counts(_HEADS, _KV_HEADS, world_size)
    shard = padded_q // world_size * _HD
    loader = model.padded_o_proj_weight_loader(shard_size=shard, num_shards=world_size)
    # A padded head gives a zero attention output, as in the model. Fill it with
    # ones here, so that a nonzero o_proj row of a padded head shows up.
    attn_padded = torch.cat(
        [attn, torch.ones(5, padded_q * _HD - attn.shape[1])], dim=1
    )
    total = torch.zeros(5, _HIDDEN)
    for rank in range(world_size):
        w = loader.transform([_FakeSlice(o)], rank)
        assert w.shape == (shard, _HIDDEN)
        total += attn_padded[:, rank * shard : (rank + 1) * shard] @ w
    torch.testing.assert_close(total, attn @ o.T, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "world_size, q_per_rank, kv_per_rank, replicas",
    [(DEVICE_TP, 8, 2, 1), (2, 20, 5, 1), (20, 2, 1, 2)],
)
def test_attention_per_rank_geometry(world_size, q_per_rank, kv_per_rank, replicas):
    """The attention parameter shapes and the KV head count of each rank."""
    model = src_module("model")
    cfg = src_module("config").SolarConfig.from_configs(PINNED_CONFIG)
    with patch.object(model, "get_tp_group", return_value=_fake_tp_group(world_size)):
        with torch.device("meta"):
            attn = model.SolarAttention(cfg, layer_idx=0)
    assert attn.num_attention_heads_per_rank == q_per_rank
    assert attn.num_key_value_heads_per_rank == kv_per_rank
    assert attn.num_kv_replicas == replicas
    assert attn.num_key_value_groups == q_per_rank // kv_per_rank
    assert tuple(attn.qkv_proj_weight.shape) == (
        5120,
        (q_per_rank + 2 * kv_per_rank) * 128,
    )
    assert tuple(attn.o_proj_weight.shape) == (q_per_rank * 128, 5120)


# =============================================================================
# Block skip connections
# =============================================================================


def _remote_bskcn_loop(hidden, layers, cfg):
    """The bskcn part of the layer loop of the remote SolarModel.forward (eval mode)."""
    bskcn_1 = None
    bskcn_2 = None
    bskcn_tv = cfg.bskcn_tv[1]
    hidden_states = hidden
    for layer_idx, decoder_layer in enumerate(layers):
        if layer_idx in cfg.bskcn_1:
            bskcn_1 = hidden_states
        if layer_idx in cfg.bskcn_2:
            bskcn_2 = hidden_states
        if layer_idx in cfg.bskcn_3:
            hidden_states = (bskcn_1 * bskcn_tv) + hidden_states * (1 - bskcn_tv)
        if layer_idx in cfg.bskcn_4:
            hidden_states = (bskcn_2 * bskcn_tv) + hidden_states * (1 - bskcn_tv)
        hidden_states = decoder_layer(hidden_states)
    return hidden_states


@pytest.mark.parametrize("config_dict", [PINNED_CONFIG, tiny_config_dict()])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_block_skip_connections_match_remote_loop(config_dict, dtype):
    model = src_module("model")
    cfg = src_module("config").SolarConfig.from_configs(config_dict)

    torch.manual_seed(42)
    # Each toy layer changes the state differently, so a wrong store or blend
    # layer gives a different result.
    weights = [torch.randn(64, dtype=dtype) for _ in range(cfg.num_hidden_layers)]
    layers = [(lambda h, w=w: torch.tanh(h * w + 0.1)) for w in weights]
    hidden = torch.randn(40, 64, dtype=dtype)

    expected = _remote_bskcn_loop(hidden, layers, cfg)

    stored = {"b1": None, "b2": None}
    actual = hidden
    for layer_idx, layer in enumerate(layers):
        actual = model.apply_block_skip_connections(layer_idx, actual, stored, cfg)
        actual = layer(actual)
    assert torch.equal(actual, expected)

    # A model without the blends gives a different result. This shows that the
    # toy layers make the check sensitive to the bskcn logic.
    plain = hidden
    for layer in layers:
        plain = layer(plain)
    assert not torch.allclose(plain, expected)


def test_block_skip_connections_blend_value():
    """Check the blends against hand-computed values (tv = 0.8)."""
    model = src_module("model")
    cfg = src_module("config").SolarConfig.from_configs(PINNED_CONFIG)
    stored = {"b1": None, "b2": None}
    h12 = torch.full((2, 3), 10.0)
    assert torch.equal(model.apply_block_skip_connections(12, h12, stored, cfg), h12)
    assert stored["b1"] is h12
    out = model.apply_block_skip_connections(16, torch.zeros(2, 3), stored, cfg)
    assert torch.allclose(out, torch.full((2, 3), 8.0))
    # Layer 20 stores the state in b1 and in b2, then layers 24 and 28 blend.
    h20 = torch.full((2, 3), 5.0)
    model.apply_block_skip_connections(20, h20, stored, cfg)
    assert stored["b1"] is h20 and stored["b2"] is h20
    out28 = model.apply_block_skip_connections(28, torch.zeros(2, 3), stored, cfg)
    assert torch.allclose(out28, torch.full((2, 3), 4.0))


# =============================================================================
# Padded vocabulary
# =============================================================================

_VOCAB = 32128
# 32128 divides by 8 (4016 columns for each rank), so the TP 8 head has no
# padding columns. TP 20 gives 1607 columns for each rank, and 12 padding
# columns on the last rank.
_PAD_TP = 20
_PAD_SHARD = math.ceil(_VOCAB / _PAD_TP)


@pytest.mark.parametrize("rank", [0, 1, _PAD_TP - 2, _PAD_TP - 1])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_mask_padded_vocab(rank, as_tensor):
    mask_padded_vocab = src_module("model").mask_padded_vocab
    torch.manual_seed(42)
    logits = torch.randn(3, _PAD_SHARD, dtype=torch.bfloat16)
    r = torch.tensor([rank], dtype=torch.int32) if as_tensor else rank
    out = mask_padded_vocab(logits, _VOCAB, _PAD_SHARD, r)

    first_pad_local = _VOCAB - rank * _PAD_SHARD
    neg = torch.finfo(torch.bfloat16).min
    for j in range(_PAD_SHARD):
        if j >= first_pad_local:
            assert torch.all(out[:, j] == neg), (rank, j)
        else:
            assert torch.equal(out[:, j], logits[:, j]), (rank, j)
    n_pad = int((out == neg).all(dim=0).sum())
    assert n_pad == (12 if rank == _PAD_TP - 1 else 0)


def test_pad_logit_mask_to_padded_width():
    lm = src_module("model").SolarForCausalLM
    fake = SimpleNamespace(vocab_size=_VOCAB, padded_vocab_size=_PAD_SHARD * _PAD_TP)
    mask = torch.ones(2, _VOCAB, dtype=torch.bool)
    padded = lm._pad_logit_mask(fake, mask)
    assert padded.shape == (2, _PAD_SHARD * _PAD_TP)
    assert padded[:, :_VOCAB].all()
    assert not padded[:, _VOCAB:].any()
    assert lm._pad_logit_mask(fake, None) is None
    # With no vocabulary padding (TP 8), the mask passes through.
    fake_tp8 = SimpleNamespace(vocab_size=_VOCAB, padded_vocab_size=_VOCAB)
    assert lm._pad_logit_mask(fake_tp8, mask) is mask


# =============================================================================
# Prefill KV write
# =============================================================================


def test_prefill_kv_write_sends_pad_slots_to_null_block():
    """A padding slot (-1) writes the null block 0, not the last block."""
    model = src_module("model")
    cfg = src_module("config").SolarConfig.from_configs(tiny_config_dict())
    with patch.object(model, "get_tp_group", return_value=_fake_tp_group(2)):
        attn = model.SolarAttention(cfg, layer_idx=0)
    nkh, hd, block_size, num_blocks = attn.num_key_value_heads_per_rank, 128, 4, 3
    assert nkh == 2
    attn.k_cache = torch.zeros(num_blocks, nkh, block_size, hd, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(num_blocks, nkh, block_size, hd, dtype=torch.bfloat16)

    # Tokens 0 and 1 go to block 1, slots 0 and 1. Token 2 is padding.
    slot_mapping = torch.tensor([4, 5, -1])
    k = torch.arange(1, 1 + nkh * 3, dtype=torch.float32).view(nkh, 3, 1)
    k = k.expand(nkh, 3, hd).to(torch.bfloat16)
    v = -k
    attn._write_paged_kv_cache(k, v, slot_mapping, block_size)

    for h in range(nkh):
        for t, (block, pos) in enumerate([(1, 0), (1, 1)]):
            assert torch.equal(attn.k_cache[block, h, pos], k[h, t])
            assert torch.equal(attn.v_cache[block, h, pos], v[h, t])
    # The last block (where -1 // block_size points) is untouched.
    assert not attn.k_cache[num_blocks - 1].any()
    assert not attn.v_cache[num_blocks - 1].any()
    # The padding token went to the null block.
    for h in range(nkh):
        assert torch.equal(attn.k_cache[0, h, 0], k[h, 2])
