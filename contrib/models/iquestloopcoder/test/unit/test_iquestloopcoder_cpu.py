# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""IQuest Loop Coder CPU tests: registration, config, factory and components.

These tests run in CPU mode (``VLLM_NEURON_CPU_MODE=1``) and need no Neuron
device and no weights.

Coverage:
  - The registration contract: the checkpoint's architecture string, the
    factory that ``src/`` exports, vLLM's model protocol, the plugin entry
    point, and the vLLM model resolution of the pinned config to this factory
    (vLLM ships its own class for the architecture, which the registration
    replaces).
  - The config parse from the remote config class, the raw dictionary and the
    ``config.json`` path; the checkpoint keys that ``load_weights`` maps.
  - The factory: the rejected model options, the rejected neuron_config
    options, and the rejected engine settings (chunked prefill and prefix
    caching).
  - The padded head layout: TP 8 gives 6 query heads per rank (5 real heads
    and 1 pad head) and one KV head; the TP degrees that do not divide the KV
    heads are rejected; the padded weight loaders give per-rank attention
    whose sum is the full attention.
  - The loop-1 window: the prefill bounds, the prefill attention calls and
    the three decode attention calls against the reference attention.
  - The prefill KV write with padding slots (``-1``), and the FP32 sum of
    the TP reductions.
  - The integration test: its pinned revision, its constants, its prompts
    against the tokenizer (the long prompt crosses the 64-token window) and
    its full-vocabulary ``generate_fn`` with a fake ``LLM``.

The tests that read the checkpoint metadata download ``config.json``, the
weight index, the tokenizer and the remote code of the pinned revision (about
1.5 MB) unless ``IQUESTLOOPCODER_CHECKPOINT_PATH`` is set.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/iquestloopcoder/test/unit/test_iquestloopcoder_cpu.py -v
"""

import os
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import loopcoder_reference as ref
from _local_src import src_module, src_package
from iquestloopcoder_test_utils import (
    ARCHITECTURE,
    HEAD_DIM,
    HF_REVISION,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    LOOP_WINDOW,
    NUM_CHECKPOINT_KEYS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    NUM_Q_HEADS,
    VOCAB_SIZE,
    FakeSafeSlice,
    integration_test_module,
    load_tokenizer,
    metadata_path,
    read_raw_config,
    read_weight_map,
)

_FOLDER = Path(__file__).resolve().parents[2]


def _remote_hf_config():
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(metadata_path(), trust_remote_code=True)


# =============================================================================
# Registration and vLLM model resolution
# =============================================================================


def test_registration_contract(monkeypatch):
    """The checkpoint's architecture must resolve to this folder's factory.

    A contrib model is not in the plugin's registry. The user registers the
    factory under the checkpoint's architecture string, either from a script
    or through the ``vllm.general_plugins`` entry point in ``src/plugin.py``.
    """
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    assert read_raw_config(metadata_path())["architectures"] == [ARCHITECTURE]

    factory_cls = getattr(src_package(), ARCHITECTURE)
    assert factory_cls is src_module("factory").IQuestLoopCoderForCausalLM
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)

    # pyproject.toml installs src/ as iquestloopcoder_neuron and names
    # plugin.register as a vllm.general_plugins entry point.
    with open(_FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    assert project["project"]["entry-points"]["vllm.general_plugins"] == {
        "iquestloopcoder_neuron": "iquestloopcoder_neuron.plugin:register"
    }
    assert project["tool"]["setuptools"]["package-dir"] == {
        "iquestloopcoder_neuron": "src"
    }

    # The entry point registers the installed package name for the same
    # architecture string, in the lazy string form.
    calls = []

    class _FakeRegistry:
        @staticmethod
        def register_model(arch, target):
            calls.append((arch, target))

    import vllm

    monkeypatch.setattr(vllm, "ModelRegistry", _FakeRegistry)
    plugin = src_module("plugin")
    plugin.register()
    assert calls == [
        (ARCHITECTURE, "iquestloopcoder_neuron.factory:IQuestLoopCoderForCausalLM")
    ]
    assert plugin.ARCHITECTURE == ARCHITECTURE


def test_vllm_resolves_the_neuron_factory():
    """vLLM resolves the pinned config to this factory after registration.

    vLLM ships its own ``IQuestLoopCoderForCausalLM``. The registration
    replaces it.
    """
    from vllm import ModelRegistry
    from vllm.config import ModelConfig

    factory_cls = getattr(src_package(), ARCHITECTURE)
    ModelRegistry.register_model(ARCHITECTURE, factory_cls)
    model_config = ModelConfig(
        model=metadata_path(), trust_remote_code=True, dtype="bfloat16"
    )
    assert model_config.architecture == ARCHITECTURE
    assert not model_config.using_transformers_backend()
    model_cls, arch = ModelRegistry.resolve_model_cls(
        model_config.architecture, model_config=model_config
    )
    assert arch == ARCHITECTURE
    assert model_cls is factory_cls
    assert model_config.max_model_len == 131072
    assert model_config.get_vocab_size() == VOCAB_SIZE


# =============================================================================
# Config and checkpoint keys
# =============================================================================


def _check_geometry(config, raw: dict) -> None:
    assert config.vocab_size == VOCAB_SIZE
    assert config.hidden_size == HIDDEN_SIZE
    assert config.intermediate_size == INTERMEDIATE_SIZE
    assert config.num_hidden_layers == NUM_LAYERS
    assert config.num_attention_heads == NUM_Q_HEADS
    assert config.num_key_value_heads == NUM_KV_HEADS
    assert config.head_dim == HEAD_DIM
    assert config.max_position_embeddings == raw["max_position_embeddings"]
    assert config.rms_norm_eps == raw["rms_norm_eps"]
    assert config.rope_theta == float(raw["rope_theta"])
    assert config.rope_scaling is None
    assert config.loop_num == 2
    assert config.loop_window_size == LOOP_WINDOW
    assert config.tie_word_embeddings is False
    assert config.torch_dtype == torch.bfloat16


def test_config_from_checkpoint():
    """The config reads the 40B geometry from each form of the checkpoint config."""
    config_cls = src_module("config").IQuestLoopCoderConfig
    checkpoint = metadata_path()
    raw = read_raw_config(checkpoint)
    for source in (
        _remote_hf_config(),
        raw,
        os.path.join(checkpoint, "config.json"),
    ):
        _check_geometry(config_cls.from_configs(source, None), raw)


def test_checkpoint_mappings_cover_every_key():
    """``load_weights`` maps every checkpoint key, and only checkpoint keys."""
    model_cls = src_module("model").IQuestLoopCoderForCausalLM
    mappings = model_cls.checkpoint_mappings(NUM_LAYERS)
    mapped = set()
    for keys in mappings.values():
        mapped.update(keys if isinstance(keys, list) else [keys])
    weight_map = read_weight_map(metadata_path())
    assert len(weight_map) == NUM_CHECKPOINT_KEYS
    assert mapped == set(weight_map)


# =============================================================================
# Factory checks
# =============================================================================


def _valid_hf_config(**overrides) -> SimpleNamespace:
    raw = read_raw_config(metadata_path())
    raw["torch_dtype"] = torch.bfloat16
    raw.update(overrides)
    return SimpleNamespace(**raw)


_BAD_MODEL_OVERRIDES = [
    ({"torch_dtype": torch.float16}, "bfloat16 only"),
    ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
    ({"loop_num": 3}, "loop_num=2 only"),
    ({"attention_bias": True}, "attention_bias"),
    ({"mlp_bias": True}, "mlp_bias"),
    ({"tie_word_embeddings": True}, "tie_word_embeddings"),
    ({"hidden_act": "gelu"}, "hidden_act"),
    ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "default RoPE only"),
    (
        {"rope_parameters": {"rope_type": "llama3", "rope_theta": 5e5}},
        "default RoPE only",
    ),
]


@pytest.mark.parametrize("override, message", _BAD_MODEL_OVERRIDES)
def test_factory_rejects_unsupported_config(override, message):
    """The factory stops at construction for an option the model does not implement."""
    factory_cls = src_module("factory").IQuestLoopCoderForCausalLM
    factory_cls._validate_config(_valid_hf_config(), None)
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(_valid_hf_config(**override), None)


@pytest.mark.parametrize(
    "rope",
    [None, {"rope_type": "default", "rope_theta": 500000.0}, {"type": "default"}],
)
def test_factory_accepts_default_rope(rope):
    """A ``default`` RoPE dictionary does not scale RoPE, so the factory accepts it."""
    factory_cls = src_module("factory").IQuestLoopCoderForCausalLM
    factory_cls._validate_config(
        _valid_hf_config(rope_scaling=rope, rope_parameters=rope), None
    )


_BAD_NEURON_OVERRIDES = [
    ({"decode_context_length_buckets": [1024]}, "decode_context_length_buckets"),
    ({"kv_segment_size_buckets": [512]}, "segmented prefill"),
    ({"attention_dp_size": 2}, "attention_dp_size"),
    ({"ep_degree": 2}, "ep_degree"),
]


@pytest.mark.parametrize("override, message", _BAD_NEURON_OVERRIDES)
def test_factory_rejects_unsupported_neuron_config(override, message):
    """The factory rejects the neuron_config options the model does not implement."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_cls = src_module("factory").IQuestLoopCoderForCausalLM
    neuron_config = NeuronConfig()
    factory_cls._validate_config(_valid_hf_config(), neuron_config)
    for key, value in override.items():
        setattr(neuron_config, key, value)
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(_valid_hf_config(), neuron_config)


def test_factory_refuses_chunked_prefill_and_prefix_caching():
    """A prefill step attends to its own tokens only, so the factory refuses
    the engine settings that would give it a cached context."""
    factory_cls = src_module("factory").IQuestLoopCoderForCausalLM
    factory_cls._validate_prefill_config(2048, 2048, False)
    factory_cls._validate_prefill_config(4096, 2048, False)
    with pytest.raises(ValueError, match="chunked prefill"):
        factory_cls._validate_prefill_config(1024, 2048, False)
    with pytest.raises(ValueError, match="prefix caching"):
        factory_cls._validate_prefill_config(2048, 2048, True)

    # The engine-config entry point reads the same three settings.
    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=2048),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )
    with pytest.raises(ValueError, match="chunked prefill"):
        factory_cls._validate_engine_config(None, engine)
    engine.scheduler_config.max_num_batched_tokens = 2048
    engine.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="prefix caching"):
        factory_cls._validate_engine_config(None, engine)
    engine.cache_config.enable_prefix_caching = False
    factory_cls._validate_engine_config(None, engine)
    # Outside an engine (no vLLM config) there is nothing to check.
    factory_cls._validate_engine_config(None, None)


# =============================================================================
# Padded head layout and weight loaders
# =============================================================================


def _expected_tp8_heads(rank: int) -> list[int | None]:
    # One KV group per rank: its 5 real query heads, then 1 pad head.
    return [5 * rank + j for j in range(5)] + [None]


def test_padded_head_layout_tp8():
    """TP 8: 1 KV head and 6 query heads per rank (5 real heads, 1 pad head)."""
    model = src_module("model")
    assert model.padded_head_layout(NUM_Q_HEADS, NUM_KV_HEADS, 8) == (1, 6, 6)
    seen = []
    for rank in range(8):
        sources = model.rank_head_sources(rank, NUM_Q_HEADS, NUM_KV_HEADS, 8)
        assert sources == _expected_tp8_heads(rank)
        seen += [h for h in sources if h is not None]
    assert sorted(seen) == list(range(NUM_Q_HEADS))


@pytest.mark.parametrize("world_size", [1, 2, 4, 12])
def test_padded_head_layout_rejects_tp_without_one_kv_head_per_rank(world_size):
    """The model needs a TP degree that is a multiple of the 8 KV heads."""
    model = src_module("model")
    with pytest.raises(ValueError, match="multiple of the KV head count"):
        model.padded_head_layout(NUM_Q_HEADS, NUM_KV_HEADS, world_size)


def test_tp8_sharded_attention_equals_full_attention():
    """The sum of the per-rank padded attention outputs equals the full output.

    The test uses small synthetic weights in float64 with the 40/8 head
    layout. It checks that the pad heads give no contribution, and that each
    rank pairs its query heads with the right KV head, gate rows and O-proj
    rows.
    """
    model = src_module("model")
    world_size, group = 8, NUM_Q_HEADS // NUM_KV_HEADS
    torch.manual_seed(42)
    d, h, t = 8, 32, 6
    dt = torch.float64
    wq = torch.randn(NUM_Q_HEADS * d, h, dtype=dt)
    wk = torch.randn(NUM_KV_HEADS * d, h, dtype=dt)
    wv = torch.randn(NUM_KV_HEADS * d, h, dtype=dt)
    wo = torch.randn(h, NUM_Q_HEADS * d, dtype=dt)
    gw = torch.randn(NUM_Q_HEADS, d, dtype=dt)
    gb = torch.randn(NUM_Q_HEADS, dtype=dt)
    x = torch.randn(t, h, dtype=dt)
    causal = torch.ones(t, t, dtype=torch.bool).tril()

    def attention(q, k, v):  # q [N, T, D], k/v [N, T, D]
        s = (q @ k.transpose(1, 2)) / d**0.5
        s = s.masked_fill(~causal, float("-inf"))
        return torch.softmax(s, dim=-1) @ v

    def full_output():
        q = (x @ wq.T).view(t, NUM_Q_HEADS, d).transpose(0, 1)
        k = (x @ wk.T).view(t, NUM_KV_HEADS, d).transpose(0, 1)
        v = (x @ wv.T).view(t, NUM_KV_HEADS, d).transpose(0, 1)
        k = k.repeat_interleave(group, dim=0)
        v = v.repeat_interleave(group, dim=0)
        g = torch.sigmoid(torch.einsum("htd,hd->ht", q, gw) + gb[:, None])[..., None]
        a = attention(q, k, v) * g
        return a.transpose(0, 1).reshape(t, -1) @ wo.T

    args = (NUM_Q_HEADS, NUM_KV_HEADS)
    qkv_loader = model.padded_qkv_weight_loader(*args, d, world_size, True)
    q_loader = model.padded_qkv_weight_loader(*args, d, world_size, False)
    o_loader = model.padded_o_proj_weight_loader(*args, d, world_size)
    g_loader = model.padded_gate_loader(*args, world_size)
    hpr = 6

    total = torch.zeros(t, h, dtype=dt)
    for rank in range(world_size):
        w_qkv = qkv_loader.load([FakeSafeSlice(w) for w in (wq, wk, wv)], rank)
        w_q = q_loader.load([FakeSafeSlice(wq)], rank)
        w_o = o_loader.load([FakeSafeSlice(wo)], rank)
        g_w = g_loader.load([FakeSafeSlice(gw)], rank)
        g_b = g_loader.load([FakeSafeSlice(gb)], rank)
        assert w_qkv.shape == (h, (hpr + 2) * d)
        assert w_o.shape == (hpr * d, h)
        assert g_w.shape == (hpr, d) and g_b.shape == (hpr,)
        torch.testing.assert_close(w_qkv[:, : hpr * d], w_q, rtol=0, atol=0)
        # The K/V columns are the KV head of this rank.
        torch.testing.assert_close(
            w_qkv[:, hpr * d : (hpr + 1) * d], wk[rank * d : (rank + 1) * d].T
        )
        torch.testing.assert_close(
            w_qkv[:, (hpr + 1) * d :], wv[rank * d : (rank + 1) * d].T
        )

        qkv = x @ w_qkv
        q = qkv[:, : hpr * d].view(t, hpr, d).transpose(0, 1)
        k = qkv[:, hpr * d : (hpr + 1) * d].view(t, 1, d).transpose(0, 1)
        v = qkv[:, (hpr + 1) * d :].view(t, 1, d).transpose(0, 1)
        g = torch.sigmoid(torch.einsum("htd,hd->ht", q, g_w) + g_b[:, None])[..., None]
        a = attention(q, k.expand(hpr, -1, -1), v.expand(hpr, -1, -1)) * g
        total += a.transpose(0, 1).reshape(t, -1) @ w_o

        for j, head in enumerate(_expected_tp8_heads(rank)):
            if head is None:
                assert torch.count_nonzero(w_q[:, j * d : (j + 1) * d]) == 0
                assert torch.count_nonzero(w_o[j * d : (j + 1) * d]) == 0
                assert torch.count_nonzero(g_w[j]) == 0
                assert torch.count_nonzero(g_b[j]) == 0
    torch.testing.assert_close(total, full_output(), rtol=1e-10, atol=1e-10)


# =============================================================================
# Loop-1 window: prefill bounds and the attention calls
# =============================================================================


@pytest.mark.parametrize("tokens", [1, 10, 63, 64, 65, 200, 1024])
def test_prefill_local_bounds_match_window(tokens):
    """Query row t of the loop-1 prefill sees the keys in ``[t - 63, t]``."""
    model_cls = src_module("model").IQuestLoopCoderModel
    lower, upper = model_cls._prefill_local_bounds(
        SimpleNamespace(window=LOOP_WINDOW), tokens, "cpu"
    )
    assert lower.shape == upper.shape == (1, tokens, 1)
    assert lower.dtype == upper.dtype == torch.int32
    k = torch.arange(tokens)[None, :]
    allowed = (k >= lower[0]) & (k < upper[0])
    expected = ref.window_mask(torch.arange(tokens), tokens, LOOP_WINDOW)
    assert torch.equal(allowed, expected)


@pytest.mark.parametrize("tokens", [64, 200])
def test_prefill_attention_calls_match_reference(tokens):
    """The prefill attention calls of the model match the reference attention."""
    import vllm_neuron.functional as NF

    model_cls = src_module("model").IQuestLoopCoderModel
    torch.manual_seed(42)
    heads, dim = 4, 16
    scale = dim**-0.5
    q = torch.randn(heads, tokens, dim)
    k = torch.randn(1, tokens, dim)
    v = torch.randn(1, tokens, dim)
    k_rep = k.expand(heads, -1, -1).contiguous()
    v_rep = v.expand(heads, -1, -1).contiguous()
    positions = torch.arange(tokens)

    # Loop 0 and the loop-1 global attention: causal.
    out = NF.flash_attention(
        q.transpose(1, 2),
        k_rep.transpose(1, 2),
        v_rep,
        scale=scale,
        tp_q=False,
        tp_out=True,
    )
    expected = ref.attend(q, k, v, ref.global_mask(positions, tokens), scale)
    torch.testing.assert_close(out, expected.transpose(1, 2), rtol=1e-5, atol=1e-5)

    # Loop-1 local attention: the bounds give the sliding window.
    lower, upper = model_cls._prefill_local_bounds(
        SimpleNamespace(window=LOOP_WINDOW), tokens, "cpu"
    )
    out = NF.flash_attention(
        q,
        k_rep,
        v_rep,
        scale=scale,
        causal_mask=False,
        tp_q=True,
        tp_k=True,
        tp_out=True,
        bound_min=lower.expand(heads, -1, -1).contiguous(),
        bound_max=upper.expand(heads, -1, -1).contiguous(),
    )
    expected = ref.attend(
        q, k, v, ref.window_mask(positions, tokens, LOOP_WINDOW), scale
    )
    torch.testing.assert_close(out, expected.transpose(1, 2), rtol=1e-5, atol=1e-5)


def _decode_harness(heads: int, dim: int):
    attn = SimpleNamespace(num_attention_heads_per_rank=heads, head_dim=dim)
    return SimpleNamespace(
        layers=[SimpleNamespace(self_attn=attn)],
        window=LOOP_WINDOW,
        config=SimpleNamespace(torch_dtype=torch.float32),
    )


def test_decode_attention_calls_match_reference():
    """The three decode attention calls of loop 0 and loop 1 match the reference.

    The positions are on both sides of the window edge: 5, 63 (exactly 64
    keys), 64 (key 0 leaves the window) and 200.
    """
    import vllm_neuron.functional as NF

    model_cls = src_module("model")
    torch.manual_seed(42)
    heads, dim, hidden = 4, 16, 128
    block_size, blocks_per_seq, num_blocks = 32, 8, 40
    positions_list = [5, 63, 64, 200]
    batch = len(positions_list)
    scale = dim**-0.5

    positions = torch.tensor(positions_list, dtype=torch.int32)
    block_table = torch.randperm(num_blocks)[: batch * blocks_per_seq]
    block_table = block_table.view(batch, blocks_per_seq).to(torch.int32)
    slot_mapping = (
        block_table[torch.arange(batch), positions.long() // block_size].long()
        * block_size
        + positions.long() % block_size
    )
    meta = {
        "layers.0.self_attn": {
            "block_table_tensor": block_table,
            "block_size": block_size,
            "max_blocks_per_seq": blocks_per_seq,
            "slot_mapping": slot_mapping,
        }
    }
    rotary = model_cls.IQuestLoopCoderRotaryEmbedding(
        SimpleNamespace(rope_theta=500000.0, head_dim=dim)
    )
    cos, sin = rotary(positions, device="cpu", dtype=torch.float32)
    ctx = model_cls.IQuestLoopCoderModel._decode_context(
        _decode_harness(heads, dim), positions, (cos, sin), meta
    )

    x = torch.randn(batch, 1, hidden)
    w_qkv = torch.randn(hidden, (heads + 2) * dim) * hidden**-0.5
    shape = (num_blocks, 1, block_size, dim)
    k_shared, v_shared = torch.randn(shape), torch.randn(shape)
    k_local, v_local = torch.randn(shape), torch.randn(shape)
    history = {
        n: t.clone()
        for n, t in (
            ("k0", k_shared),
            ("v0", v_shared),
            ("kl", k_local),
            ("vl", v_local),
        )
    }

    common = dict(
        X=x,
        X_hidden_dim_actual=hidden,
        W_qkv=w_qkv,
        bias_qkv=None,
        cos=ctx["cos_kernel"],
        sin=ctx["sin_kernel"],
        rope_contiguous_layout=True,
        K_cache_transposed=False,
        active_blocks_table=block_table,
        softmax_scale=scale,
        W_out=None,
    )
    out0, k_shared, v_shared = NF.attention_decode(
        **common,
        K_cache=k_shared,
        V_cache=v_shared,
        attention_mask=ctx["mask_loop0"],
        update_cache=True,
        return_updated_kv=True,
        kv_cache_update_idx=ctx["update_idx"],
    )
    out_local = NF.attention_decode(
        **common,
        K_cache=k_local,
        V_cache=v_local,
        attention_mask=ctx["mask_local"],
        update_cache=True,
        kv_cache_update_idx=ctx["update_idx"],
    )
    out_global, _, _ = NF.attention_decode(
        **common,
        K_cache=k_shared,
        V_cache=v_shared,
        attention_mask=ctx["mask_global"],
        update_cache=False,
    )

    def gather(cache, b, length):
        rows = cache[block_table[b].long()].permute(1, 0, 2, 3).reshape(1, -1, dim)
        return rows[:, :length]

    for b, p in enumerate(positions_list):
        c, s = ref.rope_cos_sin(torch.tensor([p]), dim, 500000.0, torch.float32)
        q, k_new, v_new = ref.project_qkv(
            x[b],
            w_qkv[:, : heads * dim].T,
            w_qkv[:, heads * dim : (heads + 1) * dim].T,
            w_qkv[:, (heads + 1) * dim :].T,
            c,
            s,
            dim,
        )
        all_keys = torch.ones(1, p + 1, dtype=torch.bool)
        k0 = torch.cat([gather(history["k0"], b, p), k_new], dim=1)
        v0 = torch.cat([gather(history["v0"], b, p), v_new], dim=1)
        kl = torch.cat([gather(history["kl"], b, p), k_new], dim=1)
        vl = torch.cat([gather(history["vl"], b, p), v_new], dim=1)
        expected0 = ref.attend(q, k0, v0, all_keys, scale)  # [Nh, 1, D]
        expected_local = ref.attend(
            q, kl, vl, ref.window_mask(torch.tensor([p]), p + 1, LOOP_WINDOW), scale
        )
        # The output layout is [B, Nh, D, S].
        torch.testing.assert_close(
            out0[b, :, :, 0], expected0[:, 0], rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            out_local[b, :, :, 0], expected_local[:, 0], rtol=1e-4, atol=1e-4
        )
        # The global attention reads the loop-0 cache with the new token at p.
        torch.testing.assert_close(
            out_global[b, :, :, 0], expected0[:, 0], rtol=1e-4, atol=1e-4
        )
        # The local cache holds the new token at its slot.
        blk, off = divmod(int(slot_mapping[b]), block_size)
        torch.testing.assert_close(
            k_local[blk, 0, off], k_new[0, 0], rtol=1e-5, atol=1e-5
        )


# =============================================================================
# Prefill KV write and TP reductions
# =============================================================================


def test_prefill_kv_write_sends_padding_slots_to_the_null_block():
    """A padding slot (``-1``) must not write into the last block of the cache."""
    attn_cls = src_module("model").IQuestLoopCoderAttention
    num_blocks, block_size, dim = 4, 8, 16
    k_cache = torch.zeros(num_blocks, 1, block_size, dim)
    v_cache = torch.zeros(num_blocks, 1, block_size, dim)
    # Two real tokens in block 2, then two padding slots.
    slot_mapping = torch.tensor([2 * block_size, 2 * block_size + 1, -1, -1])
    k = torch.arange(1, 5, dtype=torch.float32)[None, :, None].expand(1, 4, dim)
    v = -k
    meta = {"slot_mapping": slot_mapping, "block_size": block_size}
    attn_cls._write_cache_prefill(
        SimpleNamespace(head_dim=dim), k, v, k_cache, v_cache, meta
    )
    torch.testing.assert_close(k_cache[2, 0, 0], torch.full((dim,), 1.0))
    torch.testing.assert_close(k_cache[2, 0, 1], torch.full((dim,), 2.0))
    torch.testing.assert_close(v_cache[2, 0, 1], torch.full((dim,), -2.0))
    # The live blocks other than block 2 are untouched. Block 0 is the null
    # block that takes the padding writes.
    assert torch.count_nonzero(k_cache[num_blocks - 1]) == 0
    assert torch.count_nonzero(k_cache[1]) == 0
    assert torch.count_nonzero(k_cache[2, 0, 2:]) == 0


class _RecordingGroup:
    """A fake TP group. It records the dtype and sums the partials of each rank."""

    def __init__(self, partials: list[torch.Tensor]):
        self.partials = partials
        self.dtypes = []

    def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
        self.dtypes.append(t.dtype)
        return sum(p.to(t.dtype) for p in self.partials)

    def reduce_scatter(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        self.dtypes.append(t.dtype)
        total = sum(p.to(t.dtype) for p in self.partials)
        return total.chunk(len(self.partials), dim=dim)[0]


@pytest.mark.parametrize("reduce", ["all_reduce", "reduce_scatter"])
def test_tp_reductions_sum_in_fp32(reduce):
    """The TP reductions sum the BF16 partials in FP32 and round one time."""
    model = src_module("model")
    torch.manual_seed(42)
    world_size = 8
    partials = [torch.randn(32, 64).to(torch.bfloat16) for _ in range(world_size)]
    group = _RecordingGroup(partials)
    expected = sum(p.float() for p in partials).to(torch.bfloat16)
    if reduce == "all_reduce":
        out = model._all_reduce_fp32(group, partials[0])
    else:
        out = model._reduce_scatter_fp32(group, partials[0], dim=0)
        expected = expected[: 32 // world_size]
    assert group.dtypes == [torch.float32]
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


# =============================================================================
# The integration test: revision, constants, prompts and generate_fn
# =============================================================================


def test_integration_test_constants():
    """The integration test pins the revision and the single-node TP 8 / LNC 2 setup."""
    module = integration_test_module()
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    assert module.TENSOR_PARALLEL_SIZE == 8
    assert module.LOGICAL_NC_CONFIG == 2
    assert module.OUTPUT_LENGTH == 16
    assert module.MAX_MODEL_LEN == 2048
    assert set(module.TOL_MAP) == {"5", "50", "1000", "all"}
    assert all(atol == 1e-5 for atol, _ in module.TOL_MAP.values())
    assert module.PER_PROMPT_CHECKS == ("pp_max_linf_1.5x", "pp_max_l2_1.5x")
    # Both READMEs and the serve example pin the same revision.
    for readme in (_FOLDER / "README.md", _FOLDER / "src" / "README.md"):
        assert HF_REVISION in readme.read_text(), readme


def test_tokenizer_and_prompts():
    """The short prompts stay inside the 64-token window; the long prompt crosses it.

    The tokenizer decodes fewer ids than the 76,800 rows of the LM head, and
    raises for a padding id; the integration test reads the logits without
    detokenizing them.
    """
    module = integration_test_module()
    tokenizer = load_tokenizer(metadata_path())
    assert len(tokenizer) < VOCAB_SIZE
    with pytest.raises(IndexError):
        tokenizer.decode([VOCAB_SIZE - 1])

    for prompt in module.PROMPTS:
        n = len(tokenizer(prompt).input_ids)
        assert n + module.OUTPUT_LENGTH < LOOP_WINDOW, (prompt, n)

    long_prompt = module._long_prompt(tokenizer)
    n = len(tokenizer(long_prompt).input_ids)
    assert module.MIN_LONG_PROMPT_TOKENS <= n <= module.MAX_LONG_PROMPT_TOKENS
    assert n > 16 * LOOP_WINDOW
    assert n + module.OUTPUT_LENGTH <= module.MAX_MODEL_LEN
    # The prompt is the same on every call.
    assert module._long_prompt(tokenizer) == long_prompt


def test_full_vocab_generate_fn_packs_every_id():
    """The integration test's generate_fn returns dense rows of the full vocabulary."""
    module = integration_test_module()
    output_length, vocab = 3, 40

    class _FakeLLM:
        def __init__(self):
            self.calls = []

        def generate(self, prompts, sampling_params):
            self.calls.append((prompts, sampling_params))
            outputs = []
            for p, _ in enumerate(prompts):
                steps = [
                    {
                        i: SimpleNamespace(logprob=float(100 * p + 10 * s + i))
                        for i in range(vocab)
                    }
                    for s in range(output_length)
                ]
                completion = SimpleNamespace(
                    token_ids=[p + s for s in range(output_length)], logprobs=steps
                )
                outputs.append(SimpleNamespace(outputs=[completion]))
            return outputs

    llm = _FakeLLM()
    generate_fn = module._full_vocab_generate_fn(llm, output_length, vocab)
    logits, tokens = generate_fn([[1, 2, 3], [4, 5]])
    params = llm.calls[0][1]
    assert params.logprobs == vocab
    assert params.ignore_eos is True
    assert params.detokenize is False
    assert params.max_tokens == output_length
    assert params.temperature == 0
    assert logits.shape == (output_length, 2, vocab)
    assert tokens.tolist() == [[0, 1, 2], [1, 2, 3]]
    assert logits[2, 1, 7].item() == 100 + 20 + 7
