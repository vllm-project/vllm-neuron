"""CPU checks of the Transformers-backend attention over the vLLM Neuron paged KV cache,
and of the model wrapper around it.

Run:  VLLM_NEURON_CPU_MODE=1 pytest -q test/unit/model/test_transformers_backend.py
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import (
    DeepseekV3Config,
    DiffLlamaConfig,
    ElectraConfig,
    Gemma3TextConfig,
    GlmConfig,
    GraniteConfig,
    Llama4TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    MiniMaxConfig,
    NemotronConfig,
    Phi3Config,
    Qwen3MoeConfig,
    RobertaConfig,
)
from vllm.config import (
    CacheConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)

import vllm_neuron.model.transformers.model as backend_module
from vllm_neuron.model.transformers.model import (
    TransformersForCausalLM,
    _check_layer_types,
    neuron_paged_attention_forward,
)

HQ, HKV, D, BLOCK_SIZE, NUM_BLOCKS = 4, 2, 8, 4, 16


def reference(q, k, v, window=None):
    """Causal (optionally sliding-window) GQA attention. q [Hq, S, D], k/v [Hkv, S, D]."""
    s = q.shape[1]
    k = k.repeat_interleave(HQ // HKV, 0)
    v = v.repeat_interleave(HQ // HKV, 0)
    i = torch.arange(s)
    allowed = i[None, :] <= i[:, None]
    if window is not None:
        allowed &= i[None, :] > i[:, None] - window
    scores = (q @ k.transpose(-1, -2)) * D**-0.5
    return (
        torch.softmax(scores.masked_fill(~allowed, float("-inf")), -1) @ v
    )  # [Hq, S, D]


def slots(blocks, start, n):
    pos = torch.arange(start, start + n)
    return torch.tensor(blocks)[pos // BLOCK_SIZE] * BLOCK_SIZE + pos % BLOCK_SIZE


def make_module():
    module = nn.Module()
    module.layer_idx = 0
    module.k_cache = torch.zeros(NUM_BLOCKS, HKV, BLOCK_SIZE, D)
    module.v_cache = torch.zeros(NUM_BLOCKS, HKV, BLOCK_SIZE, D)
    return module


def meta(slot_mapping, block_table, max_query_len, kv_segment_size=0, cached_seq_len=0):
    return {
        "layers.0.self_attn": {
            "slot_mapping": slot_mapping,
            "block_table_tensor": block_table,
            "block_size": BLOCK_SIZE,
            "max_query_len": max_query_len,
            "decode_token_threshold": 1,
            "kv_segment_size": kv_segment_size,
            "cached_seq_len": torch.tensor([[cached_seq_len]], dtype=torch.int32),
        }
    }


def run(module, q, k, v, md, positions, window=None):
    out, _ = neuron_paged_attention_forward(
        module,
        q[None],
        k[None],
        v[None],
        None,
        sliding_window=window,
        neuron_attn_metadata=md,
        neuron_positions=positions,
    )
    return out[0].transpose(0, 1)  # [Hq, T, D]


@pytest.mark.parametrize("window", [None, 3])
def test_prefill_then_batched_decode(window):
    torch.manual_seed(0)
    module = make_module()
    blocks_a, blocks_b = [3, 7, 9], [5, 11, 2]
    seq_len, prompt_len, padded = 9, 6, 8
    qa, ka, va = (torch.randn(h, seq_len, D) for h in (HQ, HKV, HKV))
    qb, kb, vb = (torch.randn(h, seq_len, D) for h in (HQ, HKV, HKV))

    # Prefill each sequence: real tokens first, then padding (slot -1).
    for q, k, v, blocks in ((qa, ka, va, blocks_a), (qb, kb, vb, blocks_b)):
        pad = padded - prompt_len
        sl = torch.cat([slots(blocks, 0, prompt_len), torch.full((pad,), -1)])
        pos = torch.cat([torch.arange(prompt_len), torch.zeros(pad, dtype=torch.long)])
        qp, kp, vp = (
            torch.cat([t[:, :prompt_len], torch.randn(t.shape[0], pad, D)], 1)
            for t in (q, k, v)
        )
        out = run(
            module, qp, kp, vp, meta(sl, torch.tensor([blocks]), padded), pos, window
        )
        torch.testing.assert_close(
            out[:, :prompt_len],
            reference(q[:, :prompt_len], k[:, :prompt_len], v[:, :prompt_len], window),
        )

    # Decode both sequences, plus a padded batch row (block table -1, slot -1).
    block_table = torch.tensor([blocks_a, blocks_b, [-1, -1, -1]])
    for t in range(prompt_len, seq_len):
        q = torch.stack([qa[:, t], qb[:, t], torch.randn(HQ, D)], 1)
        k = torch.stack([ka[:, t], kb[:, t], torch.randn(HKV, D)], 1)
        v = torch.stack([va[:, t], vb[:, t], torch.randn(HKV, D)], 1)
        sl = torch.cat(
            [slots(blocks_a, t, 1), slots(blocks_b, t, 1), torch.tensor([-1])]
        )
        out = run(
            module, q, k, v, meta(sl, block_table, 1), torch.tensor([t, t, 0]), window
        )
        ref_a = reference(qa[:, : t + 1], ka[:, : t + 1], va[:, : t + 1], window)[:, t]
        ref_b = reference(qb[:, : t + 1], kb[:, : t + 1], vb[:, : t + 1], window)[:, t]
        torch.testing.assert_close(out[:, 0], ref_a)
        torch.testing.assert_close(out[:, 1], ref_b)
        assert torch.isfinite(out[:, 2]).all()


def test_decode_over_a_block_table_trimmed_to_the_window():
    """The runner trims a sliding-window decode block table to the window and
    passes the position of its first slot as swa_kv_pos_offset."""
    torch.manual_seed(0)
    module = make_module()
    blocks, window, t = [3, 7, 9, 5], 3, 12
    q, k, v = (torch.randn(h, t + 1, D) for h in (HQ, HKV, HKV))
    for pos in range(t):
        block = blocks[pos // BLOCK_SIZE]
        module.k_cache[block, :, pos % BLOCK_SIZE] = k[:, pos]
        module.v_cache[block, :, pos % BLOCK_SIZE] = v[:, pos]
    module.k_cache[blocks[0]] = float("nan")  # freed behind the window, reused
    md = meta(slots(blocks, t, 1), torch.tensor([blocks[2:]]), 1)
    md["layers.0.self_attn"]["swa_kv_pos_offset"] = torch.tensor([2 * BLOCK_SIZE])
    out = run(module, q[:, t:], k[:, t:], v[:, t:], md, torch.tensor([t]), window)
    torch.testing.assert_close(out[:, 0], reference(q, k, v, window)[:, t])


def test_declares_the_sliding_window_of_each_layer():
    config = Gemma3TextConfig(
        **TINY,
        head_dim=16,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
    )
    with torch.device("meta"):
        backend = TransformersForCausalLM(config, None)
    windows = [layer.sliding_window_size for layer in backend.get_kv_spec().layers]
    assert windows == [4, None]


@pytest.mark.parametrize("window", [None, 4])
def test_segmented_prefill(window):
    """A second prefill chunk attends over the first one through the cache."""
    torch.manual_seed(0)
    module = make_module()
    blocks = [4, 8, 1]
    q, k, v = (torch.randn(h, 10, D) for h in (HQ, HKV, HKV))
    run(
        module,
        q[:, :4],
        k[:, :4],
        v[:, :4],
        meta(slots(blocks, 0, 4), torch.tensor([blocks]), 4),
        torch.arange(4),
        window,
    )
    md = meta(
        slots(blocks, 4, 6),
        torch.tensor([blocks]),
        6,
        kv_segment_size=8,
        cached_seq_len=4,
    )
    out = run(module, q[:, 4:], k[:, 4:], v[:, 4:], md, torch.arange(4, 10), window)
    torch.testing.assert_close(out, reference(q, k, v, window)[:, 4:])


def tiny_llama() -> TransformersForCausalLM:
    config = LlamaConfig(
        vocab_size=96,
        hidden_size=HQ * D,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=HQ,
        num_key_value_heads=HKV,
    )
    torch.manual_seed(0)
    backend = TransformersForCausalLM(config, None)
    backend.model.float()  # the backend defaults to bf16
    return backend


def bind_caches(backend, k_shape=(NUM_BLOCKS, HKV, BLOCK_SIZE, D), dtype=None):
    backend.bind_kv_cache(
        {
            layer.name: [
                torch.zeros(k_shape, dtype=dtype),
                torch.zeros(NUM_BLOCKS, HKV, BLOCK_SIZE, D, dtype=dtype),
            ]
            for layer in backend.get_kv_spec().layers
        }
    )


@torch.no_grad()
def test_prompt_embeds_replace_the_token_embeddings():
    backend = tiny_llama()
    ids = torch.arange(1, 7)
    is_token_ids = torch.tensor([True, False, True, False, False, True])
    placeholders = torch.where(is_token_ids, ids, 0)

    def prefill(input_ids, **kwargs):
        bind_caches(backend)
        md = meta(slots([0, 1], 0, 6), torch.tensor([[0, 1]]), 6)["layers.0.self_attn"]
        return backend(
            input_ids,
            torch.arange(6),
            attn_metadata={layer.name: md for layer in backend.get_kv_spec().layers},
            sampling_positions=torch.arange(6),
            **kwargs,
        )

    expected = prefill(ids)
    embeds = backend.model.get_input_embeddings()(ids)
    out = prefill(placeholders, inputs_embeds=embeds, is_token_ids=is_token_ids)
    torch.testing.assert_close(out, expected)
    assert not torch.allclose(prefill(placeholders), expected)


@torch.no_grad()
def test_names_a_model_whose_layers_drop_the_attention_kwargs():
    # Nemotron's decoder layers do not pass **kwargs on to their attention.
    config = NemotronConfig(
        vocab_size=96,
        hidden_size=HQ * D,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=HQ,
        num_key_value_heads=HKV,
    )
    # The startup probe forward finds it.
    with pytest.raises(NotImplementedError, match="NemotronAttention .* no attention"):
        TransformersForCausalLM(config, None)


TINY = {
    "vocab_size": 96,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": HQ,
    "num_key_value_heads": HKV,
    "pad_token_id": 0,
}


@pytest.mark.parametrize(
    "config",
    [
        Gemma3TextConfig(**TINY, head_dim=16),
        GlmConfig(**TINY),
        GraniteConfig(**TINY),
        Phi3Config(**TINY),
        Qwen3MoeConfig(
            **TINY, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32
        ),
    ],
    ids=lambda config: config.model_type,
)
def test_probe_passes_models_whose_layers_match_the_kv_spec(config):
    with torch.device("meta"):  # as the runner builds it
        TransformersForCausalLM(config, None)


@pytest.mark.parametrize(
    "config, match",
    [
        (
            # MLA: key and value heads of different sizes.
            DeepseekV3Config(
                **TINY,
                n_routed_experts=4,
                num_experts_per_tok=2,
                n_group=1,
                topk_group=1,
                moe_intermediate_size=32,
                first_k_dense_replace=1,
                kv_lora_rank=16,
                q_lora_rank=16,
                qk_rope_head_dim=8,
                qk_nope_head_dim=16,
                v_head_dim=16,
            ),
            r"layers\.0\.self_attn: key \(1, 4, 2, 24\) and value \(1, 4, 2, 16\)",
        ),
        (
            # Differential attention: two attention maps per layer.
            DiffLlamaConfig(**TINY),
            r"layers\.0\.self_attn: runs the paged attention 2 times",
        ),
    ],
    ids=["mla", "differential_attention"],
)
def test_probe_refuses_layers_that_do_not_match_the_kv_spec(config, match):
    with torch.device("meta"), pytest.raises(NotImplementedError, match=match):
        TransformersForCausalLM(config, None)


def test_refuses_layer_types_without_a_paged_cache():
    # A linear attention keeps its own state.
    config = MiniMaxConfig(
        **TINY,
        num_local_experts=4,
        head_dim=16,
        layer_types=["linear_attention", "full_attention"],
    )
    with pytest.raises(NotImplementedError, match=r"\['linear_attention'\]"):
        TransformersForCausalLM(config, None)


@pytest.mark.parametrize(
    "max_model_len, refused", [(8, False), (9, True), (None, True)]
)
def test_serves_chunked_attention_only_within_a_chunk(max_model_len, refused):
    config = Llama4TextConfig(**TINY, attention_chunk_size=8)
    assert "chunked_attention" in config.layer_types
    if refused:
        with pytest.raises(NotImplementedError, match="attention_chunk_size"):
            _check_layer_types(config, max_model_len)
    else:
        _check_layer_types(config, max_model_len)


@pytest.mark.parametrize(
    "config, match",
    [
        # An encoder run as a decoder.
        (ElectraConfig(**TINY, is_decoder=True), r"is_decoder=True"),
        # RobertaLMHead wraps the Linear.
        (RobertaConfig(**TINY), "nn.Linear"),
    ],
    ids=["is_decoder", "lm_head_in_a_head_module"],
)
def test_refuses_bert_style_models(config, match):
    with torch.device("meta"), pytest.raises(NotImplementedError, match=match):
        TransformersForCausalLM(config, None)


def test_rejects_decode_context_parallelism():
    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=2, decode_context_parallel_size=2
        )
    )
    with (
        set_current_vllm_config(vllm_config),
        pytest.raises(NotImplementedError, match="decode context parallelism"),
    ):
        tiny_llama()


@pytest.mark.parametrize("cache_dtype", ["fp8", "fp8_e4m3"])
def test_rejects_an_fp8_kv_cache(cache_dtype):
    vllm_config = VllmConfig(cache_config=CacheConfig(cache_dtype=cache_dtype))
    with (
        set_current_vllm_config(vllm_config),
        pytest.raises(NotImplementedError, match="FP8 KV cache"),
    ):
        tiny_llama()


def test_rejects_a_packed_fp8_k_cache():
    backend = tiny_llama()
    packed = (NUM_BLOCKS, HKV, BLOCK_SIZE // 2, D, 2)  # two tokens per slot
    with pytest.raises(NotImplementedError, match="packed FP8"):
        bind_caches(backend, packed, torch.float8_e4m3fn)


def test_loads_the_weights_of_the_requested_revision(monkeypatch):
    backend = tiny_llama()
    calls = []

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls.append(kwargs)
            return backend.model

    vllm_config = SimpleNamespace(model_config=SimpleNamespace(revision="v1"))
    monkeypatch.setattr(backend_module, "AutoModelForCausalLM", FakeAutoModel)
    monkeypatch.setattr(
        backend_module, "get_current_vllm_config_or_none", lambda: vllm_config
    )
    monkeypatch.setattr(
        backend_module, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    backend.load_weights("org/model", torch.device("cpu"), None)
    assert calls[0]["revision"] == "v1"


def test_rejects_a_model_without_custom_attention(monkeypatch):
    monkeypatch.setattr(LlamaForCausalLM, "_supports_attention_backend", False)
    with pytest.raises(ValueError, match="custom attention"):
        tiny_llama()


def test_passes_the_remote_code_options(monkeypatch):
    backend = tiny_llama()
    calls = []

    class FakeAutoModel:
        @staticmethod
        def from_config(*args, **kwargs):
            calls.append(kwargs)
            return backend.model

        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls.append(kwargs)
            return backend.model

    model_config = SimpleNamespace(
        trust_remote_code=True, code_revision="c1", revision=None, max_model_len=64
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )
    monkeypatch.setattr(backend_module, "AutoModelForCausalLM", FakeAutoModel)
    monkeypatch.setattr(
        backend_module, "get_current_vllm_config_or_none", lambda: vllm_config
    )
    monkeypatch.setattr(
        backend_module, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    config = backend.config
    TransformersForCausalLM(config, None)  # an in-library model
    config.auto_map = {"AutoModelForCausalLM": "modeling_custom.CustomForCausalLM"}
    TransformersForCausalLM(config, None).load_weights("org/model", "cpu", None)
    assert "trust_remote_code" not in calls[0]
    for kwargs in calls[1:]:
        assert kwargs["trust_remote_code"] is True
        assert kwargs["code_revision"] == "c1"


def test_builds_the_library_model_when_remote_code_is_not_trusted(monkeypatch):
    """A checkpoint that also ships its own code: transformers builds its class."""
    config = tiny_llama().config
    config.auto_map = {"AutoModelForCausalLM": "modeling_custom.CustomForCausalLM"}
    model_config = SimpleNamespace(
        trust_remote_code=False, code_revision=None, revision="v1", max_model_len=64
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )
    monkeypatch.setattr(
        backend_module, "get_current_vllm_config_or_none", lambda: vllm_config
    )
    assert isinstance(TransformersForCausalLM(config, None).model, LlamaForCausalLM)


@pytest.mark.parametrize(
    "class_ref, code_revision, expected",
    [
        ("modeling_custom.CustomForCausalLM", None, "v1"),  # the model's own repo
        ("modeling_custom.CustomForCausalLM", "c1", "c1"),
        ("org/model--modeling_custom.CustomForCausalLM", None, "v1"),  # named
        ("other/repo--modeling_custom.CustomForCausalLM", None, None),
    ],
)
def test_pins_the_remote_code_revision(monkeypatch, class_ref, code_revision, expected):
    config = SimpleNamespace(auto_map={"AutoModelForCausalLM": class_ref})
    model_config = SimpleNamespace(
        model="org/model",
        trust_remote_code=True,
        code_revision=code_revision,
        revision="v1",
    )
    monkeypatch.setattr(
        backend_module,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(model_config=model_config),
    )
    assert backend_module._remote_code_kwargs(config) == {
        "trust_remote_code": True,
        "code_revision": expected,
    }
