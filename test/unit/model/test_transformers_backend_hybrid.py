"""CPU checks of the Transformers backend on an LFM2-MoE hybrid (short convolutions + attention).

The backend model runs prefill and batched decode steps over its paged caches
(attention K/V and short-convolution state) and must reproduce the logits of
the transformers model run on whole sequences.

Run:  VLLM_NEURON_CPU_MODE=1 pytest -q test/unit/model/test_transformers_backend_hybrid.py
"""

import copy
import threading

import pytest
import torch
import transformers
from packaging.version import Version
from test_transformers_backend_tp import _ThreadGroup
from transformers import AutoModelForCausalLM, Lfm2MoeConfig
from vllm.config import CacheConfig

from vllm_neuron.model.transformers.model import (
    MIN_TRANSFORMERS_FOR_SHORT_CONVS,
    TransformersForCausalLM,
    _shard_for_tensor_parallel,
    _use_paged_short_convs,
    neuron_experts_forward,
)

BLOCK_SIZE, NUM_BLOCKS = 4, 16
SHORT_CONVS_SUPPORTED = Version(transformers.__version__) >= Version(
    MIN_TRANSFORMERS_FOR_SHORT_CONVS
)


def tiny_config() -> Lfm2MoeConfig:
    return Lfm2MoeConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        layer_types=["conv", "full_attention", "conv", "full_attention"],
        num_dense_layers=1,
        num_experts=8,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        conv_L_cache=3,
        dtype=torch.float32,
    )


def reference_model(config: Lfm2MoeConfig) -> torch.nn.Module:
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(
        config, experts_implementation="eager"
    ).eval()
    with torch.no_grad():  # the expert bias is zero-initialized: make it matter
        for module in model.modules():
            if hasattr(module, "expert_bias"):
                module.expert_bias.normal_()
    return model


def backend_model(reference: torch.nn.Module) -> TransformersForCausalLM:
    if not SHORT_CONVS_SUPPORTED:
        pytest.skip(
            f"short convolutions need transformers {MIN_TRANSFORMERS_FOR_SHORT_CONVS}"
        )
    backend = TransformersForCausalLM(
        copy.deepcopy(reference.config), None, CacheConfig(block_size=BLOCK_SIZE)
    )
    backend.model.float()  # the backend defaults to bf16
    backend.model.load_state_dict(reference.state_dict())
    _use_paged_short_convs(backend.model)
    caches = {}
    for layer in backend.get_kv_spec().layers:
        shape = (NUM_BLOCKS, layer.num_kv_heads, BLOCK_SIZE, layer.head_size)
        caches[layer.name] = [
            torch.zeros(shape) for _ in range(1 if layer.key_only else 2)
        ]
    backend.bind_kv_cache(caches)
    return backend


@pytest.mark.skipif(SHORT_CONVS_SUPPORTED, reason="this transformers supports them")
def test_short_convs_need_a_recent_transformers():
    with pytest.raises(NotImplementedError, match="short-convolution layers"):
        TransformersForCausalLM(tiny_config(), None)


def slots(blocks, start, n):
    pos = torch.arange(start, start + n)
    return torch.tensor(blocks)[pos // BLOCK_SIZE] * BLOCK_SIZE + pos % BLOCK_SIZE


def step(
    backend,
    input_ids,
    positions,
    slot_mapping,
    block_table,
    max_query_len,
    sampling,
    kv_segment_size=0,
):
    meta = {
        "slot_mapping": slot_mapping,
        "block_table_tensor": block_table,
        "block_size": BLOCK_SIZE,
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "kv_segment_size": kv_segment_size,
        # A prefill step schedules one sequence, from its first position.
        "cached_seq_len": positions[:1].view(1, 1).to(torch.int32),
    }
    attn_metadata = {layer.name: meta for layer in backend.get_kv_spec().layers}
    return backend(
        input_ids,
        positions,
        attn_metadata=attn_metadata,
        sampling_positions=torch.tensor(sampling),
    )


@pytest.mark.parametrize("pad_slot", [0, -1])  # the null block (runner) or PAD_SLOT_ID
@torch.no_grad()
def test_prefill_then_batched_decode(pad_slot):
    reference = reference_model(tiny_config())
    backend = backend_model(reference)
    torch.manual_seed(1)
    seq_len, prompt_len, padded = 9, 6, 8
    seqs = {"a": [3, 7, 9], "b": [5, 11, 2]}
    tokens = {name: torch.randint(0, 96, (seq_len,)) for name in seqs}
    expected = {name: reference(ids[None]).logits[0] for name, ids in tokens.items()}

    # Prefill each sequence: real tokens first, then padding.
    pad = padded - prompt_len
    for name, blocks in seqs.items():
        ids = torch.cat([tokens[name][:prompt_len], torch.zeros(pad, dtype=torch.long)])
        pos = torch.cat([torch.arange(prompt_len), torch.zeros(pad, dtype=torch.long)])
        sl = torch.cat([slots(blocks, 0, prompt_len), torch.full((pad,), pad_slot)])
        logits = step(
            backend,
            ids,
            pos,
            sl,
            torch.tensor([blocks]),
            padded,
            list(range(prompt_len)),
        )
        torch.testing.assert_close(
            logits, expected[name][:prompt_len], rtol=1e-4, atol=1e-4
        )

    # Decode both sequences, plus a padded batch row (block table -1).
    block_table = torch.tensor([seqs["a"], seqs["b"], [-1, -1, -1]])
    for t in range(prompt_len, seq_len):
        ids = torch.stack([tokens["a"][t], tokens["b"][t], torch.tensor(0)])
        sl = torch.cat(
            [slots(seqs["a"], t, 1), slots(seqs["b"], t, 1), torch.tensor([pad_slot])]
        )
        logits = step(
            backend, ids, torch.tensor([t, t, 0]), sl, block_table, 1, [0, 1, 2]
        )
        torch.testing.assert_close(logits[0], expected["a"][t], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(logits[1], expected["b"][t], rtol=1e-4, atol=1e-4)
        assert torch.isfinite(logits[2]).all()


@torch.no_grad()
def test_segmented_prefill():
    """A second prefill chunk reads the conv state and K/V of the first one."""
    reference = reference_model(tiny_config())
    backend = backend_model(reference)
    torch.manual_seed(2)
    blocks, ids = [4, 8, 1], torch.randint(0, 96, (11,))
    expected = reference(ids[None]).logits[0]
    step(
        backend,
        ids[:4],
        torch.arange(4),
        slots(blocks, 0, 4),
        torch.tensor([blocks]),
        4,
        [3],
    )
    logits = step(
        backend,
        ids[4:10],
        torch.arange(4, 10),
        slots(blocks, 4, 6),
        torch.tensor([blocks]),
        6,
        list(range(6)),
        kv_segment_size=8,
    )
    torch.testing.assert_close(logits, expected[4:10], rtol=1e-4, atol=1e-4)
    # Then decode from the state the chunks left.
    logits = step(
        backend,
        ids[10:],
        torch.tensor([10]),
        slots(blocks, 10, 1),
        torch.tensor([blocks]),
        1,
        [0],
    )
    torch.testing.assert_close(logits[0], expected[10], rtol=1e-4, atol=1e-4)


@torch.no_grad()
def test_prefix_cached_blocks_hold_their_conv_state():
    """A sequence that reuses another's full blocks (prefix caching) starts after
    them, so it reads the conv state of their last positions."""
    reference = reference_model(tiny_config())
    backend = backend_model(reference)
    torch.manual_seed(3)
    shared, ids_a = 2 * BLOCK_SIZE, torch.randint(0, 96, (10,))
    # A prefills in one step, ending mid-block, past the blocks B will share.
    blocks_a = [4, 8, 1]
    step(
        backend,
        ids_a,
        torch.arange(10),
        slots(blocks_a, 0, 10),
        torch.tensor([blocks_a]),
        10,
        [9],
    )
    # B shares A's first two blocks and goes on with tokens of its own.
    ids_b = torch.cat([ids_a[:shared], torch.randint(0, 96, (4,))])
    expected = reference(ids_b[None]).logits[0]
    blocks_b = [4, 8, 2]
    logits = step(
        backend,
        ids_b[shared:],
        torch.arange(shared, 12),
        slots(blocks_b, shared, 4),
        torch.tensor([blocks_b]),
        4,
        list(range(4)),
        kv_segment_size=8,
    )
    torch.testing.assert_close(logits, expected[shared:], rtol=1e-4, atol=1e-4)


def test_conv_cache_keeps_kernel_size_minus_one_inputs_per_block():
    backend = backend_model(reference_model(tiny_config()))
    conv_layers = [layer for layer in backend.get_kv_spec().layers if layer.key_only]
    assert len(conv_layers) == 2
    for layer in conv_layers:  # conv_L_cache 3: 2 inputs of width 64 per block
        assert layer.num_kv_heads * BLOCK_SIZE * layer.head_size == 2 * 64


def test_conv_cache_follows_a_block_size_set_after_the_model_is_built():
    # The platform sets the Neuron block size once the model is loaded.
    backend = backend_model(reference_model(tiny_config()))
    backend.cache_config.block_size = 2 * BLOCK_SIZE
    conv = next(layer for layer in backend.get_kv_spec().layers if layer.key_only)
    # Still 2 inputs of width 64 per block, over twice the rows.
    assert 2 * BLOCK_SIZE * conv.head_size == 2 * 64


# Gathered (2*2*2 <= 8) and dense experts.
@pytest.mark.parametrize("num_tokens", [2, 12])
@torch.no_grad()
def test_experts_paths_match_eager(num_tokens):
    reference = reference_model(tiny_config())
    experts = reference.model.layers[1].feed_forward.experts
    hidden = torch.randn(num_tokens, 64)
    top_k_index = torch.stack([torch.randperm(8)[:2] for _ in range(num_tokens)])
    top_k_weights = torch.rand(num_tokens, 2)
    expected = type(experts).forward.__wrapped__(
        experts, hidden, top_k_index, top_k_weights
    )
    out = neuron_experts_forward(experts, hidden, top_k_index, top_k_weights)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tp_size", [2, 4])
@torch.no_grad()
def test_sharded_experts_logits_match(tp_size):
    """Experts sharded with the packed_colwise/rowwise/moe_tp_experts plan."""
    if not Lfm2MoeConfig.base_model_tp_plan:
        pytest.skip(
            "this transformers release has no tensor-parallel plan for LFM2-MoE"
        )
    config = tiny_config()
    reference = reference_model(config)
    model = AutoModelForCausalLM.from_config(
        config, experts_implementation="neuron"
    ).eval()
    model.load_state_dict(reference.state_dict())
    input_ids = torch.arange(12).unsqueeze(0)
    expected = reference(input_ids).logits

    group = _ThreadGroup(tp_size)
    outputs, errors = [None] * tp_size, []

    def rank_main(rank: int) -> None:
        try:
            shard = copy.deepcopy(model)
            _shard_for_tensor_parallel(shard, group.rank_view(rank))
            outputs[rank] = shard(input_ids).logits
        except Exception as e:  # noqa: BLE001
            errors.append(e)
            group._barrier.abort()

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors, errors
    for out in outputs:
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_sharded_experts_refuse_an_uneven_split():
    if not Lfm2MoeConfig.base_model_tp_plan:
        pytest.skip(
            "this transformers release has no tensor-parallel plan for LFM2-MoE"
        )
    config = tiny_config()
    config.moe_intermediate_size = 33
    model = AutoModelForCausalLM.from_config(
        config, experts_implementation="neuron"
    ).eval()
    with pytest.raises(NotImplementedError, match="not a multiple of"):
        _shard_for_tensor_parallel(model, _ThreadGroup(2).rank_view(0))
