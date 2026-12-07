# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Sharded attention, MoE and KV cache writes against the reference. CPU only.

Each sharding test builds the module once for every rank of a TP world, loads
the rank's shard through the module's own weight loaders, runs the rank and
sums the partial outputs (the collectives of the stand-in TP group are
identities, so the sum is the all-reduce). The sum must match the module of
the independent reference in ``test/step3_reference.py``.

- Attention at TP 1, 2, 4 and 8 for 8 Q heads (TP 8 gives 1 Q head per rank,
  as TP 64 does for the 64 heads of the checkpoint): a padded prefill whose
  padding slots are -1, then one decode step over the paged cache.
- The KV cache write sends a -1 slot to the null block: the last block of the
  cache keeps its values.
- The routed experts at TP 1, at TP 8 without EP, and at TP 8 with EP 2 (3
  experts and a quarter of the expert intermediate size per rank, as EP 16
  gives at TP 64).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/step3/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_step3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("step3_reference")


def _config(text: dict, dtype: torch.dtype):
    config = _local_src.load("config").Step3Config.from_configs({"text_config": text})
    config.torch_dtype = dtype
    return config


def _ref(text: dict, weights: dict, dtype: torch.dtype):
    cfg = _reference.Step3RefConfig.from_dict({"text_config": text})
    return _reference.Step3Reference(cfg, weights, dtype)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_attention_sharding_matches_reference(monkeypatch, world_size):
    """Sum the per-rank partial outputs of a padded prefill and a decode step."""
    model_module = _local_src.load("model")
    torch.manual_seed(42)
    dtype = torch.float32
    text = _reference.tiny_text_config()
    weights = _reference.random_weights(text)
    config = _config(text, dtype)
    rotary = model_module.Step3RotaryEmbedding(config)
    hidden = text["hidden_size"]

    block_size = 8
    block_table = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    prompt_len, padded = 12, 16
    x = torch.randn(padded + 1, hidden, dtype=dtype)
    prefill_slots = torch.cat(
        [
            _reference.slots(block_table[0], range(prompt_len), block_size),
            torch.full((padded - prompt_len,), -1, dtype=torch.int32),
        ]
    )
    prefill_pos = torch.arange(padded, dtype=torch.int32)
    decode_pos = torch.tensor([prompt_len], dtype=torch.int32)

    prefill_sum = torch.zeros(padded, hidden, dtype=dtype)
    decode_sum = torch.zeros(1, hidden, dtype=dtype)
    for rank in range(world_size):
        _reference.patch_world(monkeypatch, model_module, world_size, rank)
        attn = model_module.Step3Attention(config, 0)
        assert attn.num_heads_per_rank == 8 // world_size
        _reference.load_module(attn, weights, "model.layers.0.self_attn", rank)
        attn.k_cache = torch.zeros(4, 1, block_size, 256, dtype=dtype)
        attn.v_cache = torch.zeros_like(attn.k_cache)

        meta = _reference.attn_metadata(
            1, padded, prefill_slots, block_table, block_size
        )
        prefill_sum += attn(
            x[:padded], prefill_pos, rotary(prefill_pos, x.device, dtype), meta
        )
        meta = _reference.attn_metadata(
            1,
            1,
            _reference.slots(block_table[0], [prompt_len], block_size),
            block_table,
            block_size,
        )
        decode_sum += attn(
            x[padded:], decode_pos, rotary(decode_pos, x.device, dtype), meta
        )

    ref = _ref(text, weights, dtype)
    cache = ref.new_cache()
    cos, sin = ref.rope(torch.arange(prompt_len))
    expected_prefill = ref.attention(0, x[:prompt_len], cos, sin, cache, 0)
    cos, sin = ref.rope(torch.tensor([prompt_len]))
    expected_decode = ref.attention(0, x[padded:], cos, sin, cache, prompt_len)

    assert _reference.rel_err(prefill_sum[:prompt_len], expected_prefill) < 1e-5
    assert _reference.rel_err(decode_sum, expected_decode) < 1e-5


def test_kv_write_sends_padding_slots_to_the_null_block(monkeypatch):
    """A -1 slot must not reach the last block of the cache."""
    model_module = _local_src.load("model")
    text = _reference.tiny_text_config()
    config = _config(text, torch.float32)
    _reference.patch_world(monkeypatch, model_module, 1, 0)
    attn = model_module.Step3Attention(config, 0)
    block_size, num_blocks = 4, 3
    attn.k_cache = torch.full((num_blocks, 1, block_size, 256), 7.0)
    attn.v_cache = torch.full((num_blocks, 1, block_size, 256), 7.0)

    k = torch.arange(3, dtype=torch.float32)[:, None, None].expand(3, 1, 256) + 1
    v = -k
    slot_mapping = torch.tensor([4, 5, -1], dtype=torch.int32)
    attn._write_cache(k, v, slot_mapping, block_size)

    # The two real tokens go to slots 0 and 1 of block 1.
    assert torch.all(attn.k_cache[1, 0, 0] == 1.0)
    assert torch.all(attn.k_cache[1, 0, 1] == 2.0)
    assert torch.all(attn.v_cache[1, 0, 1] == -2.0)
    # The padding token goes to the null block (block 0), not to the last block.
    assert torch.all(attn.k_cache[num_blocks - 1] == 7.0)
    assert torch.all(attn.v_cache[num_blocks - 1] == 7.0)
    assert torch.all(attn.k_cache[0, 0, 0] == 3.0)


@pytest.mark.parametrize("world_size, ep_degree", [(1, 1), (8, 1), (8, 2)])
def test_moe_sharding_matches_reference(monkeypatch, world_size, ep_degree):
    """Sum the routed-expert partials of all (EP rank, EP-TP rank) pairs."""
    model_module = _local_src.load("model")
    torch.manual_seed(42)
    dtype = torch.float32
    text = _reference.tiny_text_config()
    weights = _reference.random_weights(text)
    config = _config(text, dtype)
    x = torch.randn(10, text["hidden_size"], dtype=dtype)

    ep_tp = world_size // ep_degree
    total = torch.zeros_like(x)
    for rank in range(world_size):
        _reference.patch_world(monkeypatch, model_module, world_size, rank)
        _reference.patch_ep(monkeypatch, ep_degree, rank // ep_tp, ep_tp, rank % ep_tp)
        moe = model_module.Step3MoE(config)
        assert moe.num_local_experts == text["moe_num_experts"] // ep_degree
        assert moe.intermediate_per_rank == text["moe_intermediate_size"] // ep_tp
        _reference.load_module(moe, weights, "model.layers.1.moe", rank)
        total += moe(x)

    ref = _ref(text, weights, dtype)
    assert _reference.rel_err(total, ref.moe(1, x)) < 1e-5


@pytest.mark.parametrize("world_size", [1, 8])
def test_shared_expert_sharding_matches_reference(monkeypatch, world_size):
    model_module = _local_src.load("model")
    torch.manual_seed(42)
    dtype = torch.float32
    text = _reference.tiny_text_config()
    weights = _reference.random_weights(text)
    config = _config(text, dtype)
    x = torch.randn(10, text["hidden_size"], dtype=dtype)

    total = torch.zeros_like(x)
    for rank in range(world_size):
        _reference.patch_world(monkeypatch, model_module, world_size, rank)
        mlp = model_module.Step3MLP(config, config.share_expert_dim)
        _reference.load_module(mlp, weights, "model.layers.1.share_expert", rank)
        total += mlp(x)

    ref = _ref(text, weights, dtype)
    expected = ref.mlp("model.layers.1.share_expert", x)
    assert _reference.rel_err(total, expected) < 1e-5
