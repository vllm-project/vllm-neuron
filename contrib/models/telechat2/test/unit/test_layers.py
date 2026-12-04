# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight layout, decode and KV cache write tests for TeleChat2 in CPU mode.

The tests check:
  1. The weight mappings of the model cover every tensor of the pinned
     checkpoint, and every mapped key exists. The key list comes from the
     checkpoint's ``pytorch_model.bin.index.json``, which names the same 643
     tensors as its 8 safetensors shards.
  2. The fused QKV loader: at the TP 16 head split of TeleChat2-35B (3 Q
     heads and 3 KV heads per rank), each rank gets its Q heads and its K and
     V heads, de-interleaved from ``key_value`` as the reference splits them.
  3. Decode gives the positions to the fused decode kernel (no pre-built
     mask), uses the per-head block table when a rank has more than one KV
     head, and writes the new K/V at the slot of each sequence and head. A
     pad slot (-1) writes to the null block only.
  4. Prefill writes the K/V of the live tokens at their slots, and the pad
     slots (-1) of a padded prefill go to the null block: the other blocks
     hold the same values as after the prefill without padding.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/telechat2/test/unit/test_layers.py -v
"""

import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import telechat2_reference as ref
import telechat2_test_utils as U
from _local_src import src_module, src_package

NUM_LAYERS = 64
HEAD_DIM = 128


@pytest.fixture(autouse=True)
def _cpu_mode():
    from vllm_neuron import envs

    assert envs.VLLM_NEURON_CPU_MODE, "Run these tests with VLLM_NEURON_CPU_MODE=1."


def _model_cls():
    return src_module("model").TeleChatForCausalLM


# -- Weight mappings and the QKV loader ------------------------------------------


def test_weight_mappings_cover_checkpoint():
    """Each checkpoint tensor has a mapping, and each mapped key exists."""
    with open(
        os.path.join(U.get_small_files_dir(), "pytorch_model.bin.index.json")
    ) as f:
        checkpoint_keys = set(json.load(f)["weight_map"])
    assert len(checkpoint_keys) == 3 + 10 * NUM_LAYERS

    mapped = set()
    for value in _model_cls().get_weight_mappings(NUM_LAYERS).values():
        mapped.update([value] if isinstance(value, str) else value)
    assert mapped == checkpoint_keys

    reference_keys = set(ref.GLOBAL_KEYS.values())
    for i in range(NUM_LAYERS):
        reference_keys.update(ref.layer_weight_keys(i).values())
    assert reference_keys == checkpoint_keys


@pytest.fixture(scope="module")
def qkv_checkpoint(tmp_path_factory):
    """A safetensors file with ``query`` and ``key_value`` of 48 MHA heads."""
    from safetensors.torch import save_file

    hidden = 64
    heads = 48
    generator = torch.Generator().manual_seed(7)
    tensors = {
        "query": torch.randn(heads * HEAD_DIM, hidden, generator=generator),
        "key_value": torch.randn(heads * 2 * HEAD_DIM, hidden, generator=generator),
    }
    path = str(tmp_path_factory.mktemp("telechat2_qkv") / "qkv.safetensors")
    save_file(tensors, path)
    return path, tensors, heads, hidden


@pytest.mark.parametrize("rank", [0, 1, 7, 8, 15])
def test_qkv_loader_tp16(qkv_checkpoint, rank):
    """Fuse query and key_value for one TP 16 rank and compare with the split."""
    from safetensors import safe_open

    path, tensors, heads, hidden = qkv_checkpoint
    tp = 16
    per_rank = heads // tp
    loader = src_module("model").telechat2_qkv_weight_loader(
        per_rank, per_rank, HEAD_DIM, num_kv_replicas=1
    )
    with safe_open(path, framework="pt") as f:
        fused = loader.load([f.get_slice("query"), f.get_slice("key_value")], rank)
    assert fused.shape == (hidden, 3 * per_rank * HEAD_DIM)

    x = torch.randn(5, hidden, generator=torch.Generator().manual_seed(rank))
    q_all = (x @ tensors["query"].T).view(5, heads, HEAD_DIM).transpose(0, 1)
    k_all, v_all = ref.split_key_value(x @ tensors["key_value"].T, heads, HEAD_DIM)
    q, k, v = torch.split(x @ fused, per_rank * HEAD_DIM, dim=-1)
    own = slice(rank * per_rank, (rank + 1) * per_rank)
    for actual, expected in ((q, q_all), (k, k_all), (v, v_all)):
        torch.testing.assert_close(
            actual.view(5, per_rank, HEAD_DIM).transpose(0, 1), expected[own]
        )


# -- Attention modules without a process group -------------------------------------


def _single_rank_attention(heads: int, seed: int):
    """Build ``TeleChat2Attention`` for one rank (TP 1) with random weights.

    The hidden size is ``heads * 128``, so the head size is 128 as in the
    checkpoint.
    """
    model = src_module("model")
    hidden = heads * HEAD_DIM
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    cfg = src_package().TeleChat2Config.from_configs(
        {
            "n_layer": 1,
            "n_head": heads,
            "num_key_value_heads": heads,
            "hidden_size": hidden,
            "ffn_hidden_size": 2 * hidden,
            "vocab_size": 256,
        }
    )
    with patch.object(model, "get_tp_group", return_value=group):
        attn = model.TeleChat2Attention(cfg, layer_idx=0)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in (attn.qkv_proj_weight, attn.o_proj_weight, attn.o_proj_bias):
            param.copy_(0.05 * torch.randn(param.shape, generator=generator))
    return attn


def _metadata(slot_mapping, block_table, block_size, max_query_len):
    return {
        "layers.0.self_attn": {
            "slot_mapping": slot_mapping,
            "block_size": block_size,
            "block_table_tensor": block_table,
            "max_query_len": max_query_len,
            "decode_token_threshold": 1,
            "cached_seq_len": None,
            "kv_segment_size": None,
        }
    }


def _bind_cache(attn, num_blocks: int, block_size: int) -> None:
    shape = (num_blocks, attn.num_key_value_heads_per_rank, block_size, HEAD_DIM)
    attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)


# The 35B checkpoint at TP 16 has 3 KV heads per rank (per-head block table);
# 1 KV head per rank takes the 2D table path.
@pytest.mark.parametrize("heads_per_rank,batch", [(1, 2), (3, 4)])
def test_decode_gives_positions_to_kernel(heads_per_rank, batch):
    """Decode calls the fused kernel with positions and writes the new K/V.

    The last row of the batch is a pad row (slot -1). Its K/V go to the null
    block (block 0), and no other block changes.
    """
    model = src_module("model")
    block_size, max_blocks = 32, 2
    attn = _single_rank_attention(heads_per_rank, seed=1)
    num_blocks = 2 * batch + 1
    _bind_cache(attn, num_blocks, block_size)

    positions = torch.tensor([12, 20, 7, 30][:batch])
    # Sequence b owns blocks 1 + 2b and 2 + 2b; block 0 is the null block.
    block_table = 1 + torch.arange(batch * max_blocks).view(batch, max_blocks)
    slot_mapping = block_table[:, 0] * block_size + positions
    slot_mapping[-1] = -1

    hd = HEAD_DIM
    cos = torch.randn(batch, hd).bfloat16()
    sin = torch.randn(batch, hd).bfloat16()
    k_new = torch.randn(hd, batch, heads_per_rank, 1).bfloat16()
    v_new = torch.randn(batch, heads_per_rank, 1, hd).bfloat16()
    if heads_per_rank == 1:
        # The kernel drops the head axis of K for one KV head.
        k_new = k_new[:, :, 0, :]
    calls = []

    def fake_attention_decode(**kwargs):
        calls.append(kwargs)
        return torch.zeros(batch, 1, attn.hidden_size).bfloat16(), k_new, v_new

    with patch.object(model.NF, "attention_decode", fake_attention_decode):
        out = attn.forward(
            torch.randn(batch, attn.hidden_size),
            positions,
            (cos, sin),
            _metadata(slot_mapping, block_table, block_size, max_query_len=1),
        )

    assert out.shape == (batch, attn.hidden_size)
    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["attention_mask"] is None
    assert kwargs["update_cache"] is False
    torch.testing.assert_close(
        kwargs["pos_ids"], positions.view(batch, 1).to(torch.float32)
    )
    if heads_per_rank > 1:
        assert kwargs["active_blocks_table"].shape == (
            batch,
            heads_per_rank,
            max_blocks,
        )
    else:
        assert kwargs["active_blocks_table"].shape == (batch, max_blocks)

    k4 = k_new if k_new.dim() == 4 else k_new.unsqueeze(2)
    blocks = block_table[:, 0]
    for b in range(batch - 1):
        for h in range(heads_per_rank):
            torch.testing.assert_close(
                attn.k_cache[blocks[b], h, positions[b]], k4[:, b, h, 0]
            )
            torch.testing.assert_close(
                attn.v_cache[blocks[b], h, positions[b]], v_new[b, h, 0]
            )
    # The pad row wrote nothing outside the null block.
    pad_blocks = block_table[-1]
    assert attn.k_cache[pad_blocks].abs().sum() == 0
    assert attn.v_cache[pad_blocks].abs().sum() == 0
    assert attn.k_cache[0].abs().sum() > 0


def test_prefill_pad_slots_go_to_null_block():
    """A padded prefill writes the same K/V to the live slots as an unpadded one."""
    block_size, num_blocks = 32, 5
    live, padded = 40, 64
    hidden = 2 * HEAD_DIM
    rope = src_module("model").TeleChat2RotaryEmbedding(
        SimpleNamespace(rope_theta=10000.0, head_dim=HEAD_DIM)
    )
    x = torch.randn(padded, hidden, generator=torch.Generator().manual_seed(2))
    # The live sequence holds blocks 1 and 2.
    block_table = torch.tensor([[1, 2]])
    live_slots = torch.cat(
        [torch.arange(block_size) + block_size, torch.arange(live - block_size) + 64]
    )

    def run(num_tokens: int, slot_mapping: torch.Tensor):
        attn = _single_rank_attention(2, seed=3)
        _bind_cache(attn, num_blocks, block_size)
        positions = torch.arange(num_tokens)
        attn.forward(
            x[:num_tokens].bfloat16(),
            positions,
            rope(positions, device=x.device, dtype=torch.bfloat16),
            _metadata(slot_mapping, block_table, block_size, max_query_len=num_tokens),
        )
        return attn.k_cache, attn.v_cache

    k_ref, v_ref = run(live, live_slots)
    pad = torch.full((padded - live,), -1, dtype=live_slots.dtype)
    k_pad, v_pad = run(padded, torch.cat([live_slots, pad]))

    assert k_ref[1:].abs().sum() > 0
    torch.testing.assert_close(k_pad[1:], k_ref[1:], rtol=0, atol=0)
    torch.testing.assert_close(v_pad[1:], v_ref[1:], rtol=0, atol=0)
    # The last block stays empty: -1 does not wrap to it.
    assert k_pad[-1].abs().sum() == 0
    assert v_pad[-1].abs().sum() == 0


def test_forward_rejects_inputs_embeds():
    """The model takes token ids only."""
    model = MagicMock()
    with pytest.raises(ValueError, match="input embeddings"):
        _model_cls().forward(
            model,
            input_ids=torch.zeros(4, dtype=torch.long),
            positions=torch.arange(4),
            inputs_embeds=torch.zeros(4, 8),
        )
