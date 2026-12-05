# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""OLMo-3 decode attention and KV-cache writes on CPU (one process, TP 1).

1. ``test_decode_attention_matches_reference``: ``attention_decode_prenormed``
   (``src/decode_attention_kernel.py``) against an independent reference that
   reads each prior key and value through the block table and applies the
   causal and the sliding-window rules to the logical positions. The cases
   cover MHA and GQA, an active window, a block table padded with -1 and a
   context length that is not a multiple of 128. On CPU the function takes
   its torch path.
2. ``test_kv_write_redirects_pad_slots``: a prefill and a decode step with
   padding slots (``slot_mapping`` -1) write no block of a live sequence. The
   writes of the padding tokens go to the null block 0.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/olmo3/test/unit/ -v
"""

import pytest
import torch

from _local_src import src_module
from olmo3_test_utils import TINY_CONFIG, hf_config_from_dict, src_config

D_HEAD = 128
BLOCK_LEN = 32


def _reference(
    q, k_active, v_active, k_cache, v_cache, table, positions, scale, window
):
    """Return the FP32 attention over the logical positions, [B, Hq, d, S]."""
    B, Hq, S, d = q.shape
    kvh = k_cache.shape[1]
    group = Hq // kvh
    out = torch.empty(B, Hq, S, d, dtype=torch.float32)
    for b in range(B):
        start = int(positions[b, 0])
        prior = torch.arange(start)
        blocks = table[b, prior // BLOCK_LEN].long()
        offsets = prior % BLOCK_LEN
        keys = torch.cat([k_cache[blocks, :, offsets], k_active[b].transpose(0, 1)])
        values = torch.cat([v_cache[blocks, :, offsets], v_active[b].transpose(0, 1)])
        key_pos = torch.cat([prior, positions[b].long()])
        for s in range(S):
            p = int(positions[b, s])
            valid = key_pos <= p
            if window is not None:
                valid &= key_pos > p - window
            for h in range(Hq):
                kv = h // group
                scores = keys[valid, kv].float() @ q[b, h, s].float() * scale
                probs = torch.softmax(scores, dim=0)
                out[b, h, s] = probs @ values[valid, kv].float()
    return out.transpose(2, 3)


@pytest.mark.parametrize(
    "batch, hq, kvh, num_blocks, used_blocks, pos, window",
    [
        # Context 256, MHA, no window.
        pytest.param(1, 2, 2, 8, 8, 100, None, id="ctx256_mha"),
        # Context 256, two Q heads for each KV head.
        pytest.param(1, 4, 2, 8, 8, 100, None, id="ctx256_gqa"),
        # Context 256 with an active window of 64.
        pytest.param(1, 2, 2, 8, 8, 200, 64, id="ctx256_window64"),
        # Context 256. The table has -1 after the blocks the context uses.
        pytest.param(1, 2, 2, 8, 4, 100, None, id="ctx256_pad_table"),
        # Context 160 (not a multiple of 128) with an active window of 64.
        pytest.param(1, 2, 2, 5, 5, 140, 64, id="ctx160_window64"),
        # Two sequences at different positions, with a window.
        pytest.param(2, 2, 2, 8, 8, 150, 64, id="batch2_window64"),
    ],
)
def test_decode_attention_matches_reference(
    batch, hq, kvh, num_blocks, used_blocks, pos, window
):
    attention_decode_prenormed = src_module(
        "decode_attention_kernel"
    ).attention_decode_prenormed

    torch.manual_seed(42)
    S = 1
    dtype = torch.bfloat16
    q = torch.randn(batch, hq, S, D_HEAD, dtype=dtype)
    k_active = torch.randn(batch, kvh, S, D_HEAD, dtype=dtype)
    v_active = torch.randn(batch, kvh, S, D_HEAD, dtype=dtype)
    # The pool has more blocks than the table, so the order of the table
    # entries matters.
    pool = batch * num_blocks + 4
    k_cache = torch.randn(pool, kvh, BLOCK_LEN, D_HEAD, dtype=dtype)
    v_cache = torch.randn(pool, kvh, BLOCK_LEN, D_HEAD, dtype=dtype)
    table = torch.randperm(pool)[: batch * num_blocks].to(torch.int32)
    table = table.view(batch, num_blocks)
    table[:, used_blocks:] = -1
    # Sequence b is 7 * b tokens shorter than sequence 0.
    positions = torch.tensor([[pos - 7 * b] for b in range(batch)], dtype=torch.int32)
    assert int(positions.max()) < used_blocks * BLOCK_LEN
    scale = D_HEAD**-0.5

    expected = _reference(
        q, k_active, v_active, k_cache, v_cache, table, positions, scale, window
    )
    actual = attention_decode_prenormed(
        q, k_active, v_active, k_cache, v_cache, table, positions, scale, window
    )
    assert actual.shape == (batch, hq, D_HEAD, S)
    assert actual.dtype == dtype
    # The result is rounded to BF16 one time: allow 2 BF16 ULPs of the output.
    torch.testing.assert_close(actual.float(), expected, rtol=1.6e-2, atol=1.6e-2)


class _FakeTPGroup:
    """One rank, no process group. The attention calls no collective at TP 1."""

    world_size = 1
    rank_in_group = 0
    device_group = None


def _attention(monkeypatch, layer_idx: int):
    model = src_module("model")
    monkeypatch.setattr(model, "get_tp_group", lambda: _FakeTPGroup())
    cfg = src_config(hf_config_from_dict(TINY_CONFIG))
    torch.manual_seed(0)
    attn = model.Olmo3Attention(cfg, layer_idx=layer_idx)
    with torch.no_grad():
        for param in attn.parameters():
            param.copy_(torch.randn_like(param) * 0.05)
        attn.q_norm.weight.fill_(1.0)
        attn.k_norm.weight.fill_(1.0)
    rotary = model.Olmo3RotaryEmbedding(cfg, cfg.layer_types[layer_idx])
    return cfg, attn, rotary


def _metadata(layer_idx, tokens, slot_mapping, block_table):
    return {
        f"layers.{layer_idx}.self_attn": {
            "max_query_len": tokens,
            "decode_token_threshold": 1,
            "slot_mapping": slot_mapping,
            "block_size": BLOCK_LEN,
            "block_table_tensor": block_table,
            "cached_seq_len": None,
            "kv_segment_size": None,
        }
    }


@pytest.mark.parametrize("layer_idx", [0, 3], ids=["sliding", "full"])
def test_kv_write_redirects_pad_slots(monkeypatch, layer_idx):
    """Padding slots (-1) never overwrite a block of a live sequence."""
    cfg, attn, rotary = _attention(monkeypatch, layer_idx)
    num_blocks = 4
    sentinel = 7.0
    shape = (num_blocks, cfg.num_key_value_heads, BLOCK_LEN, cfg.head_dim)
    attn.k_cache = torch.full(shape, sentinel, dtype=torch.bfloat16)
    attn.v_cache = torch.full(shape, sentinel, dtype=torch.bfloat16)

    # Prefill: 40 real tokens in blocks 1 and 2 (slots 32..71), then 24 padding
    # tokens with slot -1. Block 3 holds no token of this sequence.
    real, pad = 40, 24
    tokens = real + pad
    slot_mapping = torch.cat([torch.arange(32, 32 + real), torch.full((pad,), -1)]).to(
        torch.int64
    )
    block_table = torch.tensor([[1, 2, 3, 0]], dtype=torch.int32)
    positions = torch.arange(tokens, dtype=torch.int32)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)
    hidden = torch.randn(tokens, cfg.hidden_size, dtype=torch.bfloat16)
    with torch.no_grad():
        out = attn(
            hidden,
            positions,
            (cos, sin),
            _metadata(layer_idx, tokens, slot_mapping, block_table),
        )
    assert out.shape == (tokens, cfg.hidden_size)
    assert torch.isfinite(out).all()

    def written(cache):
        return cache != sentinel

    for cache in (attn.k_cache, attn.v_cache):
        # Block 1 is full, block 2 has the last 8 real tokens.
        assert written(cache[1]).all()
        assert written(cache[2][:, :8]).all()
        assert not written(cache[2][:, 8:]).any()
        # The padding writes go to block 0, never to block 3.
        assert not written(cache[3]).any()
        assert written(cache[0][:, 0]).all()

    # Decode: two sequences, the second is a padding row (slot -1).
    k_before = attn.k_cache.clone()
    v_before = attn.v_cache.clone()
    decode_slots = torch.tensor([32 + real, -1], dtype=torch.int64)
    decode_table = torch.tensor([[1, 2, 3, 0], [0, 0, 0, 0]], dtype=torch.int32)
    decode_pos = torch.tensor([real, 0], dtype=torch.int32)
    cos, sin = rotary(decode_pos, device=torch.device("cpu"), dtype=torch.float32)
    hidden = torch.randn(2, cfg.hidden_size, dtype=torch.bfloat16)
    with torch.no_grad():
        out = attn(
            hidden,
            decode_pos,
            (cos, sin),
            _metadata(layer_idx, 1, decode_slots, decode_table),
        )
    assert out.shape == (2, cfg.hidden_size)
    assert torch.isfinite(out[0]).all()
    for cache, before in ((attn.k_cache, k_before), (attn.v_cache, v_before)):
        changed = (cache != before).any(dim=(1, 2, 3))
        # Slot 72 (block 2, offset 8) is the new token; block 0 takes the pad.
        assert written(cache[2][:, 8]).all()
        assert not changed[1] and not changed[3]
        assert not written(cache[3]).any()
