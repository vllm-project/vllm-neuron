# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the batch-sharded decode attention dispatch (``src/attn_tkg_bs.py``).

    pip install -e contrib/models/mistral
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/mistral/test/unit/test_attn_tkg_bs.py -v
"""

import pytest
import torch

pytest.importorskip("vllm")

from mistral_neuron import attn_tkg_bs as bs  # noqa: E402

GUARD = dict(
    enabled=True,
    B=8,
    S_tkg=1,
    H=5120,
    q_heads=8,
    kv_heads=2,
    d_head=128,
    S_ctx=1024,
    block_len=32,
    lnc=2,
    x_dtype=torch.bfloat16,
    weight_dtype=torch.bfloat16,
    kv_dtype=torch.bfloat16,
    fp8_packed=False,
    has_k_scale=False,
    has_norm=True,
    attention_dp=1,
    dcp_size=1,
    kv_needs_a2a=False,
    on_device=True,
)


def test_switch_default_off(monkeypatch):
    monkeypatch.delenv("MISTRAL_ATTN_TKG_BATCH_SHARD", raising=False)
    assert not bs.attn_tkg_batch_shard()
    monkeypatch.setenv("MISTRAL_ATTN_TKG_BATCH_SHARD", "1")
    assert bs.attn_tkg_batch_shard()


def test_guard_matches_only_the_config():
    assert bs.use_batch_shard(**GUARD)
    for key, other in (
        ("enabled", False),
        ("B", 4),
        ("B", 16),
        ("S_ctx", 2048),
        ("block_len", 16),
        ("lnc", 1),
        ("kv_heads", 1),
        ("q_heads", 16),
        ("kv_dtype", torch.float8_e4m3fn),
        ("fp8_packed", True),
        ("has_norm", False),
        ("dcp_size", 2),
        ("on_device", False),
    ):
        assert not bs.use_batch_shard(**{**GUARD, key: other}), key


def test_resize_block_len_override():
    from vllm_neuron.functional.attention import attention_decode_mask as m

    # stock vLLM at LNC2 gives 4 (s_prior sharded); the batch-sharded kernel reads block 8
    assert bs.resize_block_len(32, 8, 8, 1, 1024, kv_heads=2) == 8
    assert bs.resize_block_len(32, 8, 8, 1, 1024, kv_heads=1) == 8
    assert m._resize_cache_block_len_for_attention_tkg_kernel(32, 32, 2, 128)[0] == 4


def test_torch_mask_is_stock_layout_at_block_8():
    from vllm_neuron.functional.attention.attention_decode_mask import (
        _build_block_kv_iota,
        _seq_pos_to_linear_idx,
    )

    pos = torch.tensor([[1023, 517, 37, 800, 1, 260, 700, 129]], dtype=torch.float32)
    mask = bs._torch_mask(pos, 8, 8, 1, 1024, 32)
    assert mask.shape == (1024, 8, 8, 1)
    iota = _build_block_kv_iota(1024, 8, "cpu", torch.float32).view(1024)
    for b in range(8):
        want = (iota < pos[0, b]).float()
        want[_seq_pos_to_linear_idx(1023, 8)] = 1.0
        assert torch.equal(mask[:, b, 0, 0], want)


def _kernel_table_reference(table, kv_heads, block_len, num_cache_blocks):
    """attention_tkg's own derivation for one fold per batch (resize, transpose, spread fill per core)."""
    rf = block_len // 8
    B, nblk = table.shape
    fb_n = B * kv_heads
    out = torch.zeros(128, fb_n, dtype=torch.int64)
    per_nc = fb_n // 2
    valid = min(per_nc, num_cache_blocks * kv_heads * rf // 128)
    for b in range(B):
        for h in range(kv_heads):
            fb = b * kv_heads + h
            for p in range(128):
                base = int(table[b, p // rf])
                if base < 0:
                    out[p, fb] = p + ((fb % per_nc) % valid) * 128
                else:
                    out[p, fb] = (base * kv_heads + h) * rf + p % rf
    return out


def test_kernel_block_table_matches_kernel_derivation():
    g = torch.Generator().manual_seed(0)
    table = torch.randperm(4521, generator=g)[: 8 * 32].view(8, 32).to(torch.int32)
    table[1, 17:] = -1
    table[4, 1:] = -1
    got = bs.build_kernel_block_table(table, kv_heads=2, block_len=32, num_cache_blocks=4521)
    assert got.shape == (128, 16) and got.dtype == torch.uint32
    want = _kernel_table_reference(table, 2, 32, 4521)
    assert torch.equal(got.to(torch.int64), want)
