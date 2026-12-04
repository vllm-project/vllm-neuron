# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tests of the state layout in the paged cache (``src/state_cache.py``, CPU).

1. ``test_state_cache_heads``: the head count of one block for
   falcon-mamba-7b at TP 1, 2, 4, 8 and 16.
2. ``test_write_read_round_trip``: a float32 state comes back from a BF16 K/V
   block pair with a relative error of at most 2**-16.
3. ``test_state_block_ids``: the state block is the first block of a row; a
   padding row (-1 or the null block 0) and an out-of-range block give the
   null block 0.
4. ``test_padding_rows_write_the_null_block``: a decode batch with padding
   rows writes only the blocks of its real rows and the null block.
5. ``test_write_replaces_the_whole_block``: a write leaves no value of an
   earlier state in the block.

Run with:
    VLLM_NEURON_CPU_MODE=1 \\
        pytest contrib/models/falcon_mamba/test/unit/test_state_cache.py -v
"""

import pytest
import torch

from _local_src import src_module

C, N, K = 128, 16, 4


def _cache(num_blocks: int = 6, heads: int | None = None):
    sc = src_module("state_cache")
    heads = heads or sc.state_cache_heads(C, N, K)
    shape = (num_blocks, heads, sc.STATE_BLOCK_SIZE, sc.STATE_HEAD_SIZE)
    return torch.zeros(shape, dtype=torch.bfloat16), torch.zeros(
        shape, dtype=torch.bfloat16
    )


@pytest.mark.parametrize("tp_size, heads", [(1, 38), (2, 19), (4, 10), (8, 5), (16, 3)])
def test_state_cache_heads(tp_size: int, heads: int):
    assert src_module("state_cache").state_cache_heads(8192 // tp_size, 16, 4) == heads


def test_write_read_round_trip():
    sc = src_module("state_cache")
    k_cache, v_cache = _cache()
    torch.manual_seed(0)
    ssm = torch.randn(2, C, N) * torch.logspace(-3, 2, N)
    conv = torch.randn(2, K - 1, C)
    blocks = torch.tensor([3, 1])
    sc.write_state(k_cache, v_cache, blocks, ssm, conv)
    ssm_back, conv_back = sc.read_state(k_cache, v_cache, blocks, C, N, K)
    assert ssm_back.dtype == torch.float32 and conv_back.dtype == torch.float32
    assert ssm_back.shape == ssm.shape and conv_back.shape == conv.shape
    for got, want in ((ssm_back, ssm), (conv_back, conv)):
        rel = ((got - want).abs() / want.abs().clamp(min=1e-30)).max().item()
        assert rel <= 2.0**-16, f"relative round-trip error {rel:.3e}"
    # The high part alone is the BF16 value, so the low part adds precision.
    hi_only = k_cache[3].reshape(-1)[: C * N].float().reshape(C, N)
    assert (hi_only - ssm[0]).abs().max() > (ssm_back[0] - ssm[0]).abs().max()


def test_state_block_ids():
    sc = src_module("state_cache")
    table = torch.tensor([[4, 5], [-1, -1], [0, 0], [7, 2], [2, 3]], dtype=torch.int32)
    ids = sc.state_block_ids(table, num_blocks=6)
    assert ids.dtype == torch.int64
    assert ids.tolist() == [4, 0, 0, 0, 2]


def test_padding_rows_write_the_null_block():
    """Padding rows map to block 0. The real rows keep their own blocks."""
    sc = src_module("state_cache")
    k_cache, v_cache = _cache()
    table = torch.tensor([[2, 3], [-1, -1], [5, 1], [-1, -1]], dtype=torch.int32)
    blocks = sc.state_block_ids(table, k_cache.shape[0])
    ssm = torch.arange(4, dtype=torch.float32)[:, None, None] + 1 + torch.zeros(4, C, N)
    conv = torch.ones(4, K - 1, C)
    sc.write_state(k_cache, v_cache, blocks, ssm, conv)
    touched = {i for i in range(k_cache.shape[0]) if k_cache[i].abs().sum() > 0}
    assert touched == {0, 2, 5}
    ssm_back, _ = sc.read_state(k_cache, v_cache, torch.tensor([2, 5]), C, N, K)
    assert torch.equal(ssm_back[0], ssm[0])
    assert torch.equal(ssm_back[1], ssm[2])


def test_write_replaces_the_whole_block():
    sc = src_module("state_cache")
    k_cache, v_cache = _cache()
    k_cache.fill_(7.0)
    v_cache.fill_(7.0)
    blocks = torch.tensor([1])
    sc.write_state(
        k_cache, v_cache, blocks, torch.ones(1, C, N), torch.ones(1, K - 1, C)
    )
    cells = C * (N + K - 1)
    assert torch.equal(
        k_cache[1].reshape(-1)[:cells], torch.ones(cells, dtype=torch.bfloat16)
    )
    assert k_cache[1].reshape(-1)[cells:].abs().sum() == 0
    assert v_cache[1].abs().sum() == 0
    assert torch.all(k_cache[2] == 7.0)
