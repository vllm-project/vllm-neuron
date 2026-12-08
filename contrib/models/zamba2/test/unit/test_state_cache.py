# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The Mamba2 state layout in the paged cache (``src/state_cache.py``).

- The FP32 SSM state survives the BF16 K/V round trip to about 16 mantissa
  bits; the BF16 conv state is exact.
- A padding row (block -1 or the null block) and an out-of-range block read
  and write the null block 0.
- A write replaces the whole block and leaves the other blocks alone.
- The block-size arithmetic of the 7B geometry at TP 8.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/zamba2/test/unit/test_state_cache.py -v
"""

import torch

from _local_src import src_module

# The 7B geometry at TP 8: 14 heads of 64 x 64, 1024 conv channels x 3.
SSM_CELLS = 14 * 64 * 64
CONV_SHAPE = (1024, 3)
HEADS, BLOCK, HEAD = 4, 64, 256


def _cache(num_blocks: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (num_blocks, HEADS, BLOCK, HEAD)
    return torch.zeros(shape, dtype=torch.bfloat16), torch.zeros(
        shape, dtype=torch.bfloat16
    )


def test_block_size_arithmetic():
    sc = src_module("state_cache")
    conv = CONV_SHAPE[0] * CONV_SHAPE[1]
    assert sc.block_cells(HEADS, BLOCK, HEAD) == 65536
    assert sc.state_fits(SSM_CELLS, conv, HEADS, 64, HEAD)
    assert not sc.state_fits(SSM_CELLS, conv, HEADS, 32, HEAD)
    assert sc.min_block_size(SSM_CELLS, conv, HEADS, HEAD) == 64


def test_round_trip_keeps_16_bits():
    sc = src_module("state_cache")
    k, v = _cache()
    gen = torch.Generator().manual_seed(0)
    ssm = torch.randn(2, SSM_CELLS, generator=gen) * 3.0
    conv = torch.randn(2, *CONV_SHAPE, generator=gen).to(torch.bfloat16)
    blocks = torch.tensor([3, 1])
    sc.write_state(k, v, blocks, ssm, conv)
    got_ssm, got_conv = sc.read_state(k, v, blocks, SSM_CELLS, CONV_SHAPE)
    assert got_ssm.dtype == torch.float32
    assert got_conv.dtype == torch.bfloat16
    rel = ((got_ssm - ssm).abs() / ssm.abs().clamp(min=1e-6)).max()
    assert rel <= 2.0**-15, rel
    assert torch.equal(got_conv, conv)
    # BF16 alone keeps 8 bits: the low part matters.
    hi_only = ssm.to(torch.bfloat16).float()
    assert ((hi_only - ssm).abs() / ssm.abs().clamp(min=1e-6)).max() > 2.0**-10


def test_state_block_ids_map_padding_to_the_null_block():
    sc = src_module("state_cache")
    table = torch.tensor([[2, 4], [-1, -1], [0, 3], [9, 1]])
    assert sc.state_block_ids(table, 5).tolist() == [2, 0, 0, 0]


def test_write_replaces_whole_blocks_only():
    sc = src_module("state_cache")
    k, v = _cache()
    k.fill_(7.0)
    v.fill_(7.0)
    ssm = torch.ones(1, SSM_CELLS)
    conv = torch.full((1, *CONV_SHAPE), 2.0, dtype=torch.bfloat16)
    sc.write_state(k, v, torch.tensor([2]), ssm, conv)
    flat_k = k[2].reshape(-1)
    flat_v = v[2].reshape(-1)
    conv_end = SSM_CELLS + CONV_SHAPE[0] * CONV_SHAPE[1]
    assert torch.all(flat_k[:SSM_CELLS] == 1.0)
    assert torch.all(flat_k[SSM_CELLS:conv_end] == 2.0)
    assert not flat_k[conv_end:].any()
    assert not flat_v.any()  # 1.0 is exact in BF16: the low part is 0
    for other in (0, 1, 3, 4):
        assert torch.all(k[other] == 7.0) and torch.all(v[other] == 7.0)
