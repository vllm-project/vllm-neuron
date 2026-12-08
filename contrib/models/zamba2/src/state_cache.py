# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mamba2 recurrent state in the first block of a paged KV cache.

Every cache layer of the model has the same spec: the KV heads of one rank,
each of the padded attention head size (see ``model.get_kv_spec``). The
attention of each hybrid layer and the mixer of each layer therefore share one
cache group and one block table. vLLM gives each layer a K and a V tensor of
the shape ``[num_blocks, heads, block_size, head_size]``. The scheduler gives
each request its own blocks, and padding the null block 0.

A mixer keeps the state of a request in the first block of the request:

- The K block holds the high part ``hi = s.to(bfloat16)`` of the FP32 SSM
  state ``s`` (``[heads, d_state, head_dim]`` of one rank), then the BF16 conv
  state (``[conv_channels, d_conv - 1]``, the last mixer inputs before the
  conv, oldest first).
- The V block holds the low part ``lo = (s - hi).to(bfloat16)``. For a BF16
  cache, ``hi + lo`` keeps about 16 mantissa bits of each FP32 value.

The rest of each block is zero. Each write replaces whole blocks.
"""

import math

import torch
from torch import Tensor

from vllm_neuron.model.kv_cache import mamba_state_page_ids

# Block sizes are multiples of this value.
BLOCK_SIZE_STEP = 32


def block_cells(num_kv_heads: int, block_size: int, head_size: int) -> int:
    """Return the value count of one K (or V) cache block."""
    return num_kv_heads * block_size * head_size


def state_fits(
    ssm_cells: int,
    conv_cells: int,
    num_kv_heads: int,
    block_size: int,
    head_size: int,
) -> bool:
    """Return True if the state of one request fits in one K and one V block.

    Example:
        >>> # Zamba2-7B at TP 8: 14 heads x 64 x 64 SSM values, 1024 x 3 conv
        >>> state_fits(57344, 3072, num_kv_heads=4, block_size=64, head_size=256)
        True
        >>> state_fits(57344, 3072, num_kv_heads=4, block_size=32, head_size=256)
        False
    """
    return ssm_cells + conv_cells <= block_cells(num_kv_heads, block_size, head_size)


def min_block_size(
    ssm_cells: int, conv_cells: int, num_kv_heads: int, head_size: int
) -> int:
    """Return the smallest block size, a multiple of 32, that holds the state.

    Example:
        >>> min_block_size(57344, 3072, num_kv_heads=4, head_size=256)
        64
    """
    per_token = num_kv_heads * head_size
    tokens = math.ceil((ssm_cells + conv_cells) / per_token)
    return BLOCK_SIZE_STEP * math.ceil(tokens / BLOCK_SIZE_STEP)


def state_block_ids(block_table: Tensor, num_blocks: int) -> Tensor:
    """Return the state block of each block-table row.

    The state block is the first block of the row. A padding row (block -1
    or the null block 0) and an out-of-range block give the null block 0.

    Args:
        block_table: ``[rows, max_blocks]`` block table of the layer.
        num_blocks: Block count of the cache.

    Returns:
        ``[rows]`` int64 block ids.

    Example:
        >>> state_block_ids(torch.tensor([[3, 4], [-1, -1], [9, 2]]), 8).tolist()
        [3, 0, 0]
    """
    return mamba_state_page_ids(block_table[:, :1], num_blocks)[:, 0].to(torch.long)


def read_state(
    k_cache: Tensor,
    v_cache: Tensor,
    blocks: Tensor,
    ssm_cells: int,
    conv_shape: tuple[int, int],
) -> tuple[Tensor, Tensor]:
    """Read the states of ``blocks``.

    Args:
        k_cache: ``[num_blocks, heads, block_size, head_size]`` cache.
        v_cache: The V cache, with the shape of ``k_cache``.
        blocks: ``[n]`` state blocks.
        ssm_cells: Value count of the SSM state of one request.
        conv_shape: ``(conv_channels, d_conv - 1)`` of one request.

    Returns:
        ``(ssm, conv)``: the FP32 SSM states ``[n, ssm_cells]`` and the conv
        states ``[n, conv_channels, d_conv - 1]`` in the cache dtype.
    """
    n = blocks.shape[0]
    k = torch.index_select(k_cache, 0, blocks).reshape(n, -1)
    v = torch.index_select(v_cache, 0, blocks).reshape(n, -1)
    ssm = k[:, :ssm_cells].to(torch.float32) + v[:, :ssm_cells].to(torch.float32)
    conv = k[:, ssm_cells : ssm_cells + math.prod(conv_shape)]
    return ssm, conv.reshape(n, *conv_shape)


def write_state(
    k_cache: Tensor,
    v_cache: Tensor,
    blocks: Tensor,
    ssm: Tensor,
    conv: Tensor,
) -> None:
    """Write the states of ``blocks``. Each write replaces the whole block.

    Args:
        k_cache: ``[num_blocks, heads, block_size, head_size]`` cache.
        v_cache: The V cache, with the shape of ``k_cache``.
        blocks: ``[n]`` state blocks.
        ssm: ``[n, ssm_cells]`` FP32 SSM states.
        conv: ``[n, conv_channels, d_conv - 1]`` conv states.
    """
    n = blocks.shape[0]
    block_shape = tuple(k_cache.shape[1:])
    cells = math.prod(block_shape)
    ssm = ssm.reshape(n, -1).to(torch.float32)
    hi = ssm.to(k_cache.dtype)
    lo = (ssm - hi.to(torch.float32)).to(v_cache.dtype)
    k_flat = torch.cat([hi, conv.reshape(n, -1).to(k_cache.dtype)], dim=1)
    k_flat = torch.nn.functional.pad(k_flat, (0, cells - k_flat.shape[1]))
    v_flat = torch.nn.functional.pad(lo, (0, cells - lo.shape[1]))
    k_cache.index_put_((blocks,), k_flat.reshape((n,) + block_shape))
    v_cache.index_put_((blocks,), v_flat.reshape((n,) + block_shape))
