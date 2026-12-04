# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mamba-1 recurrent state in the first block of a paged KV cache.

vLLM gives each mixer layer one paged cache, a K tensor and a V tensor of the
shape ``[num_blocks, heads, STATE_BLOCK_SIZE, STATE_HEAD_SIZE]``. The
scheduler gives each request its own blocks, and the null block 0 to padding.
The mixer keeps the state of a request in the first block of the request:

- The float32 values ``[ssm_state | conv_state]`` are flattened and padded to
  the size of one block.
- The K block holds the high part ``hi = x.to(cache dtype)``, and the V block
  holds the low part ``lo = (x - hi).to(cache dtype)``. For a BF16 cache,
  ``hi + lo`` keeps about 16 mantissa bits of each float32 value.

The SSM state has the shape ``[channels, state_size]``, and the conv state
(the last ``conv_kernel - 1`` mixer inputs) has the shape
``[conv_kernel - 1, channels]``. ``channels`` is the channel count of one TP
rank.
"""

import math

import torch
from torch import Tensor

from vllm_neuron.model.kv_cache import mamba_state_page_ids

# Tokens per cache block and the head size of the state cache. The state
# layout needs this block size (pass --block-size 32).
STATE_BLOCK_SIZE = 32
STATE_HEAD_SIZE = 128


def state_cells(channels: int, state_size: int, conv_kernel: int) -> int:
    """Return the float32 value count of the state of one request and rank."""
    return channels * (state_size + conv_kernel - 1)


def state_cache_heads(channels: int, state_size: int, conv_kernel: int) -> int:
    """Return the head count of a cache block that holds one state.

    Example:
        >>> state_cache_heads(1024, 16, 4)  # falcon-mamba-7b at TP 8
        5
    """
    per_head = STATE_BLOCK_SIZE * STATE_HEAD_SIZE
    return math.ceil(state_cells(channels, state_size, conv_kernel) / per_head)


def state_block_ids(block_table: Tensor, num_blocks: int) -> Tensor:
    """Return the state block of each block-table row.

    The state block is the first block of the row. A padding row (block -1
    or the null block 0) and an out-of-range block give the null block 0.

    Args:
        block_table: [rows, max_blocks] block table of the layer.
        num_blocks: Block count of the cache.

    Returns:
        [rows] int64 block ids.

    Example:
        >>> state_block_ids(torch.tensor([[3, 4], [-1, -1], [9, 2]]), 8).tolist()
        [3, 0, 0]
    """
    return mamba_state_page_ids(block_table[:, :1], num_blocks)[:, 0].to(torch.long)


def read_state(
    k_cache: Tensor,
    v_cache: Tensor,
    blocks: Tensor,
    channels: int,
    state_size: int,
    conv_kernel: int,
) -> tuple[Tensor, Tensor]:
    """Read the states of ``blocks``.

    Args:
        k_cache: [num_blocks, heads, block_size, head_size] high parts.
        v_cache: The low parts, with the shape of ``k_cache``.
        blocks: [n] state blocks.
        channels: Channel count of one rank.
        state_size: SSM state size.
        conv_kernel: Conv kernel width.

    Returns:
        ``(ssm, conv)``: float32 tensors of the shapes [n, channels,
        state_size] and [n, conv_kernel - 1, channels].
    """
    n = blocks.shape[0]
    hi = torch.index_select(k_cache, 0, blocks).reshape(n, -1)
    lo = torch.index_select(v_cache, 0, blocks).reshape(n, -1)
    flat = hi.to(torch.float32) + lo.to(torch.float32)
    ssm_cells = channels * state_size
    conv_cells = channels * (conv_kernel - 1)
    ssm = flat[:, :ssm_cells].reshape(n, channels, state_size)
    conv = flat[:, ssm_cells : ssm_cells + conv_cells]
    return ssm, conv.reshape(n, conv_kernel - 1, channels)


def write_state(
    k_cache: Tensor,
    v_cache: Tensor,
    blocks: Tensor,
    ssm: Tensor,
    conv: Tensor,
) -> None:
    """Write the states of ``blocks``. Each write replaces the whole block.

    Args:
        k_cache: [num_blocks, heads, block_size, head_size] high parts.
        v_cache: The low parts, with the shape of ``k_cache``.
        blocks: [n] state blocks.
        ssm: [n, channels, state_size] SSM states.
        conv: [n, conv_kernel - 1, channels] conv states.
    """
    n = blocks.shape[0]
    block_shape = tuple(k_cache.shape[1:])
    flat = torch.cat(
        [ssm.reshape(n, -1).to(torch.float32), conv.reshape(n, -1).to(torch.float32)],
        dim=1,
    )
    flat = torch.nn.functional.pad(flat, (0, math.prod(block_shape) - flat.shape[1]))
    hi = flat.to(k_cache.dtype)
    lo = (flat - hi.to(torch.float32)).to(v_cache.dtype)
    k_cache.index_put_((blocks,), hi.reshape((n,) + block_shape))
    v_cache.index_put_((blocks,), lo.reshape((n,) + block_shape))
