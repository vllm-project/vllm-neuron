# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mamba-2 recurrent state in the first block of a paged KV cache.

Model Runner V2 of vLLM Neuron 0.32 keeps recurrent state pages only for a
model that also has an attention cache group, and Model Runner V1 has no
recurrent state cache. Mamba-2 has no attention, so each mixer declares one
ordinary paged cache (``LayerSpec``): a K tensor and a V tensor of the shape
``[num_blocks, heads, block_size, STATE_HEAD_SIZE]``. The scheduler gives each
request its own blocks, and the null block 0 to padding. The mixer keeps the
state of a request in the first block of the request:

- The float32 values ``[ssm_state | conv_state]`` of the rank are flattened
  and padded to the size of one block.
- The K block holds the high part ``hi = x.to(cache dtype)``, and the V block
  holds the low part ``lo = (x - hi).to(cache dtype)``. For a BF16 cache,
  ``hi + lo`` keeps about 16 mantissa bits of each float32 value.

The SSM state has the shape ``[heads, head_dim, state_size]``, and the conv
state (the last ``conv_kernel - 1`` inputs of the ``x``, ``B`` and ``C``
channels) has the shape ``[conv_dim, conv_kernel - 1]``. The head count and
``conv_dim`` are the ones of one TP rank.

Only the first block of a request holds data. With ``--block-size`` at least
the model length, each request takes one block.
"""

import math

import torch
from torch import Tensor

from vllm_neuron.model.kv_cache import mamba_state_page_ids

# The head size of the state cache.
STATE_HEAD_SIZE = 128


def state_cells(ssm_shape: tuple[int, ...], conv_shape: tuple[int, ...]) -> int:
    """Return the float32 value count of the state of one request and rank.

    Example:
        >>> state_cells((16, 64, 128), (1280, 3))  # Mamba-Codestral at TP 8
        134912
    """
    return math.prod(ssm_shape) + math.prod(conv_shape)


def state_cache_heads(cells: int, block_size: int) -> int:
    """Return the head count of a cache block that holds one state.

    Example:
        >>> state_cache_heads(134912, 2048)
        1
        >>> state_cache_heads(134912, 32)
        33
    """
    return math.ceil(cells / (block_size * STATE_HEAD_SIZE))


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
    ssm_shape: tuple[int, ...],
    conv_shape: tuple[int, ...],
) -> tuple[Tensor, Tensor]:
    """Read the states of ``blocks``.

    Args:
        k_cache: [num_blocks, heads, block_size, head_size] high parts.
        v_cache: The low parts, with the shape of ``k_cache``.
        blocks: [n] state blocks.
        ssm_shape: SSM state shape of one request.
        conv_shape: Conv state shape of one request.

    Returns:
        ``(conv, ssm)``: float32 tensors of the shapes [n, *conv_shape] and
        [n, *ssm_shape].
    """
    n = blocks.shape[0]
    hi = torch.index_select(k_cache, 0, blocks).reshape(n, -1)
    lo = torch.index_select(v_cache, 0, blocks).reshape(n, -1)
    flat = hi.to(torch.float32) + lo.to(torch.float32)
    ssm_cells = math.prod(ssm_shape)
    conv_cells = math.prod(conv_shape)
    ssm = flat[:, :ssm_cells].reshape(n, *ssm_shape)
    conv = flat[:, ssm_cells : ssm_cells + conv_cells].reshape(n, *conv_shape)
    return conv, ssm


def write_state(
    k_cache: Tensor,
    v_cache: Tensor,
    blocks: Tensor,
    conv: Tensor,
    ssm: Tensor,
) -> None:
    """Write the states of ``blocks``. Each write replaces the whole block.

    Args:
        k_cache: [num_blocks, heads, block_size, head_size] high parts.
        v_cache: The low parts, with the shape of ``k_cache``.
        blocks: [n] state blocks.
        conv: [n, *conv_shape] conv states.
        ssm: [n, *ssm_shape] SSM states.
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
