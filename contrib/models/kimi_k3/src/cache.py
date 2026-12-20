# SPDX-License-Identifier: Apache-2.0
"""Paged-cache helpers of Kimi-K3 (static shapes, null-block redirects).

Three caches live in the runner's paged KV memory, all as key-only
(``LayerSpec(key_only=True)``) caches that share the scheduler's block table:

* ``layers.{i}.self_attn`` of an MLA layer: one ``[c_kv | k_rot]`` row per token.
* ``layers.{i}.self_attn.indexer`` of a DSA layer: one indexer key per token.
* ``layers.{i}.self_attn`` of a KDA layer: one *state snapshot per block*. The
  block's ``block_size * head_size`` bf16 elements hold the recurrent state and
  the conv state after the last token written to that block, each fp32 value as
  a bf16 pair ``hi + lo`` (about 16 mantissa bits, :func:`snapshot_to_rows`).
  See ``kda.py`` for why this is correct under chunked prefill and prefix
  caching.

Invalid slots and block-table entries are redirected to block 0, the
scheduler's null block (``vllm_neuron.model.kv_cache.paged_slot_indices``).
"""

import torch

from vllm_neuron.model.kv_cache import paged_slot_indices

NULL_BLOCK = 0


def write_rows(cache: torch.Tensor, rows: torch.Tensor, slot_mapping: torch.Tensor):
    """Write one row per token into a ``[num_blocks, 1, block_size, D]`` cache."""
    num_blocks, _, block_size, _ = cache.shape
    blk, pos = paged_slot_indices(slot_mapping.to(torch.int64), block_size, num_blocks)
    head = torch.zeros_like(blk)
    cache.index_put_((blk, head, pos), rows.to(cache.dtype))


def safe_blocks(block_ids: torch.Tensor, num_blocks: int) -> torch.Tensor:
    """Redirect out-of-range block ids (padding, sentinels) to the null block."""
    block_ids = block_ids.to(torch.int64)
    bad = (block_ids < 0) | (block_ids >= num_blocks)
    return torch.where(bad, torch.full_like(block_ids, NULL_BLOCK), block_ids)


def gather_context(cache: torch.Tensor, block_table: torch.Tensor) -> torch.Tensor:
    """Return ``[B, max_blocks * block_size, D]``: every row of each request's blocks.

    Row ``j`` holds absolute position ``j`` of the request.
    """
    num_blocks, _, block_size, dim = cache.shape
    blocks = safe_blocks(block_table, num_blocks)  # [B, nb]
    rows = cache[blocks]  # [B, nb, 1, bs, D]
    b, nb = blocks.shape
    return rows.reshape(b, nb * block_size, dim)


def block_of_position(
    block_table_row: torch.Tensor, position: torch.Tensor, block_size: int, num_blocks: int
) -> torch.Tensor:
    """Physical blocks ``[B]`` holding ``position`` ``[B]`` (table ``[nb]`` or ``[B, nb]``)."""
    if block_table_row.dim() == 1:
        block_table_row = block_table_row.unsqueeze(0).expand(position.shape[0], -1)
    nb = block_table_row.shape[-1]
    col = torch.clamp(
        torch.div(position.to(torch.int64), block_size, rounding_mode="floor"), 0, nb - 1
    )
    blk = torch.gather(block_table_row.to(torch.int64), -1, col.unsqueeze(-1)).squeeze(-1)
    return safe_blocks(blk, num_blocks)


def snapshot_to_rows(snap: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
    """fp32 snapshots ``[B, N]`` -> full cache blocks ``[B, 1, bs, hs]``.

    A BF16 cache holds each value as a ``(hi, lo)`` pair, ``hi = bf16(x)``,
    ``lo = bf16(x - hi)``: ``hi + lo`` keeps about 16 mantissa bits, and the split
    uses arithmetic only (no dtype bitcast in the compiled graph). An fp32 cache
    holds the value itself. The rest of the block is zero.
    """
    b = snap.shape[0]
    _, heads, block_size, head_size = cache.shape
    x = snap.float()
    if cache.dtype == torch.float32:
        vals = x
    else:
        hi = x.to(cache.dtype)
        lo = (x - hi.float()).to(cache.dtype)
        vals = torch.cat([hi, lo], dim=1)
    pad = heads * block_size * head_size - vals.shape[1]
    vals = torch.cat([vals, vals.new_zeros(b, pad)], dim=1)
    return vals.view(b, heads, block_size, head_size)


def snapshot_from_rows(rows: torch.Tensor, numel_fp32: int) -> torch.Tensor:
    """Gathered cache blocks ``[B, bs * hs]`` -> fp32 snapshots ``[B, numel_fp32]``."""
    if rows.dtype == torch.float32:
        return rows[:, :numel_fp32]
    return rows[:, :numel_fp32].float() + rows[:, numel_fp32 : 2 * numel_fp32].float()
