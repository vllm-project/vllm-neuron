# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU layout helpers for the NVLM-D vision encoder.

The encoder puts one 448x448 tile in each attention block. These helpers split
the images of one call into encoder runs, select the encoder bucket of a run,
build the per-row attention bounds, and map the output rows of each image to
rows of the on-device encoder cache. They use torch only, so a CPU unit test
can call them without vLLM.
"""

from __future__ import annotations

import math

import torch


def blocks_for_bucket(bucket: int, block_size: int, dp_size: int) -> int:
    """Return the attention block count of an encoder bucket.

    The count is a multiple of ``dp_size``, so the DP scatter gives each DP
    rank the same number of blocks. This is ``compiled_block_count`` of
    ``vllm_neuron.model.neuron_config``, the block count of the compiled graph.

    Example:
        >>> blocks_for_bucket(9216, 1152, 8)
        8
    """
    return math.ceil(math.ceil(bucket / block_size) / dp_size) * dp_size


def max_tiles_per_run(buckets: list[int], block_size: int, dp_size: int) -> int:
    """Return the tiles that the largest encoder bucket holds.

    Raises:
        ValueError: There is no bucket.
    """
    if not buckets:
        raise ValueError(
            "encoder_neuron_config has no num_encoder_input_buckets. Set the "
            "buckets in raw rows, for example [9216] for 8 tiles of 1152 rows."
        )
    return blocks_for_bucket(max(buckets), block_size, dp_size)


def select_num_blocks(
    num_tiles: int, buckets: list[int], block_size: int, dp_size: int
) -> int:
    """Return the block count of the smallest bucket that holds ``num_tiles``.

    Raises:
        ValueError: If no bucket holds the tiles.

    Example:
        >>> select_num_blocks(3, [9216], 1152, 8)
        8
    """
    for bucket in sorted(buckets):
        nb = blocks_for_bucket(bucket, block_size, dp_size)
        if nb >= num_tiles:
            return nb
    largest = max(buckets) if buckets else 0
    raise ValueError(
        f"The request has {num_tiles} image tiles. The largest encoder bucket "
        f"({largest}) holds {blocks_for_bucket(largest, block_size, dp_size)} "
        f"tiles. Add a larger value to num_encoder_input_buckets, or send "
        f"fewer tiles."
    )


def encoder_runs(tiles_per_image: list[int], max_tiles: int) -> list[list[int]]:
    """Split images, in order, into encoder runs of at most ``max_tiles`` tiles.

    The model runner can give the images of several requests in one call, and
    one encoder run holds at most the tiles of the largest bucket.

    Args:
        tiles_per_image: The tile count of each image.
        max_tiles: The tiles of the largest encoder bucket.

    Returns:
        The image indices of each run.

    Raises:
        ValueError: An image has more tiles than the largest bucket.

    Example:
        >>> encoder_runs([3, 7, 1], 8)
        [[0], [1, 2]]
    """
    runs: list[list[int]] = []
    run_tiles = 0
    for index, tiles in enumerate(tiles_per_image):
        if tiles > max_tiles:
            raise ValueError(
                f"An image has {tiles} tiles. The largest encoder bucket holds "
                f"{max_tiles}. Decrease max_dynamic_patch, or add a larger "
                "encoder bucket."
            )
        if runs and run_tiles + tiles <= max_tiles:
            runs[-1].append(index)
            run_tiles += tiles
        else:
            runs.append([index])
            run_tiles = tiles
    return runs


def build_tile_bounds(
    num_tiles: int, num_blocks: int, block_size: int, num_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the per-row attention bounds for one tile in each block.

    A real row of a real tile attends rows ``[0, num_rows)`` of its block. A
    pad row, and each row of a pad block, gets ``[0, 0)``.

    Returns:
        ``(bound_min, bound_max)``, each ``[num_blocks, block_size, 1]`` int32.
    """
    if num_rows > block_size:
        raise ValueError(
            f"A tile has {num_rows} rows, but encoder_attention_block_size is "
            f"{block_size}. Set encoder_attention_block_size to "
            f"{math.ceil(num_rows / 128) * 128} or more."
        )
    bound_min = torch.zeros(num_blocks, block_size, 1, dtype=torch.int32)
    bound_max = torch.zeros(num_blocks, block_size, 1, dtype=torch.int32)
    bound_max[:num_tiles, :num_rows, 0] = num_rows
    return bound_min, bound_max


def dense_tokens_per_block(num_tokens: int, cache_block_size: int) -> list[int]:
    """Return the real rows of each cache block of one image, packed densely.

    The image fills ``ceil(num_tokens / cache_block_size)`` blocks in token
    order; the last block can be partial. This is the layout of
    ``EncoderCacheBlocks.dense_tokens_per_block`` of the plugin.

    Example:
        >>> dense_tokens_per_block(768, 1152), dense_tokens_per_block(1792, 1152)
        ([768], [1152, 640])
    """
    count = math.ceil(num_tokens / cache_block_size)
    return [
        min(cache_block_size, num_tokens - j * cache_block_size) for j in range(count)
    ]


def image_cache_rows(
    block_ids: list[int], num_tokens: int, cache_block_size: int
) -> torch.Tensor:
    """Return the flat cache rows of one image whose blocks are ``block_ids``.

    Row ``j`` of the image goes to block ``block_ids[j // cache_block_size]``
    at offset ``j % cache_block_size``. The model runner reads the same rows
    (``encoder_cache_item_rows``), and it reads only the real rows of each
    block.

    Returns:
        ``[num_tokens]`` int64 (``block_id * cache_block_size + offset``).

    Example:
        >>> image_cache_rows([2], 3, 1152).tolist()
        [2304, 2305, 2306]
    """
    if len(block_ids) != math.ceil(num_tokens / cache_block_size):
        raise ValueError(
            f"An image of {num_tokens} rows needs "
            f"{math.ceil(num_tokens / cache_block_size)} cache blocks of "
            f"{cache_block_size}, got {len(block_ids)}."
        )
    token = torch.arange(num_tokens, dtype=torch.int64)
    block = torch.as_tensor(block_ids, dtype=torch.int64)[token // cache_block_size]
    return block * cache_block_size + token % cache_block_size


def build_write_indices(
    image_rows: list[torch.Tensor],
    num_tiles: int,
    num_blocks: int,
    tokens_per_tile: int,
    cache_block_size: int,
    scratch_block_id: int,
) -> torch.Tensor:
    """Map each encoder output row of a run to a flat encoder cache row.

    The encoder writes ``tokens_per_tile`` rows for each attention block, in
    block order. The rows of the real tiles are the rows of the images in
    order (``image_rows``). The rows of the pad blocks go to the scratch block,
    which no image owns.

    Args:
        image_rows: For each image of the run, its flat cache rows.
        num_tiles: The real tiles of the run.
        num_blocks: The attention block count of the bucket.
        tokens_per_tile: The output rows of one tile (256).
        cache_block_size: The rows in one cache block.
        scratch_block_id: The cache block for the rows of the pad blocks.

    Returns:
        ``[num_blocks * tokens_per_tile]`` int64 flat cache rows.
    """
    rows = list(image_rows)
    num_real = sum(int(r.numel()) for r in rows)
    if num_real != num_tiles * tokens_per_tile:
        raise ValueError(
            f"The images of the run have {num_real} rows, but {num_tiles} tiles "
            f"give {num_tiles * tokens_per_tile}."
        )
    num_pad = num_blocks - num_tiles
    if num_pad < 0:
        raise ValueError(f"{num_tiles} tiles do not fit in {num_blocks} blocks.")
    if num_pad:
        pad_rows = num_pad * tokens_per_tile
        rows.append(
            scratch_block_id * cache_block_size
            + torch.arange(pad_rows, dtype=torch.int64) % cache_block_size
        )
    return torch.cat(rows)


def split_tiles_per_item(image_num_patches: torch.Tensor | list[int]) -> list[int]:
    """Return the tile count of each image as a list of int."""
    if isinstance(image_num_patches, torch.Tensor):
        return [int(n) for n in image_num_patches.flatten().tolist()]
    return [int(n) for n in image_num_patches]
