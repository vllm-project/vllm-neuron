# SPDX-License-Identifier: Apache-2.0
"""Vision block packing for the optimized Muse-Glimmer path.

Model-local copy of ``ffd_pack_images`` with the ``one_item_per_block`` /
``group_ids`` mode that the on-device encoder cache layout needs (one
multimodal item per cache block, a video's frames packed into the video's own
block run). The shared ``vllm_neuron.utils.ffd_packing.ffd_pack_images`` does
not have that mode, so the model keeps its own copy.
"""

from __future__ import annotations

import math

from vllm_neuron.utils.ffd_packing import BlockAssignment


def ffd_pack_images(
    tokens_per_image: list[int],
    block_size: int,
    num_blocks: int,
    one_item_per_block: bool = False,
    group_ids: list[int] | None = None,
) -> BlockAssignment:
    """Assign images to blocks using First Fit Decreasing.

    Sorts images by token count (descending) and greedily assigns each
    to the first block with enough remaining capacity.

    Args:
        tokens_per_image: Token count for each image.
        block_size: Max tokens per block.
        num_blocks: Number of available blocks.
        one_item_per_block: If True, each group gets its own dedicated
            block(s) — no cross-group sharing. Each item must fit within
            one block (raises otherwise); a group's items pack densely
            across the group's block run. Used by on-device encoder cache
            (one mm_item per block — no cross-item sharing).
        group_ids: Only with one_item_per_block. Items sharing a group id pack
            densely into that group's block run (e.g. a video's per-frame items
            share the video's blocks). Defaults to one group per item.

    Returns:
        BlockAssignment with image-to-block mapping.

    Raises:
        ValueError: If any image exceeds block_size or images don't fit.
    """
    if one_item_per_block:
        return _pack_one_item_per_block(
            tokens_per_image, block_size, num_blocks, group_ids
        )

    for i, t in enumerate(tokens_per_image):
        if t > block_size:
            raise ValueError(
                f"Image {i} has {t} tokens, exceeds block_size={block_size}"
            )

    sorted_indices = sorted(
        range(len(tokens_per_image)),
        key=lambda i: tokens_per_image[i],
        reverse=True,
    )

    bins: list[list[int]] = [[] for _ in range(num_blocks)]
    remaining = [block_size] * num_blocks

    for idx in sorted_indices:
        size = tokens_per_image[idx]
        placed = False
        for b in range(num_blocks):
            if remaining[b] >= size:
                bins[b].append(idx)
                remaining[b] -= size
                placed = True
                break
        if not placed:
            raise ValueError(
                f"Cannot fit image {idx} ({size} tokens) into {num_blocks} "
                f"blocks of size {block_size}. Increase num_blocks or block_size."
            )

    return BlockAssignment(bins=bins, num_blocks=num_blocks, block_size=block_size)


def _pack_one_item_per_block(
    tokens_per_image: list[int],
    block_size: int,
    num_blocks: int,
    group_ids: list[int] | None = None,
) -> BlockAssignment:
    """Pack items such that each group gets its own dedicated block(s).

    No cross-group sharing: a block only holds items from one group. Without
    group_ids each item is its own group (the original one-item-per-block).
    Each item must fit within one block (raises ValueError otherwise); a group
    spans multiple blocks only by packing whole items densely (used to split a
    video into per-frame items so its frames share a block run without ever
    mixing with another video's frames).

    Blocks are assigned sequentially in item input order (no descending sort).
    This simplifies write_block_ids construction: the caller can flatten
    per-item cache block IDs in the same item order and get a 1:1 mapping
    between VE output block index and cache block index, without needing to
    reverse-map through the assignment.
    """
    if group_ids is None:
        group_ids = list(range(len(tokens_per_image)))

    # Each item must fit within one block: a single image/frame cannot be split
    # across blocks or its block-local attention breaks.
    for i, t in enumerate(tokens_per_image):
        if t > block_size:
            raise ValueError(
                f"Item {i} has {t} tokens, exceeds block_size={block_size}. "
                f"A single image/frame must fit within one block so its attention "
                f"stays complete (different blocks do not attend to each other). "
                f"Increase block_size or the vision bucket."
            )

    bins: list[list[int]] = [[] for _ in range(num_blocks)]
    block_cursor = 0
    prev_group: int | None = None
    remaining = 0

    for idx, tokens in enumerate(tokens_per_image):
        # A new group, or an item that no longer fits, starts a fresh block. Each
        # item is guaranteed <= block_size (checked above); a group spans blocks
        # only by starting fresh blocks for items that don't fit. Items of the
        # same group pack densely.
        if group_ids[idx] != prev_group or remaining < tokens:
            blocks_needed = math.ceil(tokens / block_size)
            if block_cursor + blocks_needed > num_blocks:
                raise ValueError(
                    f"Cannot fit item {idx} ({tokens} tokens, needs "
                    f"{blocks_needed} blocks) starting at block {block_cursor} "
                    f"with only {num_blocks} total blocks. "
                    f"Increase num_blocks or block_size."
                )
            for b in range(block_cursor, block_cursor + blocks_needed):
                bins[b].append(idx)
            block_cursor += blocks_needed
            remaining = blocks_needed * block_size - tokens
            prev_group = group_ids[idx]
        else:
            bins[block_cursor - 1].append(idx)
            remaining -= tokens

    return BlockAssignment(bins=bins, num_blocks=num_blocks, block_size=block_size)
