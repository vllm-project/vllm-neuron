# SPDX-License-Identifier: Apache-2.0
"""First Fit Decreasing (FFD) bin packing of vision items into attention blocks.

This module has no model or vLLM imports, so request validation can use it
without loading a model package.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BlockAssignment:
    """Result of FFD bin packing: which images go in which blocks.

    Attributes:
        bins: bins[block_idx] = list of image indices assigned to that block.
        num_blocks: Total number of blocks.
        block_size: Max tokens per block.
    """

    bins: list[list[int]]
    num_blocks: int
    block_size: int


def ffd_pack_images(
    tokens_per_image: list[int],
    block_size: int,
    num_blocks: int,
) -> BlockAssignment:
    """Assign images to blocks using First Fit Decreasing.

    Sorts images by token count (descending) and greedily assigns each
    to the first block with enough remaining capacity.

    Args:
        tokens_per_image: Token count for each image.
        block_size: Max tokens per block.
        num_blocks: Number of available blocks.

    Returns:
        BlockAssignment with image-to-block mapping.

    Raises:
        ValueError: If any image exceeds block_size or images don't fit.
    """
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
