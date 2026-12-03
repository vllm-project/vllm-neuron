# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
R-4B anyres layout helpers (host side)
======================================

These helpers compute the anyres crop grid and the packed token order of one
image. They use only Python and torch, and they run on the host.

The packed order is the order of HF ``RModel.pack_image_features`` for the
``anyres`` aspect ratio mode:

1. The 729 tokens of the base crop (crop 0), in patch order.
2. The tokens of the grid crops, arranged as one ``(nph * 27, npw * 27)``
   feature map, cut to the original aspect ratio (unpad), in row-major order.
   One ``image_newline`` token follows each row.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def select_best_resolution(
    original_size: tuple[int, int], possible_resolutions: list[list[int]]
) -> tuple[int, int]:
    """Select the grid resolution with the most effective pixels.

    This is the same rule as HF ``select_best_resolution``. Ties go to the
    resolution with the fewest wasted pixels.

    Args:
        original_size: The image size as (height, width).
        possible_resolutions: The grid pinpoints as [height, width] pairs.

    Returns:
        The selected (height, width).

    Example:
        >>> select_best_resolution((480, 640), [[384, 768], [768, 768]])
        (768, 768)
    """
    original_height, original_width = original_size
    best_fit = None
    max_effective = 0
    min_wasted = float("inf")
    for height, width in possible_resolutions:
        scale = min(width / original_width, height / original_height)
        down_w = int(original_width * scale)
        down_h = int(original_height * scale)
        effective = min(down_w * down_h, original_width * original_height)
        wasted = (width * height) - effective
        if effective > max_effective or (
            effective == max_effective and wasted < min_wasted
        ):
            max_effective = effective
            min_wasted = wasted
            best_fit = (height, width)
    return best_fit


def unpad_bounds(
    original_size: tuple[int, int], current_height: int, current_width: int
) -> tuple[int, int, int, int]:
    """Return the kept row and column ranges of HF ``unpad_image``.

    Args:
        original_size: The image size as (height, width).
        current_height: The feature map height (nph * 27).
        current_width: The feature map width (npw * 27).

    Returns:
        (row_start, row_end, col_start, col_end). The end values are exclusive.

    Example:
        >>> unpad_bounds((480, 640), 54, 54)
        (7, 47, 0, 54)
    """
    original_height, original_width = original_size
    original_ratio = original_width / original_height
    current_ratio = current_width / current_height
    if original_ratio > current_ratio:
        scale = current_width / original_width
        new_height = int(round(original_height * scale, 7))
        pad = (current_height - new_height) // 2
        return pad, current_height - pad, 0, current_width
    scale = current_height / original_height
    new_width = int(round(original_width * scale, 7))
    pad = (current_width - new_width) // 2
    return 0, current_height, pad, current_width - pad


@dataclass(frozen=True)
class AnyresLayout:
    """The anyres layout of one image.

    Attributes:
        grid_h: The number of crop rows (nph).
        grid_w: The number of crop columns (npw).
        num_crops: 1 + grid_h * grid_w (the base crop and the grid crops).
        row_start, row_end, col_start, col_end: The unpad ranges in the
            (grid_h * side, grid_w * side) feature map.
        num_tokens: The packed embedding token count.
    """

    grid_h: int
    grid_w: int
    num_crops: int
    row_start: int
    row_end: int
    col_start: int
    col_end: int
    num_tokens: int


def compute_anyres_layout(
    image_size: tuple[int, int],
    pinpoints: list[list[int]],
    tile_size: int,
    patches_per_side: int,
) -> AnyresLayout:
    """Compute the anyres layout of one image.

    Args:
        image_size: The original image size as (height, width).
        pinpoints: The grid pinpoints as [height, width] pairs.
        tile_size: The crop size in pixels (384 for R-4B).
        patches_per_side: The patch tokens on one side of a crop (27).

    Returns:
        The AnyresLayout.

    Example:
        >>> compute_anyres_layout((480, 640), [[768, 768]], 384, 27).num_tokens
        2929
    """
    best_h, best_w = select_best_resolution(image_size, pinpoints)
    grid_h, grid_w = best_h // tile_size, best_w // tile_size
    cur_h, cur_w = grid_h * patches_per_side, grid_w * patches_per_side
    r0, r1, c0, c1 = unpad_bounds(image_size, cur_h, cur_w)
    num_tokens = patches_per_side**2 + (r1 - r0) * (c1 - c0 + 1)
    return AnyresLayout(
        grid_h=grid_h,
        grid_w=grid_w,
        num_crops=1 + grid_h * grid_w,
        row_start=r0,
        row_end=r1,
        col_start=c0,
        col_end=c1,
        num_tokens=num_tokens,
    )


def packed_source_rows(
    layout: AnyresLayout,
    first_block: int,
    block_size: int,
    patches_per_side: int,
    newline_row: int,
) -> torch.Tensor:
    """Return the source row of each packed token of one image.

    The crops of the image sit in consecutive encoder blocks. Crop k is in
    block ``first_block + k``, and its patch token t is in row
    ``(first_block + k) * block_size + t`` of the flat projected tensor.

    Args:
        layout: The AnyresLayout of the image.
        first_block: The encoder block of crop 0.
        block_size: The encoder attention block size.
        patches_per_side: The patch tokens on one side of a crop (27).
        newline_row: The flat row index of the image_newline embedding.

    Returns:
        An int64 tensor of shape [layout.num_tokens].

    Example:
        >>> lay = compute_anyres_layout((384, 768), [[384, 768]], 384, 27)
        >>> packed_source_rows(lay, 0, 768, 27, 10**6).shape
        torch.Size([2214])
    """
    side = patches_per_side
    base = first_block * block_size + torch.arange(side * side, dtype=torch.int64)

    rows = torch.arange(layout.row_start, layout.row_end, dtype=torch.int64)
    cols = torch.arange(layout.col_start, layout.col_end, dtype=torch.int64)
    R = rows[:, None]
    C = cols[None, :]
    crop = 1 + (R // side) * layout.grid_w + (C // side)
    token = (R % side) * side + (C % side)
    grid = (first_block + crop) * block_size + token  # [rows, cols]
    newline = torch.full((grid.shape[0], 1), newline_row, dtype=torch.int64)
    grid = torch.cat([grid, newline], dim=1).reshape(-1)
    return torch.cat([base, grid])


def crops_to_patches(crops: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Flatten crops [n, C, S, S] into patch rows [n, (S//P)^2, C*P*P].

    The patch order is row-major. The order of the values in one patch is
    (channel, row, column). This matches the flatten order of the patch conv.

    Args:
        crops: The crop pixels, shape [n, C, S, S].
        patch_size: The patch size P.

    Returns:
        The patch rows.

    Example:
        >>> crops_to_patches(torch.zeros(2, 3, 384, 384), 14).shape
        torch.Size([2, 729, 588])
    """
    n, c, s, _ = crops.shape
    g = s // patch_size
    # The patch conv has the stride P, so it ignores the last S % P pixel
    # rows and columns. Remove them here (384 gives 27 * 14 = 378).
    crops = crops[:, :, : g * patch_size, : g * patch_size]
    x = crops.reshape(n, c, g, patch_size, g, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5)
    return x.reshape(n, g * g, c * patch_size * patch_size)
