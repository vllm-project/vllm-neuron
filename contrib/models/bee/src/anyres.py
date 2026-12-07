# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Host-side helpers for the Bee anyres image layout.

These helpers compute the image layout of the checkpoint's HF code
(``modeling_bee.py``: ``get_anyres_image_grid_shape``, ``unpad_image`` and
``pack_image_features``) and of vLLM's ``BeeProcessingInfo``. They use only
torch and Python math.

One image gives ``1 + nph * npw`` tiles of 384x384. Tile 0 is the base (global)
view. Tiles 1.. make an ``nph x npw`` grid of 27x27 patch features. The packed
output of one image is:

  1. The 729 rows of the base tile.
  2. The unpadded grid features, downscaled with bilinear interpolation when the
     grid is larger than ``anyres_max_N`` tiles, with one ``image_newline`` row
     at the end of each output row.

The device graph does step 2 as a 4-tap gather. Each output row is the weighted
sum of 4 projected rows. A copied row uses one tap with weight 1. The other taps
point to a zero row with weight 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# Sentinel row indices. Replace them with the real row index after the encoder
# bucket is known (see ``resolve_gather_sentinels``).
NEWLINE_ROW = -1
ZERO_ROW = -2

NUM_TAPS = 4


def select_best_resolution(
    original_size: tuple[int, int], possible_resolutions: list[list[int]]
) -> tuple[int, int]:
    """Return the ``(height, width)`` pinpoint that fits the image best.

    This matches ``transformers.image_processing_utils.select_best_resolution``:
    use the largest effective resolution, then the smallest wasted area.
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
            best_fit = (int(height), int(width))
    if best_fit is None:
        raise ValueError(
            "image_grid_pinpoints is empty. Supply a config that has "
            "image_grid_pinpoints."
        )
    return best_fit


def get_anyres_grid_shape(
    image_size: tuple[int, int], pinpoints: list[list[int]], tile_size: int
) -> tuple[int, int]:
    """Return ``(num_patch_height, num_patch_width)`` of the anyres tile grid."""
    height, width = select_best_resolution(image_size, pinpoints)
    return height // tile_size, width // tile_size


def get_num_tiles(
    image_size: tuple[int, int], pinpoints: list[list[int]], tile_size: int
) -> int:
    """Return the tile count of one image, which includes the base tile."""
    height, width = select_best_resolution(image_size, pinpoints)
    return math.ceil(height / tile_size) * math.ceil(width / tile_size) + 1


@dataclass(frozen=True)
class PackedGrid:
    """Geometry of the packed anyres grid of one image.

    Attributes:
        num_patch_height: Tile rows of the anyres grid (nph).
        num_patch_width: Tile columns of the anyres grid (npw).
        top: First kept row of the full grid after unpad.
        left: First kept column of the full grid after unpad.
        unpadded_height: Rows after unpad.
        unpadded_width: Columns after unpad.
        out_height: Rows after the optional downscale.
        out_width: Columns after the optional downscale (no newline column).
        downscaled: True when the bilinear downscale applies.
    """

    num_patch_height: int
    num_patch_width: int
    top: int
    left: int
    unpadded_height: int
    unpadded_width: int
    out_height: int
    out_width: int
    downscaled: bool

    @property
    def num_grid_tokens(self) -> int:
        """Return the packed grid rows, which include the newline column."""
        return self.out_height * (self.out_width + 1)


def get_packed_grid(
    image_size: tuple[int, int],
    pinpoints: list[list[int]],
    tile_size: int,
    grid_length: int,
    max_num_patches: int,
) -> PackedGrid:
    """Compute the unpad and downscale geometry of one image.

    Args:
        image_size: Original ``(height, width)`` of the image.
        pinpoints: ``image_grid_pinpoints`` from the config.
        tile_size: Tile side in pixels (384).
        grid_length: Patches on one side of a tile (27).
        max_num_patches: N from ``anyres_max_N``.
    """
    nph, npw = get_anyres_grid_shape(image_size, pinpoints, tile_size)
    cur_h = nph * grid_length
    cur_w = npw * grid_length
    original_height, original_width = image_size

    top, left = 0, 0
    if original_width / original_height > cur_w / cur_h:
        new_height = int(round(original_height * (cur_w / original_width), 7))
        padding = (cur_h - new_height) // 2
        top = padding
        unpadded_h, unpadded_w = cur_h - 2 * padding, cur_w
    else:
        new_width = int(round(original_width * (cur_h / original_height), 7))
        padding = (cur_w - new_width) // 2
        left = padding
        unpadded_h, unpadded_w = cur_h, cur_w - 2 * padding

    ratio = math.sqrt(unpadded_h * unpadded_w / (max_num_patches * grid_length**2))
    if ratio > 1.1:
        out_h, out_w = int(unpadded_h // ratio), int(unpadded_w // ratio)
        downscaled = True
    else:
        out_h, out_w = unpadded_h, unpadded_w
        downscaled = False
    return PackedGrid(
        num_patch_height=nph,
        num_patch_width=npw,
        top=top,
        left=left,
        unpadded_height=unpadded_h,
        unpadded_width=unpadded_w,
        out_height=out_h,
        out_width=out_w,
        downscaled=downscaled,
    )


def get_num_image_tokens(
    image_size: tuple[int, int],
    pinpoints: list[list[int]],
    tile_size: int,
    grid_length: int,
    max_num_patches: int,
) -> int:
    """Return the embedding rows of one image (base tile + packed grid)."""
    grid = get_packed_grid(
        image_size, pinpoints, tile_size, grid_length, max_num_patches
    )
    return grid_length**2 + grid.num_grid_tokens


def unfold_tiles(
    pixel_values: torch.Tensor, patch_size: int, grid_length: int
) -> torch.Tensor:
    """Unfold tiles into patch rows for the patch-embedding matmul.

    The SigLIP patch embedding is a Conv2d with ``kernel == stride ==
    patch_size`` and no padding. It reads only the first ``grid_length *
    patch_size`` pixels on each side (378 of 384).

    Args:
        pixel_values: ``[T, C, S, S]`` tiles.

    Returns:
        ``[T, grid_length**2, C * patch_size**2]`` in ``(c, kh, kw)`` order, the
        same order as ``conv.weight.reshape(out, -1)``.
    """
    T, C = pixel_values.shape[:2]
    side = grid_length * patch_size
    x = pixel_values[:, :, :side, :side]
    x = x.reshape(T, C, grid_length, patch_size, grid_length, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5)
    return x.reshape(T, grid_length * grid_length, C * patch_size * patch_size)


def _bilinear_taps(in_size: int, out_size: int) -> list[tuple[int, int, float, float]]:
    """Return ``(i0, i1, lambda0, lambda1)`` for each output index.

    This matches ``F.interpolate(mode="bilinear", align_corners=False)`` with an
    explicit output size. ATen calculates the source coordinate and the lambdas
    in float32 for float32 and BF16 inputs, so this function also uses float32.
    A float64 coordinate differs by about 1e-5 at a coordinate of 128.

    Example:
        >>> _bilinear_taps(4, 2)
        [(0, 1, 0.5, 0.5), (2, 3, 0.5, 0.5)]
    """
    scale = torch.tensor(in_size, dtype=torch.float32) / out_size
    dst = torch.arange(out_size, dtype=torch.float32)
    src = (scale * (dst + 0.5) - 0.5).clamp_min(0.0)
    i0 = torch.floor(src).to(torch.int64).clamp_max(in_size - 1)
    lambda1 = (src - i0.to(torch.float32)).clamp(0.0, 1.0)
    lambda0 = 1.0 - lambda1
    i1 = torch.where(i0 < in_size - 1, i0 + 1, i0)
    return list(zip(i0.tolist(), i1.tolist(), lambda0.tolist(), lambda1.tolist()))


def build_image_gather(
    grid: PackedGrid, row_offset: int, grid_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the 4-tap gather plan of one image.

    Args:
        grid: Packed geometry from ``get_packed_grid``.
        row_offset: Projected row of the base tile of this image in the encoder
            batch (``first_tile_index * grid_length**2``).
        grid_length: Patches on one side of a tile (27).

    Returns:
        ``(idx, weight)`` with shape ``[4, num_image_tokens]``. ``idx`` holds
        projected row indices, ``NEWLINE_ROW`` or ``ZERO_ROW``. ``weight`` is
        float32.
    """
    tpt = grid_length * grid_length
    npw = grid.num_patch_width
    n = tpt + grid.num_grid_tokens
    idx = torch.full((NUM_TAPS, n), ZERO_ROW, dtype=torch.int64)
    weight = torch.zeros((NUM_TAPS, n), dtype=torch.float32)

    # 1. Base tile rows.
    idx[0, :tpt] = torch.arange(tpt, dtype=torch.int64) + row_offset
    weight[0, :tpt] = 1.0

    def src_row(y: int, x: int) -> int:
        # (y, x) are coordinates in the full nph*27 x npw*27 grid.
        tile = 1 + (y // grid_length) * npw + (x // grid_length)
        return (
            row_offset + tile * tpt + (y % grid_length) * grid_length + x % grid_length
        )

    if grid.downscaled:
        ys = _bilinear_taps(grid.unpadded_height, grid.out_height)
        xs = _bilinear_taps(grid.unpadded_width, grid.out_width)
    else:
        ys = [(r, r, 1.0, 0.0) for r in range(grid.out_height)]
        xs = [(c, c, 1.0, 0.0) for c in range(grid.out_width)]

    # 2. Packed grid rows, with one newline row at the end of each output row.
    k = tpt
    for y0, y1, hy0, hy1 in ys:
        for x0, x1, wx0, wx1 in xs:
            pairs = (
                (y0, x0, hy0 * wx0),
                (y0, x1, hy0 * wx1),
                (y1, x0, hy1 * wx0),
                (y1, x1, hy1 * wx1),
            )
            for tap, (yy, xx, w) in enumerate(pairs):
                idx[tap, k] = src_row(grid.top + yy, grid.left + xx)
                weight[tap, k] = w
            k += 1
        idx[0, k] = NEWLINE_ROW
        weight[0, k] = 1.0
        k += 1
    assert k == n
    return idx, weight


def resolve_gather_sentinels(
    idx: torch.Tensor, num_projected_rows: int
) -> torch.Tensor:
    """Replace the sentinels with the newline and zero row indices.

    The vision graph appends the newline row at ``num_projected_rows`` and the
    zero row at ``num_projected_rows + 1``.
    """
    out = idx.clone()
    out[idx == NEWLINE_ROW] = num_projected_rows
    out[idx == ZERO_ROW] = num_projected_rows + 1
    return out


def max_tiles_per_image(pinpoints: list[list[int]], tile_size: int) -> int:
    """Return the most tiles that one image can need, base tile included.

    The processor resizes each image to one of the pinpoints, so the largest
    pinpoint gives the most tiles (37 for Bee: a 6 x 6 grid and the base tile).

    Example:
        >>> max_tiles_per_image([[384, 768], [768, 768]], 384)
        5
    """
    return max(
        math.ceil(height / tile_size) * math.ceil(width / tile_size) + 1
        for height, width in pinpoints
    )
