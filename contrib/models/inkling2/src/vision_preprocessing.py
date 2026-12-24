# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 image preprocessing, vendored from Hugging Face's ``Inkling2ImageProcessor`` and
``Inkling2Processor.replace_image_token`` (transformers 5.27): the serving image's transformers lacks
``transformers.models.inkling2``.

An image becomes a grid of 40 x 40 px cells, one per language-model image token (2 x 2 native 20 px ViT patches):

* converted to RGB; an image with transparency is composited onto an 8 px checkerboard of 204 / 153 with integer
  rounding, exactly as HF does;
* padded at the bottom / right to a multiple of 40 px with the value -1 (on the 0-255 scale);
* normalized with HF's fused rescale + normalize, ``(x - 127.5) / 127.5`` (= ``(x / 255 - 0.5) / 0.5``);
* cut into cells in row-major order: ``pixel_values`` float32 ``[rows * cols, 40, 40, 3]`` and ``grid = (rows, cols)``.
"""

import math
from collections.abc import Iterable, Sequence

import numpy as np
import torch

CELL = 40  # px per image token: patch_size (20) * spatial_merge_size (2)
IMAGE_TOKEN_ID = 200054  # <|unused_200054|>, one per image token
IMAGE_MARKER_ID = 200005  # the marker the chat template puts in front of each image, kept as is
PAD_VALUE = -1.0  # on the 0-255 scale, before normalization
_MEAN = 127.5  # HF fuses rescale (1/255) and normalize (mean 0.5, std 0.5) into (x - 127.5) / 127.5
_STD = 127.5


def num_image_tokens(height: int, width: int) -> int:
    """Number of language-model tokens of an image of ``height`` x ``width`` px."""
    return math.ceil(height / CELL) * math.ceil(width / CELL)


def image_grid(height: int, width: int) -> tuple[int, int]:
    return math.ceil(height / CELL), math.ceil(width / CELL)


def _composite_checkerboard(rgba: torch.Tensor) -> torch.Tensor:
    """[4, H, W] uint8 -> [3, H, W] uint8, alpha-composited onto the 8 px 204 / 153 checkerboard (HF's rounding)."""
    height, width = rgba.shape[-2:]
    rows = torch.arange(height)[:, None] // 8
    cols = torch.arange(width)[None, :] // 8
    background = torch.where((rows + cols) % 2 == 0, 204, 153)
    rgba = rgba.to(torch.int32)
    alpha = rgba[3:4]
    return ((rgba[:3] * alpha + background * (255 - alpha) + 127) // 255).to(torch.uint8)


def to_rgb_chw(image) -> torch.Tensor:
    """PIL image, or HWC / HW numpy array / torch tensor with values in 0-255, -> [3, H, W] tensor (0-255 scale)."""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        Image = None
    if Image is not None and isinstance(image, Image.Image):
        image = image.convert("RGBA" if image.has_transparency_data else "RGB")
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1)
    else:
        image = torch.as_tensor(np.asarray(image)) if not isinstance(image, torch.Tensor) else image
        if image.ndim == 2:
            image = image[None]
        elif image.ndim == 3 and image.shape[0] not in (1, 3, 4) and image.shape[-1] in (1, 3, 4):
            image = image.permute(2, 0, 1)  # HWC -> CHW (HF assumes channels-first when ambiguous)
        elif image.ndim != 3:
            raise ValueError(f"unsupported image shape {tuple(image.shape)}")
    if image.shape[0] == 1:
        image = image.expand(3, -1, -1)
    elif image.shape[0] == 4:
        image = _composite_checkerboard(image)
    elif image.shape[0] != 3:
        raise ValueError(f"unsupported number of channels {image.shape[0]}")
    return image.contiguous()


def preprocess_image(image) -> tuple[torch.Tensor, tuple[int, int]]:
    """One image -> (pixel_values float32 [rows * cols, 40, 40, 3] in row-major cell order, (rows, cols))."""
    image = to_rgb_chw(image)
    channels, height, width = image.shape
    rows, cols = image_grid(height, width)
    padded = torch.full((channels, rows * CELL, cols * CELL), PAD_VALUE, dtype=torch.float32)
    padded[:, :height, :width] = image.float()
    padded = (padded - _MEAN) / _STD
    cells = padded.reshape(channels, rows, CELL, cols, CELL).permute(1, 3, 2, 4, 0).reshape(rows * cols, CELL, CELL,
                                                                                            channels)
    return cells.contiguous(), (rows, cols)


def preprocess_images(images: Iterable) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Several images -> (pixel_values of all images concatenated, [(rows, cols), ...]) as HF returns them."""
    cells, grids = [], []
    for image in images:
        c, g = preprocess_image(image)
        cells.append(c)
        grids.append(g)
    return torch.cat(cells), grids


def expand_image_tokens(ids: Sequence[int], grids: Sequence[tuple[int, int]],
                        image_token_id: int = IMAGE_TOKEN_ID) -> list[int]:
    """Replace the i-th single image token by ``rows_i * cols_i`` copies (HF ``replace_image_token``); every other
    id, the image marker included, is kept."""
    out, i = [], 0
    for t in ids:
        if t == image_token_id:
            if i >= len(grids):
                raise ValueError(f"more image tokens than images ({len(grids)})")
            rows, cols = grids[i]
            out.extend([image_token_id] * (rows * cols))
            i += 1
        else:
            out.append(t)
    if i != len(grids):
        raise ValueError(f"{len(grids)} images but {i} image tokens")
    return out


__all__ = ["CELL", "IMAGE_MARKER_ID", "IMAGE_TOKEN_ID", "expand_image_tokens", "image_grid", "num_image_tokens",
           "preprocess_image", "preprocess_images", "to_rgb_chw"]
