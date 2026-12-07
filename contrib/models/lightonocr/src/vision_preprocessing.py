# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU preprocessing for the LightOnOCR (Pixtral) vision encoder.

The encoder runs one image in one attention block. This module builds the
block inputs on the CPU:

- The patch order. The patches of each 2x2 merge window are adjacent, so the
  device merge is a plain reshape. The windows are in row-major order. The
  patches that no window holds (an odd last row or column) come after all
  window patches. They take part in attention, but the merger drops them.
- The flattened patches, in (channel, kernel row, kernel column) order. This
  is the layout of the Conv2d weight.
- The 2D axial rope cos and sin for each patch.
- The attention bounds for the block.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class VisionBlockInputs:
    """Inputs of one vision encoder block for one image."""

    pixel_patches: torch.Tensor  # [1, block_size, C * p * p]
    cos: torch.Tensor  # [1, block_size, head_dim]
    sin: torch.Tensor  # [1, block_size, head_dim]
    bound_min: torch.Tensor  # [1, block_size, 1] int32
    bound_max: torch.Tensor  # [1, block_size, 1] int32
    num_patches: int
    num_merged: int


def merge_window_patch_order(
    h_patches: int, w_patches: int, spatial_merge_size: int = 2
) -> tuple[torch.Tensor, int]:
    """Return the (row, column) of each patch in merge-window order.

    Args:
        h_patches: Patch rows of the image.
        w_patches: Patch columns of the image.
        spatial_merge_size: Side of one merge window.

    Returns:
        (order, num_merged). order is [h_patches * w_patches, 2] int64. The
        first num_merged * spatial_merge_size**2 rows are the window patches.

    Example:
        >>> order, num_merged = merge_window_patch_order(2, 3)
        >>> order.tolist()
        [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [1, 2]]
        >>> num_merged
        1
    """
    m = spatial_merge_size
    hm, wm = h_patches // m, w_patches // m
    rows = torch.arange(h_patches)
    cols = torch.arange(w_patches)

    # Window patches: [hm, wm, m, m] in (window row, window column, ki, kj) order.
    wr = torch.arange(hm).view(hm, 1, 1, 1)
    wc = torch.arange(wm).view(1, wm, 1, 1)
    ki = torch.arange(m).view(1, 1, m, 1)
    kj = torch.arange(m).view(1, 1, 1, m)
    win_r = (wr * m + ki).expand(hm, wm, m, m).reshape(-1)
    win_c = (wc * m + kj).expand(hm, wm, m, m).reshape(-1)
    window = torch.stack([win_r, win_c], dim=-1)

    # Leftover patches: an odd last row or column, in row-major order.
    grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
    in_window = (grid_r < hm * m) & (grid_c < wm * m)
    leftover = torch.stack([grid_r[~in_window], grid_c[~in_window]], dim=-1)

    order = torch.cat([window, leftover], dim=0).to(torch.int64)
    return order, hm * wm


def patchify_image(
    pixel_values: torch.Tensor, patch_size: int, order: torch.Tensor
) -> torch.Tensor:
    """Cut an image into flat patches in the given order.

    Args:
        pixel_values: [C, H, W] image. H and W are multiples of patch_size.
        patch_size: Patch side in pixels.
        order: [N, 2] (row, column) of each patch, from merge_window_patch_order.

    Returns:
        [N, C * patch_size * patch_size] patches in (c, kh, kw) order.

    Example:
        >>> img = torch.zeros(3, 28, 42)
        >>> order, _ = merge_window_patch_order(2, 3)
        >>> patchify_image(img, 14, order).shape
        torch.Size([6, 588])
    """
    c, h, w = pixel_values.shape
    p = patch_size
    hp, wp = h // p, w // p
    # [C, hp, p, wp, p] -> [hp, wp, C, p, p] -> [hp * wp, C * p * p]
    patches = (
        pixel_values[:, : hp * p, : wp * p]
        .reshape(c, hp, p, wp, p)
        .permute(1, 3, 0, 2, 4)
        .reshape(hp * wp, c * p * p)
    )
    flat_index = order[:, 0] * wp + order[:, 1]
    return patches.index_select(0, flat_index)


def pixtral_rope_cos_sin(
    order: torch.Tensor, head_dim: int, rope_theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the Pixtral 2D axial rope cos and sin for each patch.

    The angle vector of the patch (r, c) is cat(r * f[0::2], c * f[1::2]),
    with f = 1 / theta ** (arange(0, head_dim, 2) / head_dim). The cos and
    sin repeat this vector two times, for the rotate_half form.

    Args:
        order: [N, 2] (row, column) of each patch.
        head_dim: Attention head dimension.
        rope_theta: Rope base.

    Returns:
        (cos, sin), each [N, head_dim] float32.

    Example:
        >>> order, _ = merge_window_patch_order(2, 2)
        >>> cos, sin = pixtral_rope_cos_sin(order, 64, 10000.0)
        >>> cos.shape
        torch.Size([4, 64])
    """
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    rows = order[:, 0:1].to(torch.float32)
    cols = order[:, 1:2].to(torch.float32)
    angles = torch.cat([rows * inv_freq[0::2], cols * inv_freq[1::2]], dim=-1)
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos(), emb.sin()


def build_vision_block_inputs(
    pixel_values: torch.Tensor,
    patch_size: int,
    spatial_merge_size: int,
    head_dim: int,
    rope_theta: float,
    block_size: int,
) -> VisionBlockInputs:
    """Build the inputs of one encoder block for one image.

    Args:
        pixel_values: [C, H, W] processed image.
        patch_size: Patch side in pixels.
        spatial_merge_size: Side of one merge window.
        head_dim: Vision attention head dimension.
        rope_theta: Vision rope base.
        block_size: Patch rows of the block (the compiled bucket).

    Returns:
        The VisionBlockInputs of the image.

    Raises:
        ValueError: If the image is too large for the block, or if a side of
            the patch grid is odd.

    Example:
        >>> inp = build_vision_block_inputs(
        ...     torch.zeros(3, 56, 56), 14, 2, 64, 10000.0, 128)
        >>> inp.num_patches, inp.num_merged
        (16, 4)
    """
    if pixel_values.dim() != 3:
        raise ValueError(
            f"pixel_values must be [C, H, W], got shape {tuple(pixel_values.shape)}."
        )
    _, h, w = pixel_values.shape
    hp, wp = h // patch_size, w // patch_size
    if hp == 0 or wp == 0:
        raise ValueError(
            f"Image size {h}x{w} is smaller than one patch ({patch_size}). Use a "
            "larger image."
        )
    if hp % spatial_merge_size or wp % spatial_merge_size:
        # vLLM counts the placeholders with a ceiling division, and the merger
        # drops an odd last row or column. The two counts then do not agree.
        raise ValueError(
            f"Image patch grid {hp}x{wp} has a side that is not a multiple of "
            f"{spatial_merge_size}. The placeholder count and the merged token "
            f"count do not agree. Resize the image so that each side is a "
            f"multiple of {patch_size * spatial_merge_size} pixels."
        )
    num_patches = hp * wp
    if num_patches > block_size:
        raise ValueError(
            f"Image has {num_patches} patches, which is more than the encoder "
            f"block size ({block_size}). Use a smaller image, or increase "
            "encoder_attention_block_size."
        )

    order, num_merged = merge_window_patch_order(hp, wp, spatial_merge_size)
    patches = patchify_image(pixel_values, patch_size, order)
    cos, sin = pixtral_rope_cos_sin(order, head_dim, rope_theta)

    pad = block_size - num_patches
    patches = torch.nn.functional.pad(patches, (0, 0, 0, pad))
    cos = torch.nn.functional.pad(cos, (0, 0, 0, pad))
    sin = torch.nn.functional.pad(sin, (0, 0, 0, pad))

    # Each row attends to the real patches [0, num_patches). The pad rows also
    # attend to the real patches, so that their values stay finite.
    bound_min = torch.zeros(1, block_size, 1, dtype=torch.int32)
    bound_max = torch.full((1, block_size, 1), num_patches, dtype=torch.int32)

    return VisionBlockInputs(
        pixel_patches=patches.unsqueeze(0),
        cos=cos.unsqueeze(0),
        sin=sin.unsqueeze(0),
        bound_min=bound_min,
        bound_max=bound_max,
        num_patches=num_patches,
        num_merged=num_merged,
    )
