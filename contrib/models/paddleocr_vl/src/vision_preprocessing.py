# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU preprocessing for the PaddleOCR-VL vision encoder and the text M-RoPE.

These functions run on the host before the compiled graphs:

- ``compute_merge_order_permutation``: the gather index from the raster-order
  patches of the processor to merge order.
- ``compute_half_pixel_indices_and_weights``: the bilinear corners and weights
  that resize the learned position grid to each image grid.
- ``compute_rotary_pos_emb``: the 2D RoPE of the vision attention.
- ``compute_block_bounds``: the attention bounds of one image per block.
- ``compute_mrope_positions``: the 3D M-RoPE positions of one prompt.

The vision encoder runs in merge order: each group of
``spatial_merge_size ** 2`` adjacent rows is one 2 x 2 spatial window, which is
the order that the projector merges. The vision attention is bidirectional
inside one image, so the row order does not change the result when the
pixels, the RoPE and the position embeddings use the same order.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = [
    "compute_block_bounds",
    "compute_half_pixel_indices_and_weights",
    "compute_merge_order_permutation",
    "compute_mrope_positions",
    "compute_rotary_pos_emb",
]


def compute_merge_order_permutation(
    grid_thw: torch.Tensor, spatial_merge_size: int
) -> torch.Tensor:
    """Return the gather index that changes raster order to merge order.

    The processor gives the patches of each image in raster order
    ``(t, h, w)``. The index puts each ``m x m`` spatial window in adjacent
    rows, as the projector expects.

    Args:
        grid_thw: ``[num_images, 3]`` grid (temporal, height, width) per image.
        spatial_merge_size: The spatial merge factor ``m``.

    Returns:
        ``[total_patches]`` int64 index into the flat raster-order patches.

    Example:
        >>> perm = compute_merge_order_permutation(torch.tensor([[1, 2, 4]]), 2)
        >>> perm.tolist()
        [0, 1, 4, 5, 2, 3, 6, 7]
    """
    m = spatial_merge_size
    chunks = []
    offset = 0
    for t, h, w in grid_thw.tolist():
        n = t * h * w
        idx = (
            torch.arange(n, dtype=torch.int64)
            .view(t, h // m, m, w // m, m)
            .permute(0, 1, 3, 2, 4)
            .reshape(-1)
        )
        chunks.append(idx + offset)
        offset += n
    return torch.cat(chunks) if chunks else torch.zeros(0, dtype=torch.int64)


def _to_merge_order(
    tensor: torch.Tensor, t: int, h: int, w: int, spatial_merge_size: int
) -> torch.Tensor:
    """Repeat ``[4, h * w]`` corner values over time and permute to merge order.

    Adapted from ``_apply_time_repeat_and_spatial_merge`` in
    ``vllm_neuron/model/qwen3_vl/utils/vision_preprocessing.py``.

    Returns:
        ``[4, t * h * w]``.
    """
    m = spatial_merge_size
    repeated = tensor.unsqueeze(1).expand(-1, t, -1).reshape(4, t * h * w)
    return (
        repeated.view(4, t, h // m, m, w // m, m)
        .permute(0, 1, 2, 4, 3, 5)
        .contiguous()
        .reshape(4, t * h * w)
    )


def _half_pixel_axis(out_size: int, in_size: int):
    """Get the source indices and the fraction for one interpolation axis.

    This is the ``align_corners=False`` rule of ``F.interpolate``. The
    coordinates are computed in float64: a scale such as 27 / 20 is not exact
    in float32, and the coordinate error then changes the weights by about
    1e-6.
    """
    scale = in_size / out_size
    dst = torch.arange(out_size, dtype=torch.float64)
    src = ((dst + 0.5) * scale - 0.5).clamp(min=0.0)
    i0 = src.floor().to(torch.int64).clamp(max=in_size - 1)
    i1 = (i0 + 1).clamp(max=in_size - 1)
    frac = src - i0.to(torch.float64)
    return i0, i1, frac


def compute_half_pixel_indices_and_weights(
    grid_thw: torch.Tensor,
    num_grid_per_side: int,
    spatial_merge_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the bilinear corners and weights of the position embeddings.

    PaddleOCR-VL resizes the learned ``n x n`` position grid to each image grid
    with ``F.interpolate(mode="bilinear", align_corners=False)``. This function
    gives the same result as 4 table lookups and a weighted sum.

    Args:
        grid_thw: ``[num_images, 3]`` grid (temporal, height, width) per image.
        num_grid_per_side: The side ``n`` of the learned grid (27 for 729 rows).
        spatial_merge_size: The spatial merge factor. The output is in merge
            order.

    Returns:
        ``(idx, weight)``: ``idx`` is ``[4, total_patches]`` int32 and
        ``weight`` is ``[4, total_patches]`` float32.

    Example:
        >>> idx, w = compute_half_pixel_indices_and_weights(
        ...     torch.tensor([[1, 4, 6]]), 27, 2
        ... )
        >>> idx.shape, w.shape
        (torch.Size([4, 24]), torch.Size([4, 24]))
    """
    n = num_grid_per_side
    idx_chunks: list[torch.Tensor] = []
    weight_chunks: list[torch.Tensor] = []
    for t, h, w in grid_thw.tolist():
        h0, h1, lh = _half_pixel_axis(h, n)
        w0, w1, lw = _half_pixel_axis(w, n)
        lh = lh[:, None]
        lw = lw[None, :]
        indices = torch.stack(
            [
                (h0[:, None] * n + w0[None, :]).flatten(),
                (h0[:, None] * n + w1[None, :]).flatten(),
                (h1[:, None] * n + w0[None, :]).flatten(),
                (h1[:, None] * n + w1[None, :]).flatten(),
            ]
        )
        weights = torch.stack(
            [
                ((1 - lh) * (1 - lw)).flatten(),
                ((1 - lh) * lw).flatten(),
                (lh * (1 - lw)).flatten(),
                (lh * lw).flatten(),
            ]
        )
        idx_chunks.append(_to_merge_order(indices, t, h, w, spatial_merge_size))
        weight_chunks.append(_to_merge_order(weights, t, h, w, spatial_merge_size))
    idx = torch.cat(idx_chunks, dim=1).to(torch.int32)
    weight = torch.cat(weight_chunks, dim=1).to(torch.float32)
    return idx, weight


def compute_rotary_pos_emb(
    grid_thw: torch.Tensor,
    head_dim: int,
    spatial_merge_size: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the 2D RoPE of the vision attention, in merge order.

    Adapted from ``compute_rotary_pos_emb`` in
    ``vllm_neuron/model/qwen3_vl/utils/vision_preprocessing.py``. Each patch
    gets its ``(row, col)`` position in the image. The first half of the
    rotary dimensions takes the row frequencies and the second half the
    column frequencies.

    Args:
        grid_thw: ``[num_images, 3]`` grid (temporal, height, width) per image.
        head_dim: The vision attention head dimension.
        spatial_merge_size: The spatial merge factor.
        theta: The RoPE base frequency.

    Returns:
        ``(cos, sin)``, each ``[total_patches, head_dim]`` float32.

    Example:
        >>> cos, sin = compute_rotary_pos_emb(torch.tensor([[1, 4, 6]]), 72, 2)
        >>> cos.shape
        torch.Size([24, 72])
    """
    m = spatial_merge_size
    half_dim = head_dim // 2
    max_hw = int(grid_thw[:, 1:].max().item())
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim)
    )
    freq_table = torch.outer(torch.arange(max_hw, dtype=torch.float32), inv_freq)

    coords = []
    for t, h, w in grid_thw.tolist():
        rows = (
            torch.arange(h // m)[:, None, None, None] * m
            + torch.arange(m)[None, None, :, None]
        )
        cols = (
            torch.arange(w // m)[None, :, None, None] * m
            + torch.arange(m)[None, None, None, :]
        )
        rows = rows.expand(h // m, w // m, m, m).reshape(-1)
        cols = cols.expand(h // m, w // m, m, m).reshape(-1)
        coords.append(torch.stack((rows, cols), dim=-1).repeat(t, 1))
    pos_ids = torch.cat(coords, dim=0)

    rotary = freq_table[pos_ids].flatten(1)
    emb = torch.cat((rotary, rotary), dim=-1)
    return emb.cos(), emb.sin()


def compute_block_bounds(
    tokens_per_block: list[int], block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the attention bounds when each block holds at most one image.

    The rows of the image in a block attend to the rows ``[0, n)`` of that
    block. The pad rows have ``bound_min == bound_max == 0``, so they attend
    to nothing.

    Args:
        tokens_per_block: The patch count of the image in each block (0 for
            an empty block).
        block_size: The rows of one block.

    Returns:
        ``(bound_min, bound_max)``, each ``[num_blocks, block_size, 1]`` int32.

    Example:
        >>> lo, hi = compute_block_bounds([3, 0], 4)
        >>> hi[:, :, 0].tolist()
        [[3, 3, 3, 0], [0, 0, 0, 0]]
    """
    num_blocks = len(tokens_per_block)
    bound_min = torch.zeros(num_blocks, block_size, 1, dtype=torch.int32)
    bound_max = torch.zeros(num_blocks, block_size, 1, dtype=torch.int32)
    for b, n in enumerate(tokens_per_block):
        if n > block_size:
            raise ValueError(
                f"Block {b} holds {n} patches, more than the block size {block_size}."
            )
        bound_max[b, :n, 0] = n
    return bound_min, bound_max


def compute_mrope_positions(
    input_tokens: list[int],
    mm_features: list,
    spatial_merge_size: int,
) -> tuple[torch.Tensor, int]:
    """Compute the 3D M-RoPE positions of one prompt.

    This follows the rule of vLLM's ``PaddleOCRVLForConditionalGeneration``.
    Text tokens get the same value on the 3 axes. The tokens of one image get
    the ``(t, h // m, w // m)`` grid index plus the start offset. The next
    text starts after the largest position of the image.

    Args:
        input_tokens: The prompt token IDs.
        mm_features: The multimodal feature specs of the prompt. Each item has
            ``mm_position.offset`` and ``data["image_grid_thw"]``.
        spatial_merge_size: The spatial merge factor ``m``.

    Returns:
        ``(positions, delta)``: ``positions`` is ``[3, len(input_tokens)]``
        int64, and ``delta`` is the decode offset
        ``max + 1 - len(input_tokens)``.

    Raises:
        ValueError: For a modality other than image.

    Example:
        >>> pos, delta = compute_mrope_positions([1, 2, 3], [], 2)
        >>> pos.shape, delta
        (torch.Size([3, 3]), 0)
    """
    m = spatial_merge_size
    llm_pos_ids_list: list[np.ndarray] = []
    st = 0
    for feature in sorted(mm_features, key=lambda f: f.mm_position.offset):
        offset = feature.mm_position.offset
        modality = getattr(feature, "modality", "image")
        if modality != "image":
            raise ValueError(
                f"PaddleOCR-VL M-RoPE got the modality {modality!r}. This model "
                "accepts image inputs only. Remove the other input."
            )
        grid = feature.data["image_grid_thw"].data
        t, h, w = (int(v) for v in grid.tolist())
        llm_grid_t, llm_grid_h, llm_grid_w = t, h // m, w // m

        text_len = offset - st
        st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
        llm_pos_ids_list.append(
            np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
        )

        grid_indices = np.indices((llm_grid_t, llm_grid_h, llm_grid_w)).reshape(3, -1)
        llm_pos_ids_list.append(grid_indices + text_len + st_idx)
        st = offset + llm_grid_t * llm_grid_h * llm_grid_w

    if st < len(input_tokens):
        st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
        text_len = len(input_tokens) - st
        llm_pos_ids_list.append(
            np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
        )

    llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
    delta = int(llm_positions.max()) + 1 - len(input_tokens)
    return torch.from_numpy(np.ascontiguousarray(llm_positions)).to(torch.int64), delta
