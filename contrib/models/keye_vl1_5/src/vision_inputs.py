# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU-side inputs of the Keye-VL-1.5 vision encoder and the text M-RoPE.

Patch order
    The Keye image processor gives the patches of an image in raster order.
    The vision encoder takes them in window order: the 4 patches of each
    2 x 2 merge window are consecutive, so the projector merges 4 consecutive
    rows. The SigLIP attention is full over each image, so the order does not
    change the attention result. The pixels, the RoPE tables and the position
    embedding use the same order.

Position embedding
    Keye resizes the learned ``27 x 27`` table to the patch grid with
    ``F.interpolate(mode="bilinear", align_corners=False)``. The encoder graph
    computes ``sum_k weight[k] * table[idx[k]]`` over the 4 bilinear corners.
    ``keye_position_indices_and_weights`` gives those corners and FP32
    weights.

Vision RoPE
    2D RoPE over the (row, column) of each patch, adapted from
    ``compute_rotary_pos_emb`` in ``vllm_neuron/model/qwen3_vl/utils/
    vision_preprocessing.py`` of vLLM Neuron 0.32.0.1.3.0. That function
    emits the patches in window order.

Text M-RoPE positions
    The 3D (temporal, height, width) positions of a prompt with images, as
    the checkpoint's ``get_rope_index`` gives them.
"""

from __future__ import annotations

import numpy as np
import torch


def raster_to_window(
    x: torch.Tensor, t: int, h: int, w: int, merge: int
) -> torch.Tensor:
    """Reorder raster-order rows into window order.

    Args:
        x: ``[t * h * w, ...]`` rows in raster order.
        t: The temporal grid size.
        h: The patch rows.
        w: The patch columns.
        merge: The spatial merge size.

    Returns:
        The same rows, with the rows of each ``merge x merge`` window
        consecutive.

    Raises:
        ValueError: If the grid does not divide by the merge size.

    Example:
        >>> raster_to_window(torch.arange(16), 1, 4, 4, 2)[:4]
        tensor([0, 1, 4, 5])
    """
    if h % merge != 0 or w % merge != 0:
        raise ValueError(
            f"Patch grid {h}x{w} is not divisible by merge size {merge}. "
            "Use the Keye image processor, which resizes the image to a "
            "multiple of the merge window."
        )
    tail = x.shape[1:]
    return (
        x.reshape(t, h // merge, merge, w // merge, merge, *tail)
        .permute(0, 1, 3, 2, 4, *range(5, 5 + len(tail)))
        .reshape(t * h * w, *tail)
    )


def _axis_corners(
    out_size: int, in_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the low index, the high index and the fraction of one axis.

    This is the ``align_corners=False`` rule of ``F.interpolate``.
    """
    scale = in_size / out_size
    src = (torch.arange(out_size, dtype=torch.float64) + 0.5) * scale - 0.5
    src = src.clamp(min=0.0)
    low = src.floor().to(torch.int64).clamp(max=in_size - 1)
    high = (low + 1).clamp(max=in_size - 1)
    frac = (src - low.to(torch.float64)).to(torch.float32)
    return low, high, frac


def keye_position_indices_and_weights(
    grid_thw: torch.Tensor, num_grid_per_side: int, spatial_merge_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the bilinear corner indices and weights, in window order.

    ``sum_k weight[k] * table[idx[k]]`` equals the bilinear
    ``F.interpolate(..., align_corners=False)`` of the table for each patch.

    Args:
        grid_thw: ``[num_images, 3]`` with the (t, h, w) patch grid of each
            image.
        num_grid_per_side: The side of the learned table.
        spatial_merge_size: The spatial merge size.

    Returns:
        ``(idx, weight)``, each ``[4, total_patches]``: int32 indices and FP32
        weights, in the corner order (h0 w0, h0 w1, h1 w0, h1 w1). The weights
        stay FP32, as in the FP32 blend of ``F.interpolate``.

    Example:
        >>> idx, wt = keye_position_indices_and_weights(
        ...     torch.tensor([[1, 32, 32]]), 27, 2
        ... )
        >>> idx.shape
        torch.Size([4, 1024])
    """
    n = num_grid_per_side
    idx_chunks: list[torch.Tensor] = []
    weight_chunks: list[torch.Tensor] = []
    for t, h, w in grid_thw.tolist():
        t, h, w = int(t), int(h), int(w)
        h0, h1, fh = _axis_corners(h, n)
        w0, w1, fw = _axis_corners(w, n)
        fh = fh[:, None]
        fw = fw[None, :]
        idx = torch.stack(
            [
                (h0[:, None] * n + w0[None, :]).flatten(),
                (h0[:, None] * n + w1[None, :]).flatten(),
                (h1[:, None] * n + w0[None, :]).flatten(),
                (h1[:, None] * n + w1[None, :]).flatten(),
            ]
        )
        weight = torch.stack(
            [
                ((1 - fh) * (1 - fw)).flatten(),
                ((1 - fh) * fw).flatten(),
                (fh * (1 - fw)).flatten(),
                (fh * fw).flatten(),
            ]
        )
        # [4, h * w] -> [4, t * h * w] in raster order -> window order.
        idx = idx.unsqueeze(1).expand(-1, t, -1).reshape(4, t * h * w)
        weight = weight.unsqueeze(1).expand(-1, t, -1).reshape(4, t * h * w)
        idx_chunks.append(raster_to_window(idx.T, t, h, w, spatial_merge_size).T)
        weight_chunks.append(raster_to_window(weight.T, t, h, w, spatial_merge_size).T)

    idx_tensor = torch.cat(idx_chunks, dim=1).to(torch.int32).contiguous()
    weight_tensor = torch.cat(weight_chunks, dim=1).to(torch.float32).contiguous()
    return idx_tensor, weight_tensor


def compute_rotary_pos_emb(
    grid_thw: torch.Tensor,
    head_dim: int,
    spatial_merge_size: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the FP32 2D RoPE ``(cos, sin)`` of the vision attention.

    Each patch gets its (row, column) in the image. Half of the rotary
    frequencies encode the row and half the column. The rows come in window
    order.

    Args:
        grid_thw: ``[num_images, 3]`` with the (t, h, w) patch grid of each
            image.
        head_dim: The head dimension of the vision attention.
        spatial_merge_size: The spatial merge size.
        theta: The RoPE base.

    Returns:
        ``(cos, sin)``, each ``[total_patches, head_dim]`` FP32.

    Example:
        >>> cos, sin = compute_rotary_pos_emb(torch.tensor([[1, 32, 32]]), 72, 2)
        >>> cos.shape
        torch.Size([1024, 72])
    """
    half_dim = head_dim // 2
    max_hw = int(grid_thw[:, 1:].max().item())
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim)
    )
    seq = torch.arange(max_hw, dtype=torch.float32)
    freq_table = torch.outer(seq, inv_freq)  # [max_hw, half_dim // 2]

    total_tokens = int(torch.prod(grid_thw, dim=1).sum().item())
    pos_ids = torch.empty((total_tokens, 2), dtype=torch.long)
    m = spatial_merge_size
    offset = 0
    for num_frames, height, width in grid_thw.tolist():
        merged_h, merged_w = int(height) // m, int(width) // m
        block_rows = torch.arange(merged_h)
        block_cols = torch.arange(merged_w)
        intra = torch.arange(m)
        # Window order: merge window (row, column), then the patch in it.
        row_idx = block_rows[:, None, None, None] * m + intra[None, None, :, None]
        col_idx = block_cols[None, :, None, None] * m + intra[None, None, None, :]
        row_idx = row_idx.expand(merged_h, merged_w, m, m).reshape(-1)
        col_idx = col_idx.expand(merged_h, merged_w, m, m).reshape(-1)
        coords = torch.stack((row_idx, col_idx), dim=-1)  # [h * w, 2]
        if int(num_frames) > 1:
            coords = coords.repeat(int(num_frames), 1)
        pos_ids[offset : offset + coords.shape[0]] = coords
        offset += coords.shape[0]

    rotary = freq_table[pos_ids].flatten(1)  # [total_tokens, half_dim]
    emb = torch.cat((rotary, rotary), dim=-1)  # [total_tokens, head_dim]
    return emb.cos(), emb.sin()


def compute_mrope_positions(
    input_tokens: list[int],
    image_items: list[tuple[int, int, int, int]],
) -> tuple[torch.Tensor, int]:
    """Return the 3D M-RoPE positions ``[3, seq_len]`` and the decode delta.

    Text tokens get the same position on the three axes. The tokens of an
    image get (t, row, column) on its merged grid, after the text before it.
    The text after an image continues from the largest image position plus
    one.

    Args:
        input_tokens: The prompt token ids.
        image_items: ``(offset, t, merged_h, merged_w)`` of each image, where
            ``offset`` is the position of its first image token.

    Returns:
        ``(positions, delta)``. ``positions`` is ``[3, seq_len]`` int64, and
        ``delta = max(positions) + 1 - seq_len`` gives the decode positions.

    Raises:
        ValueError: If two images overlap, or an image runs past the prompt.

    Example:
        >>> pos, delta = compute_mrope_positions([0] * 6, [(1, 1, 2, 2)])
        >>> pos[1].tolist(), delta
        ([0, 1, 1, 2, 2, 3], -2)
    """
    if not input_tokens:
        return torch.zeros((3, 0), dtype=torch.long), 0

    chunks: list[np.ndarray] = []
    cursor = 0
    for offset, t, h, w in sorted(image_items):
        if offset < cursor:
            raise ValueError(
                f"An image starts at token {offset}, inside the previous image "
                f"(which ends at token {cursor}). Supply one placeholder run for "
                "each image."
            )
        num_tokens = t * h * w
        if offset + num_tokens > len(input_tokens):
            raise ValueError(
                f"An image of {num_tokens} tokens at token {offset} runs past the "
                f"prompt of {len(input_tokens)} tokens."
            )
        start = chunks[-1].max() + 1 if chunks else 0
        text_len = offset - cursor
        if text_len > 0:
            chunks.append(np.broadcast_to(np.arange(text_len), (3, text_len)) + start)
        grid = np.indices((t, h, w)).reshape(3, -1)
        chunks.append(grid + text_len + start)
        cursor = offset + num_tokens

    if cursor < len(input_tokens):
        start = chunks[-1].max() + 1 if chunks else 0
        text_len = len(input_tokens) - cursor
        chunks.append(np.broadcast_to(np.arange(text_len), (3, text_len)) + start)

    positions = np.concatenate(chunks, axis=1).reshape(3, -1)
    delta = int(positions.max() + 1 - len(input_tokens))
    return torch.from_numpy(positions.astype(np.int64).copy()), delta
