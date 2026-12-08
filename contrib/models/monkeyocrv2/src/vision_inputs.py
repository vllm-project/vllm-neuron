# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU inputs of the MonkeyOCRv2 vision encoder: the 2D RoPE tables.

The vision tower rotates each attention head with a 2D RoPE over the (row,
column) of the patch. The tables are computed on the CPU from ``grid_thw``,
before the compiled encoder runs.

The row and column frequencies are interleaved (``h0, w0, h1, w1, ...``), as
in ``MonkeyOCRv2VisionTransformer.rot_pos_emb`` of the checkpoint's own code.
The Qwen2-VL image processor emits the patches of each 2 x 2 merge window
next to each other, and the position ids follow that order.
"""

from __future__ import annotations

import torch


def compute_pos_ids(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """Return the (row, column) of each patch, in the image processor order.

    Each ``merge x merge`` window is contiguous, so the merger can group it.

    Args:
        grid_thw: ``[num_images, 3]`` (temporal, height, width) per image.
        spatial_merge_size: Spatial merge factor of the merger.

    Returns:
        ``[total_patches, 2]`` int64 tensor of (row, column).

    Example:
        >>> compute_pos_ids(torch.tensor([[1, 2, 4]]), 2)[:, 1].tolist()
        [0, 1, 0, 1, 2, 3, 2, 3]
    """
    m = spatial_merge_size
    pos_ids = []
    for t, h, w in grid_thw.tolist():
        hpos = torch.arange(h).unsqueeze(1).expand(-1, w)
        hpos = hpos.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()
        wpos = torch.arange(w).unsqueeze(0).expand(h, -1)
        wpos = wpos.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()
        pos_ids.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
    return torch.cat(pos_ids, dim=0)


def compute_rotary_cos_sin(
    grid_thw: torch.Tensor,
    head_dim: int,
    spatial_merge_size: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the FP32 cos and sin tables of the vision RoPE.

    The rotary frequencies cover ``head_dim // 2`` of each head, half for the
    row and half for the column, interleaved per frequency index. The table is
    then doubled along the last dimension for ``rotate_half``.

    Args:
        grid_thw: ``[num_images, 3]`` (temporal, height, width) per image.
        head_dim: Head dimension of the vision attention.
        spatial_merge_size: Spatial merge factor of the merger.
        theta: RoPE base.

    Returns:
        ``(cos, sin)``, each a ``[total_patches, head_dim]`` FP32 tensor.

    Example:
        >>> cos, sin = compute_rotary_cos_sin(torch.tensor([[1, 4, 4]]), 64, 2)
        >>> cos.shape
        torch.Size([16, 64])
    """
    rot_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim)
    )
    max_hw = int(grid_thw[:, 1:].max().item())
    freq_table = torch.outer(torch.arange(max_hw, dtype=torch.float32), inv_freq)

    pos_ids = compute_pos_ids(grid_thw, spatial_merge_size)
    emb = freq_table[pos_ids]  # [N, 2, rot_dim // 2]
    freqs = torch.stack([emb[:, 0], emb[:, 1]], dim=2).reshape(emb.shape[0], -1)
    freqs = torch.cat([freqs, freqs], dim=-1)  # [N, head_dim]
    return freqs.cos(), freqs.sin()
