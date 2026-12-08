# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Host-side helpers for the Mage-VL vision tower.

The vision tower uses a 3D (t, h, w) RoPE with a 4:6:6 frequency split and
an interleaved rotate_half. The attention of ``vision_encoder.py`` uses the
split rotate_half, over the two halves of each head. A fixed per-head
permutation of the Q and K channels makes the two forms equal:

* Permute the Q and K weight rows and biases of each head with
  ``rope_channel_permutation``.
* Permute the cos and sin tables with the same permutation.

Attention scores do not change, because Q and K get the same permutation. V
does not change.
"""

from __future__ import annotations

import torch


def rope_channel_permutation(head_dim: int) -> torch.Tensor:
    """Return the per-head channel permutation for the interleaved RoPE.

    The permutation puts the even channels first and the odd channels second.
    Then the split rotate_half ``cat(-x[half:], x[:half])`` on the permuted
    channels gives the interleaved rotate_half on the original channels.

    Args:
        head_dim: Dimension of one attention head. The value must be even.

    Returns:
        ``[head_dim]`` int64 index tensor.

    Example:
        >>> rope_channel_permutation(4).tolist()
        [0, 2, 1, 3]
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim {head_dim} is odd. Use an even head_dim.")
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)]).to(
        torch.int64
    )


def build_patch_positions(
    t: int, h: int, w: int, spatial_merge_size: int = 2
) -> torch.Tensor:
    """Return the ``[t, h, w]`` position of each patch in merge-window order.

    The Qwen2-VL image processor writes the patches of one image in
    merge-window order. This function gives the positions in the same order.

    Args:
        t: Number of temporal patches.
        h: Number of patch rows.
        w: Number of patch columns.
        spatial_merge_size: Side of one merge window, in patches.

    Returns:
        ``[t * h * w, 3]`` int64 tensor.

    Example:
        >>> build_patch_positions(1, 2, 4, 2)[:, 2].tolist()
        [0, 1, 0, 1, 2, 3, 2, 3]
    """
    h_coords = torch.arange(h, dtype=torch.int64).repeat_interleave(w).repeat(t)
    w_coords = torch.arange(w, dtype=torch.int64).repeat(h).repeat(t)
    t_coords = torch.arange(t, dtype=torch.int64).repeat_interleave(h * w)
    positions = torch.stack([t_coords, h_coords, w_coords], dim=1)
    sms = spatial_merge_size
    if sms == 1:
        return positions
    order = (
        torch.arange(t * h * w)
        .view(t, h // sms, sms, w // sms, sms)
        .permute(0, 1, 3, 2, 4)
        .reshape(-1)
    )
    return positions[order]


def vision_rope_inv_freqs(
    head_dim: int, rope_theta: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the fp32 inverse frequencies of the t, h and w axes.

    The half dimension divides into 16 units. The t axis gets 4 units, and
    the h and w axes get 6 units each.

    Args:
        head_dim: Dimension of one attention head.
        rope_theta: RoPE base.

    Returns:
        Tuple ``(inv_t, inv_h, inv_w)`` of fp32 tensors.

    Example:
        >>> [x.numel() for x in vision_rope_inv_freqs(64, 10000.0)]
        [8, 12, 12]
    """
    half = head_dim // 2
    if half % 16 != 0:
        raise ValueError(
            f"head_dim {head_dim} does not give a 4:6:6 RoPE split. Use a "
            "head_dim that is a multiple of 32."
        )
    unit = half // 16
    sizes = (4 * unit, 6 * unit, 6 * unit)
    return tuple(
        1.0 / (rope_theta ** (torch.arange(n, dtype=torch.float32) / n)) for n in sizes
    )


def vision_rope_cos_sin(
    patch_positions: torch.Tensor,
    head_dim: int,
    rope_theta: float,
    permute: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the fp32 cos and sin tables of the vision RoPE.

    Args:
        patch_positions: ``[N, 3]`` patch positions in ``(t, h, w)`` order.
        head_dim: Dimension of one attention head.
        rope_theta: RoPE base.
        permute: If True, apply ``rope_channel_permutation`` to the channels.
            Use True for the device encoder. Use False to get the original
            interleaved layout.

    Returns:
        Tuple ``(cos, sin)``. Each tensor has the shape ``[N, head_dim]``.

    Example:
        >>> pos = build_patch_positions(1, 2, 2)
        >>> cos, sin = vision_rope_cos_sin(pos, 64, 10000.0)
        >>> cos.shape
        torch.Size([4, 64])
    """
    inv_t, inv_h, inv_w = vision_rope_inv_freqs(head_dim, rope_theta)
    pos = patch_positions.to(torch.float32)
    freqs = torch.cat(
        [
            torch.outer(pos[:, 0], inv_t),
            torch.outer(pos[:, 1], inv_h),
            torch.outer(pos[:, 2], inv_w),
        ],
        dim=-1,
    )
    emb = torch.cat([freqs, freqs], dim=-1)
    if permute:
        emb = emb[:, rope_channel_permutation(head_dim)]
    return emb.cos(), emb.sin()
