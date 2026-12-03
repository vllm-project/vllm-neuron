# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for the LLaVA CLIP vision tower.

The checkpoint stores separate q_proj, k_proj and v_proj tensors. The vision
attention uses one fused QKV parameter with the layout [Q_r | K_r | V_r] on
each rank, where X_r holds the heads of rank r. The patch embedding is a
Conv2d with stride equal to the kernel, so the loader changes it into one
matmul weight.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def clip_qkv_weight_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Return a loader that fuses and shards the separate Q, K, V weights.

    Each checkpoint weight has the shape ``[H, H]`` (output, input). Rank ``r``
    takes rows ``[r * hd, (r + 1) * hd)`` of each one, where
    ``hd = num_heads_per_rank * head_dim``. The result is transposed to
    ``[H, 3 * hd]`` for NF.qkv_proj.

    Args:
        num_heads_per_rank: Number of attention heads on each TP rank.
        head_dim: Dimension of one attention head.

    Returns:
        A SafetensorsWeightLoader for the fused QKV weight.

    Example:
        >>> loader = clip_qkv_weight_loader(num_heads_per_rank=2, head_dim=64)
        >>> isinstance(loader, SafetensorsWeightLoader)
        True
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        if len(slices) != 3:
            raise ValueError(
                f"clip_qkv_weight_loader received {len(slices)} slices. "
                "Map the parameter to the [q_proj, k_proj, v_proj] weights."
            )
        parts = [s[rank * hd : (rank + 1) * hd] for s in slices]  # 3 x [hd, H]
        fused = torch.cat(parts, dim=0)  # [3 * hd, H]
        return fused.T.contiguous()  # [H, 3 * hd]

    return SafetensorsWeightLoader(transform=transform)


def clip_qkv_bias_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Return a loader that fuses and shards the separate Q, K, V biases.

    This loader is the bias version of :func:`clip_qkv_weight_loader`.

    Args:
        num_heads_per_rank: Number of attention heads on each TP rank.
        head_dim: Dimension of one attention head.

    Returns:
        A SafetensorsWeightLoader for the fused QKV bias ``[3 * hd]``.

    Example:
        >>> loader = clip_qkv_bias_loader(num_heads_per_rank=2, head_dim=64)
        >>> isinstance(loader, SafetensorsWeightLoader)
        True
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        if len(slices) != 3:
            raise ValueError(
                f"clip_qkv_bias_loader received {len(slices)} slices. "
                "Map the parameter to the [q_proj, k_proj, v_proj] biases."
            )
        return torch.cat([s[rank * hd : (rank + 1) * hd] for s in slices], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def clip_patch_embed_loader() -> SafetensorsWeightLoader:
    """Return a loader that changes the patch Conv2d weight into a matmul weight.

    The checkpoint weight has the shape ``[D, C, P, P]``. The loader returns
    ``[C * P * P, D]``. The patch rows of the input use the same ``(C, P, P)``
    order, so ``patches @ weight`` gives the convolution output.

    Returns:
        A SafetensorsWeightLoader for the patch embedding weight. All ranks
        load the full tensor.

    Example:
        >>> isinstance(clip_patch_embed_loader(), SafetensorsWeightLoader)
        True
    """

    def transform(slices, rank):
        w = slices[0][:]  # [D, C, P, P]
        return w.reshape(w.shape[0], -1).T.contiguous()  # [C * P * P, D]

    return SafetensorsWeightLoader(transform=transform)
