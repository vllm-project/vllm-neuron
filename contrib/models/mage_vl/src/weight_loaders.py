# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for the Mage-VL vision tower.

The checkpoint stores the fused QKV projection as ``[Q_all | K_all | V_all]``.
The loaders take the heads of one tensor-parallel rank from each part. They
also apply the RoPE channel permutation to the Q and K rows of each head.
See ``vision_rope.rope_channel_permutation``.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

from .vision_rope import rope_channel_permutation


def _permute_heads(x: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """Permute the channels of each head on dim 0 of ``x``."""
    perm = rope_channel_permutation(head_dim)
    rest = x.shape[1:]
    x = x.reshape(num_heads, head_dim, *rest)
    x = x.index_select(1, perm)
    return x.reshape(num_heads * head_dim, *rest)


def _shard_qkv(
    x: torch.Tensor,
    rank: int,
    num_heads_per_rank: int,
    head_dim: int,
    hidden_size: int,
) -> torch.Tensor:
    """Take the Q, K and V heads of one rank and permute the Q and K channels."""
    hd = num_heads_per_rank * head_dim
    q = x[rank * hd : (rank + 1) * hd]
    k = x[hidden_size + rank * hd : hidden_size + (rank + 1) * hd]
    v = x[2 * hidden_size + rank * hd : 2 * hidden_size + (rank + 1) * hd]
    q = _permute_heads(q, num_heads_per_rank, head_dim)
    k = _permute_heads(k, num_heads_per_rank, head_dim)
    return torch.cat([q, k, v], dim=0)


def mage_vis_qkv_weight_loader(
    num_heads_per_rank: int,
    head_dim: int,
    hidden_size: int,
) -> SafetensorsWeightLoader:
    """Return the loader for the fused vision QKV weight.

    The loader takes the ``[3 * H, H]`` checkpoint weight. It returns the
    ``[H, 3 * hd]`` shard of one rank, with ``hd = num_heads_per_rank *
    head_dim``. The Q and K rows of each head get the RoPE permutation.

    Args:
        num_heads_per_rank: Number of attention heads on one rank.
        head_dim: Dimension of one attention head.
        hidden_size: Vision hidden size (H).

    Returns:
        SafetensorsWeightLoader for the QKV weight.

    Example:
        >>> loader = mage_vis_qkv_weight_loader(1, 64, 1024)
    """

    def transform(slices, rank):
        w = slices[0][:]
        fused = _shard_qkv(w, rank, num_heads_per_rank, head_dim, hidden_size)
        return fused.T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def mage_vis_qkv_bias_loader(
    num_heads_per_rank: int,
    head_dim: int,
    hidden_size: int,
) -> SafetensorsWeightLoader:
    """Return the loader for the fused vision QKV bias.

    The loader does the same steps as ``mage_vis_qkv_weight_loader`` on the
    1-D ``[3 * H]`` bias.

    Args:
        num_heads_per_rank: Number of attention heads on one rank.
        head_dim: Dimension of one attention head.
        hidden_size: Vision hidden size (H).

    Returns:
        SafetensorsWeightLoader for the QKV bias.

    Example:
        >>> loader = mage_vis_qkv_bias_loader(1, 64, 1024)
    """

    def transform(slices, rank):
        b = slices[0][:]
        return _shard_qkv(b, rank, num_heads_per_rank, head_dim, hidden_size)

    return SafetensorsWeightLoader(transform=transform)


def mage_patch_embed_weight_loader() -> SafetensorsWeightLoader:
    """Return the loader for the patch embedding weight.

    The checkpoint stores a Conv2d weight ``[out, C, P, P]``. The kernel size
    equals the stride, so the convolution is a matmul on flattened patches.
    The loader returns the replicated ``[C * P * P, out]`` matmul weight.

    Returns:
        SafetensorsWeightLoader for the patch embedding weight.

    Example:
        >>> loader = mage_patch_embed_weight_loader()
    """

    def transform(slices, rank):
        w = slices[0][:]
        return w.reshape(w.shape[0], -1).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)
