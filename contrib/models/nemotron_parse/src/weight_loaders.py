# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint transforms for the Nemotron-Parse RADIO encoder and neck.

The checkpoint stores some encoder tensors in a layout that the encoder does not
use directly. These loaders change the layout one time, at load time:

- ``pos_embed`` holds a 128 x 128 grid for the CPE maximum size of 2048. The
  encoder uses one fixed image size, so the loader crops the grid to the patch
  grid of that size.
- ``conv1`` is a 1x1 convolution. The loader gives it as a linear weight.
- ``conv2`` is a 1x4 convolution with stride 4 along the width. The loader gives
  it as a linear weight on 4 merged patch columns.
- The ViT ``attn.qkv`` weight and bias are fused as ``[Q_all | K_all | V_all]``.
  The loaders give each rank its heads of Q, K and V (adapted from
  ``vllm_neuron/model/qwen3_vl/weight_loaders.py`` at v0.32.0.1.3.0).
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def pos_embed_crop_loader(
    pos_embed_grid: int, grid_h: int, grid_w: int
) -> SafetensorsWeightLoader:
    """Crop the RADIO position embedding to the patch grid of the image.

    RADIO uses the top-left crop of the CPE grid in eval mode when the image
    patch grid is smaller than the CPE grid.

    Args:
        pos_embed_grid: Side of the square CPE grid (``cpe_max_size // patch``).
        grid_h: Patch rows of the image.
        grid_w: Patch columns of the image.

    Returns:
        A loader that gives ``[grid_h * grid_w, hidden]``.
    """

    def transform(slices, rank):
        w = slices[0][:]  # [1, G*G, hidden]
        hidden = w.shape[-1]
        w = w.reshape(pos_embed_grid, pos_embed_grid, hidden)
        return w[:grid_h, :grid_w].reshape(grid_h * grid_w, hidden)

    return SafetensorsWeightLoader(transform=transform)


def conv1x1_as_linear_loader() -> SafetensorsWeightLoader:
    """Give a ``[out, in, 1]`` 1x1 convolution weight as ``[in, out]``."""

    def transform(slices, rank):
        w = slices[0][:]  # [out, in, 1]
        return w.reshape(w.shape[0], w.shape[1]).T

    return SafetensorsWeightLoader(transform=transform)


def column_merge_conv_as_linear_loader() -> SafetensorsWeightLoader:
    """Give a ``[out, in, 1, k]`` convolution weight as ``[k * in, out]``.

    The input rows of the linear weight have the order ``(k, in)``. This order
    matches a view of ``k`` adjacent patch columns as one row of ``k * in``.
    """

    def transform(slices, rank):
        w = slices[0][:]  # [out, in, 1, k]
        out_ch, in_ch, _, k = w.shape
        w = w[:, :, 0, :].permute(0, 2, 1).reshape(out_ch, k * in_ch)
        return w.T

    return SafetensorsWeightLoader(transform=transform)


def fused_qkv_weight_loader(
    num_heads_per_rank: int, head_dim: int, hidden_size: int
) -> SafetensorsWeightLoader:
    """Shard a fused ``[3 * H, H]`` QKV weight by heads. Give ``[H, 3 * hd]``.

    Rank ``r`` takes the rows ``[r * hd, (r + 1) * hd)`` of each of Q, K and V,
    where ``hd = num_heads_per_rank * head_dim``.

    Args:
        num_heads_per_rank: Attention heads for each TP rank.
        head_dim: Dimension of one head.
        hidden_size: The ViT width ``H``.

    Returns:
        The loader. The result is transposed to the ``[in, out]`` layout of
        ``NF.qkv_proj``.
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        w = slices[0][:]  # [3 * H, H]
        parts = [
            w[i * hidden_size + rank * hd : i * hidden_size + (rank + 1) * hd]
            for i in range(3)
        ]
        return torch.cat(parts, dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def fused_qkv_bias_loader(
    num_heads_per_rank: int, head_dim: int, hidden_size: int
) -> SafetensorsWeightLoader:
    """Shard a fused ``[3 * H]`` QKV bias by heads, as ``fused_qkv_weight_loader``."""
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        b = slices[0][:]  # [3 * H]
        parts = [
            b[i * hidden_size + rank * hd : i * hidden_size + (rank + 1) * hd]
            for i in range(3)
        ]
        return torch.cat(parts, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def transposed_loader() -> SafetensorsWeightLoader:
    """Give an ``[out, in]`` linear weight as ``[in, out]`` with no sharding."""

    def transform(slices, rank):
        return slices[0][:].T

    return SafetensorsWeightLoader(transform=transform)


def fused_head_shard_loader(
    shard_size: int, is_weight: bool
) -> SafetensorsWeightLoader:
    """Shard each checkpoint tensor on its output dimension and concatenate.

    The decoder fuses separate projections (for example ``q_proj``, ``k_proj``
    and ``v_proj``) into one parameter. Each rank takes the rows
    ``[rank * shard_size, (rank + 1) * shard_size)`` of each tensor. The loader
    concatenates the shards in the mapping order, on the last dimension.

    Args:
        shard_size: Output features for each rank, for each tensor.
        is_weight: True for an ``[out, in]`` weight. The result is then
            ``[in, n * shard_size]``. False for a bias. The result is then
            ``[n * shard_size]``.

    Returns:
        The loader.

    Example:
        >>> loader = fused_head_shard_loader(shard_size=128, is_weight=True)
    """

    def transform(slices, rank):
        start, end = rank * shard_size, (rank + 1) * shard_size
        parts = []
        for s in slices:
            part = s[start:end]
            parts.append(part.T if is_weight else part)
        return torch.cat(parts, dim=-1)

    return SafetensorsWeightLoader(transform=transform)


def as_dtype(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast a tensor to ``dtype`` if its dtype is different."""
    return t if t.dtype == dtype else t.to(dtype)
