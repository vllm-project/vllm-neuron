# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for H2OVL-Mississippi.

Text decoder
------------
The checkpoint head_dim is 80. The fused QKV kernel and the decode attention
kernel need a head_dim that divides 512, so the model pads each head to 128.
The pad layout keeps the rotate_half pairs of RoPE together:

- Real dims ``[0:40]`` go to padded dims ``[0:40]``.
- Real dims ``[40:80]`` go to padded dims ``[64:104]``.
- All other padded dims are zero.

A real pair ``(j, j + 40)`` then becomes the padded pair ``(j, j + 64)``. This
is the rotate_half pair for a head_dim of 128. The zero dims add nothing to
``q . k`` and give zero attention output, so the result is exact.

Vision encoder
--------------
The patch embedding is a Conv2d with stride equal to the kernel. The model
runs it as one matmul over unfolded patches, so the loader reshapes the conv
weight to ``[C * P * P, hidden]``.

The fused QKV weight and bias of each vision layer store ``[Q_all | K_all |
V_all]``. A contiguous row slice would give one rank all of Q and none of K
and V, so the vision QKV loaders take the heads of the rank from each of the
three parts.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def vis_qkv_weight_loader(
    num_heads_per_rank: int,
    head_dim: int,
    vis_hidden_size: int,
) -> SafetensorsWeightLoader:
    """Loader for the fused QKV weight of one vision layer on one TP rank.

    Adapted from ``vllm_neuron/model/qwen3_vl/weight_loaders.py``. The
    checkpoint weight is ``[3 * H, H]``. Rank ``r`` takes rows
    ``[r * hd, (r + 1) * hd)`` of Q, of K and of V, where
    ``hd = num_heads_per_rank * head_dim``.

    Args:
        num_heads_per_rank: Vision heads on one rank.
        head_dim: Vision head dimension.
        vis_hidden_size: Vision hidden size ``H``.

    Returns:
        A loader that gives ``[H, 3 * hd]`` (the transposed fused weight).

    Example:
        >>> loader = vis_qkv_weight_loader(4, 64, 1024)
    """
    hd = num_heads_per_rank * head_dim
    H = vis_hidden_size

    def transform(slices, rank):
        w = slices[0][:]
        q = w[rank * hd : (rank + 1) * hd]
        k = w[H + rank * hd : H + (rank + 1) * hd]
        v = w[2 * H + rank * hd : 2 * H + (rank + 1) * hd]
        return torch.cat([q, k, v], dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def vis_qkv_bias_loader(
    num_heads_per_rank: int,
    head_dim: int,
    vis_hidden_size: int,
) -> SafetensorsWeightLoader:
    """Loader for the fused QKV bias of one vision layer on one TP rank.

    Adapted from ``vllm_neuron/model/qwen3_vl/weight_loaders.py``. The same
    split as ``vis_qkv_weight_loader``, for the ``[3 * H]`` bias.

    Returns:
        A loader that gives ``[3 * hd]``.

    Example:
        >>> loader = vis_qkv_bias_loader(4, 64, 1024)
    """
    hd = num_heads_per_rank * head_dim
    H = vis_hidden_size

    def transform(slices, rank):
        b = slices[0][:]
        bq = b[rank * hd : (rank + 1) * hd]
        bk = b[H + rank * hd : H + (rank + 1) * hd]
        bv = b[2 * H + rank * hd : 2 * H + (rank + 1) * hd]
        return torch.cat([bq, bk, bv], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def pad_head_dim(x: torch.Tensor, head_dim: int, padded_head_dim: int) -> torch.Tensor:
    """Pad each head on dim 0 of a 2D tensor from head_dim to padded_head_dim.

    Args:
        x: ``[num_heads * head_dim, N]`` tensor.
        head_dim: Real head dimension (even).
        padded_head_dim: Padded head dimension (even, >= head_dim).

    Returns:
        ``[num_heads * padded_head_dim, N]`` tensor in the split-half layout.

    Example:
        >>> w = torch.randn(2 * 80, 16)
        >>> pad_head_dim(w, 80, 128).shape
        torch.Size([256, 16])
    """
    rows, cols = x.shape
    num_heads = rows // head_dim
    half = head_dim // 2
    padded_half = padded_head_dim // 2
    x = x.reshape(num_heads, head_dim, cols)
    out = x.new_zeros(num_heads, padded_head_dim, cols)
    out[:, :half] = x[:, :half]
    out[:, padded_half : padded_half + half] = x[:, half:]
    return out.reshape(num_heads * padded_head_dim, cols)


def _rank_heads(
    rank: int,
    num_q_heads_per_rank: int,
    num_kv_heads_per_rank: int,
    num_kv_replicas: int,
) -> tuple[list[int], list[int]]:
    """Return the global Q heads and KV heads that one TP rank holds."""
    q_heads = list(
        range(rank * num_q_heads_per_rank, (rank + 1) * num_q_heads_per_rank)
    )
    if num_kv_replicas > 1:
        kv_heads = [rank // num_kv_replicas]
    else:
        kv_heads = list(
            range(rank * num_kv_heads_per_rank, (rank + 1) * num_kv_heads_per_rank)
        )
    return q_heads, kv_heads


def _rows_for_heads(slice_obj, heads: list[int], head_dim: int) -> torch.Tensor:
    """Read the checkpoint rows of the given heads from an ``[out, in]`` slice."""
    parts = [slice_obj[h * head_dim : (h + 1) * head_dim] for h in heads]
    return torch.cat(parts, dim=0)


def padded_qkv_weight_loader(
    num_q_heads_per_rank: int,
    num_kv_heads_per_rank: int,
    num_kv_replicas: int,
    head_dim: int,
    padded_head_dim: int,
) -> SafetensorsWeightLoader:
    """Loader for the fused, head-padded QKV weight of one TP rank.

    The mapping must give three checkpoint keys in the order q, k, v. Each key
    holds an ``[num_heads * head_dim, hidden]`` weight.

    Args:
        num_q_heads_per_rank: Q heads on one rank.
        num_kv_heads_per_rank: KV heads on one rank.
        num_kv_replicas: Ranks that share one KV head (1 if no replication).
        head_dim: Real head dimension.
        padded_head_dim: Padded head dimension.

    Returns:
        A loader that gives ``[hidden, (nq + 2 * nkv) * padded_head_dim]``.

    Example:
        >>> loader = padded_qkv_weight_loader(2, 1, 2, 80, 128)
    """

    def transform(slices, rank):
        q_heads, kv_heads = _rank_heads(
            rank, num_q_heads_per_rank, num_kv_heads_per_rank, num_kv_replicas
        )
        q = _rows_for_heads(slices[0], q_heads, head_dim)
        k = _rows_for_heads(slices[1], kv_heads, head_dim)
        v = _rows_for_heads(slices[2], kv_heads, head_dim)
        fused = torch.cat(
            [
                pad_head_dim(q, head_dim, padded_head_dim),
                pad_head_dim(k, head_dim, padded_head_dim),
                pad_head_dim(v, head_dim, padded_head_dim),
            ],
            dim=0,
        )
        return fused.T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def padded_o_proj_weight_loader(
    num_q_heads_per_rank: int,
    head_dim: int,
    padded_head_dim: int,
) -> SafetensorsWeightLoader:
    """Loader for the head-padded, row-sharded o_proj weight of one TP rank.

    The checkpoint o_proj weight is ``[hidden, num_heads * head_dim]``.

    Args:
        num_q_heads_per_rank: Q heads on one rank.
        head_dim: Real head dimension.
        padded_head_dim: Padded head dimension.

    Returns:
        A loader that gives ``[nq * padded_head_dim, hidden]``.

    Example:
        >>> loader = padded_o_proj_weight_loader(2, 80, 128)
    """

    def transform(slices, rank):
        width = num_q_heads_per_rank * head_dim
        cols = slices[0][:, rank * width : (rank + 1) * width]  # [hidden, nq*hd]
        return pad_head_dim(cols.T.contiguous(), head_dim, padded_head_dim)

    return SafetensorsWeightLoader(transform=transform)


def patch_embedding_weight_loader() -> SafetensorsWeightLoader:
    """Loader that turns the Conv2d patch weight into a matmul weight.

    The checkpoint weight is ``[hidden, C, P, P]``. The result is
    ``[C * P * P, hidden]``, in the (c, kh, kw) order of the unfolded patch.

    Example:
        >>> loader = patch_embedding_weight_loader()
    """

    def transform(slices, rank):
        w = slices[0][:]
        return w.reshape(w.shape[0], -1).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def flatten_leading_loader(expected_shape: tuple[int, ...]) -> SafetensorsWeightLoader:
    """Loader that removes leading unit dims and checks the shape.

    The checkpoint stores the class embedding as ``[1, 1, H]`` and the position
    embedding as ``[1, N + 1, H]``.

    Args:
        expected_shape: The parameter shape.

    Example:
        >>> loader = flatten_leading_loader((1025, 1024))
    """

    def transform(slices, rank):
        w = slices[0][:]
        w = w.reshape(expected_shape) if w.numel() == _numel(expected_shape) else w
        if tuple(w.shape) != tuple(expected_shape):
            raise ValueError(
                f"Checkpoint tensor shape {tuple(slices[0].get_shape())} does not "
                f"match the parameter shape {tuple(expected_shape)}. Use a checkpoint "
                "with force_image_size equal to the vision image_size."
            )
        return w

    return SafetensorsWeightLoader(transform=transform)


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n
