# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for the InternVL3 text decoder.

The text decoder of InternVL3-1B has 14 query heads and 2 KV heads. At TP 2,
each rank gets 7 query heads and 1 KV head. The fused decode attention kernel
needs an even number of query heads on each rank. These loaders add zero
query heads at the end of each rank's shard, so each rank holds
``q_heads_per_rank_padded`` heads. A zero query head gives an attention output
that the zero rows of the O projection then remove. Thus the padding does not
change the model output.

The loaders also pad the hidden dimension with zeros (896 to 1024 for
InternVL3-1B). A zero input row does not change a projection, and a zero
output column stays zero.

The checkpoint stores separate Q, K and V weights and biases. The loaders
fuse and shard them for one TP rank.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def _pad_rows(w: torch.Tensor, rows: int | None) -> torch.Tensor:
    """Add zero rows at the end of a 2-D tensor to get ``rows`` rows.

    Args:
        w: ``[r, c]`` tensor.
        rows: Number of rows of the result. None returns ``w`` unchanged.

    Returns:
        ``[rows, c]`` tensor.

    Example:
        >>> _pad_rows(torch.ones(2, 3), 4).shape
        torch.Size([4, 3])
    """
    if rows is None or rows == w.shape[0]:
        return w
    if rows < w.shape[0]:
        raise ValueError(
            f"Padded size {rows} is smaller than the tensor size {w.shape[0]}. "
            "Set the padded size to the tensor size or larger."
        )
    return torch.cat([w, w.new_zeros(rows - w.shape[0], w.shape[1])], dim=0)


def padded_qkv_weight_loader(
    q_heads_per_rank: int,
    q_heads_per_rank_padded: int,
    kv_heads_per_rank: int,
    head_dim: int,
    num_kv_replicas: int = 1,
    hidden_size_padded: int | None = None,
) -> SafetensorsWeightLoader:
    """Fuse the Q, K and V weights of one TP rank and pad the query heads.

    The checkpoint stores each weight as ``[out_features, hidden]``. The
    result is ``[hidden, (q_padded + 2 * kv) * head_dim]``, the input-major
    layout that ``NF.qkv_proj`` and ``NF.attention_decode`` use.

    Args:
        q_heads_per_rank: Number of real query heads on each rank.
        q_heads_per_rank_padded: Number of query heads on each rank after
            padding. It must be equal to or larger than ``q_heads_per_rank``.
        kv_heads_per_rank: Number of KV heads on each rank.
        head_dim: Dimension of one head.
        num_kv_replicas: Number of ranks that share one KV head.
        hidden_size_padded: Number of rows of the result. The loader adds zero
            rows after the checkpoint hidden size. None adds no rows.

    Returns:
        A SafetensorsWeightLoader that expects the [Q, K, V] slices.

    Example:
        >>> loader = padded_qkv_weight_loader(7, 8, 1, 64, hidden_size_padded=1024)
        >>> set_weight_loader(attn.qkv_proj_weight, loader)  # doctest: +SKIP
    """
    q_size = q_heads_per_rank * head_dim
    q_pad = (q_heads_per_rank_padded - q_heads_per_rank) * head_dim
    kv_size = kv_heads_per_rank * head_dim

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 3, "padded_qkv_weight_loader expects [Q, K, V]"
        q_slice, k_slice, v_slice = slices
        kv_rank = rank // num_kv_replicas
        q = q_slice[rank * q_size : (rank + 1) * q_size]
        k = k_slice[kv_rank * kv_size : (kv_rank + 1) * kv_size]
        v = v_slice[kv_rank * kv_size : (kv_rank + 1) * kv_size]
        if q_pad > 0:
            q = torch.cat([q, q.new_zeros(q_pad, q.shape[1])], dim=0)
        w = torch.cat([q, k, v], dim=0).T
        return _pad_rows(w, hidden_size_padded).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def padded_qkv_bias_loader(
    q_heads_per_rank: int,
    q_heads_per_rank_padded: int,
    kv_heads_per_rank: int,
    head_dim: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Fuse the Q, K and V biases of one TP rank and pad the query heads.

    This loader is the 1-D equivalent of :func:`padded_qkv_weight_loader`.
    The padded query heads get a zero bias.

    Args:
        q_heads_per_rank: Number of real query heads on each rank.
        q_heads_per_rank_padded: Number of query heads on each rank after padding.
        kv_heads_per_rank: Number of KV heads on each rank.
        head_dim: Dimension of one head.
        num_kv_replicas: Number of ranks that share one KV head.

    Returns:
        A SafetensorsWeightLoader that expects the [Q, K, V] bias slices.

    Example:
        >>> loader = padded_qkv_bias_loader(7, 8, 1, 64)
        >>> set_weight_loader(attn.qkv_proj_bias, loader)  # doctest: +SKIP
    """
    q_size = q_heads_per_rank * head_dim
    q_pad = (q_heads_per_rank_padded - q_heads_per_rank) * head_dim
    kv_size = kv_heads_per_rank * head_dim

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 3, "padded_qkv_bias_loader expects [Q, K, V]"
        q_slice, k_slice, v_slice = slices
        kv_rank = rank // num_kv_replicas
        q = q_slice[rank * q_size : (rank + 1) * q_size]
        k = k_slice[kv_rank * kv_size : (kv_rank + 1) * kv_size]
        v = v_slice[kv_rank * kv_size : (kv_rank + 1) * kv_size]
        if q_pad > 0:
            q = torch.cat([q, q.new_zeros(q_pad)], dim=0)
        return torch.cat([q, k, v], dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def padded_o_proj_weight_loader(
    q_heads_per_rank: int,
    q_heads_per_rank_padded: int,
    head_dim: int,
    hidden_size_padded: int | None = None,
) -> SafetensorsWeightLoader:
    """Shard the O projection on its input dimension and pad the query heads.

    The checkpoint stores ``o_proj.weight`` as ``[hidden, num_heads * head_dim]``.
    The result is ``[q_padded * head_dim, hidden]``. The rows of the padded
    heads are zero, so the padded heads do not change the output.

    Args:
        q_heads_per_rank: Number of real query heads on each rank.
        q_heads_per_rank_padded: Number of query heads on each rank after padding.
        head_dim: Dimension of one head.
        hidden_size_padded: Number of columns of the result. The loader adds
            zero columns after the checkpoint hidden size. None adds no columns.

    Returns:
        A SafetensorsWeightLoader for the O projection weight.

    Example:
        >>> loader = padded_o_proj_weight_loader(7, 8, 64, hidden_size_padded=1024)
        >>> set_weight_loader(attn.o_proj_weight, loader)  # doctest: +SKIP
    """
    shard = q_heads_per_rank * head_dim
    pad = (q_heads_per_rank_padded - q_heads_per_rank) * head_dim

    def transform(slices, rank: int) -> torch.Tensor:
        w = slices[0][:, rank * shard : (rank + 1) * shard].T
        if pad > 0:
            w = torch.cat([w, w.new_zeros(pad, w.shape[1])], dim=0)
        return _pad_rows(w.T, hidden_size_padded).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)
