# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for Phi-3-Vision.

The checkpoint stores each ``nn.Linear`` weight as ``[out, in]``. The model
keeps each projection weight as ``[in, out]`` for the NKI kernels, so each
loader transposes after it selects the rank shard.

Fused checkpoint tensors:

- ``self_attn.qkv_proj.weight`` is ``[Q_all | K_all | V_all]`` on dim 0. A
  contiguous row slice gives rank 0 only Q rows, so the loader selects the
  rank heads from each of the 3 parts.
- ``mlp.gate_up_proj.weight`` is ``[gate | up]`` on dim 0. The loader selects
  the rank rows from one half.

Padded head layout: the text attention keeps each head of width 96 as
``[d0..d47, 0 x 16, d48..d95, 0 x 16]`` of width 128. ``pad_head_dim`` makes
this layout. See ``Phi3VTextAttention``.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def pad_head_dim(
    tensor: torch.Tensor, dim: int, head_dim: int, padded_head_dim: int
) -> torch.Tensor:
    """Put each head on ``dim`` in the padded layout with zeros.

    The size of ``dim`` is ``num_heads * head_dim``. Each head is two halves of
    ``head_dim // 2``. The function adds ``(padded_head_dim - head_dim) // 2``
    zeros after each half. RoPE then pairs the same elements as before.

    Args:
        tensor: The input tensor.
        dim: The dimension that holds the heads.
        head_dim: The real head dimension. It must be even.
        padded_head_dim: The padded head dimension. It must be even and not
            smaller than ``head_dim``.

    Returns:
        A tensor with ``num_heads * padded_head_dim`` elements on ``dim``.

    Example:
        >>> x = torch.arange(96.0).view(1, 96)
        >>> y = pad_head_dim(x, 1, 96, 128)
        >>> y.shape, float(y[0, 48]), float(y[0, 64])
        (torch.Size([1, 128]), 0.0, 48.0)
    """
    if head_dim % 2 or padded_head_dim % 2 or padded_head_dim < head_dim:
        raise ValueError(
            f"head_dim {head_dim} and padded_head_dim {padded_head_dim} are not "
            f"valid. Use even values with padded_head_dim >= head_dim."
        )
    if padded_head_dim == head_dim:
        return tensor
    dim = dim % tensor.dim()
    size = tensor.shape[dim]
    if size % head_dim:
        raise ValueError(
            f"Dimension {dim} has size {size}. This is not a multiple of "
            f"head_dim {head_dim}."
        )
    half, padded_half = head_dim // 2, padded_head_dim // 2
    moved = tensor.movedim(dim, -1)
    lead = moved.shape[:-1]
    halves = moved.reshape(*lead, size // head_dim, 2, half)
    out = halves.new_zeros(*lead, size // head_dim, 2, padded_half)
    out[..., :half] = halves
    out = out.reshape(*lead, (size // head_dim) * padded_head_dim)
    return out.movedim(-1, dim).contiguous()


def text_qkv_weight_loader(
    num_heads: int,
    num_kv_heads: int,
    num_heads_per_rank: int,
    num_kv_heads_per_rank: int,
    head_dim: int,
    num_kv_replicas: int = 1,
    padded_head_dim: int | None = None,
) -> SafetensorsWeightLoader:
    """Select the rank heads of the fused ``qkv_proj.weight`` of the decoder.

    Args:
        num_heads: Total Q head count.
        num_kv_heads: Total KV head count.
        num_heads_per_rank: Q heads on each rank.
        num_kv_heads_per_rank: KV heads on each rank.
        head_dim: Head dimension.
        num_kv_replicas: Ranks that share one KV head. 1 when TP <= KV heads.
        padded_head_dim: The width of each head in the output. Each pad slot
            gets a zero column. ``None`` gives ``head_dim``.

    Returns:
        A loader that gives ``[hidden, (q + 2 * kv) * padded_head_dim]`` for
        a rank.

    Example:
        >>> loader = text_qkv_weight_loader(32, 32, 2, 2, 96, padded_head_dim=128)
    """
    padded = padded_head_dim or head_dim
    q_total = num_heads * head_dim
    kv_total = num_kv_heads * head_dim
    q_rank = num_heads_per_rank * head_dim
    kv_rank = num_kv_heads_per_rank * head_dim

    def transform(slices, rank):
        kv_index = rank // num_kv_replicas
        q = slices[0][rank * q_rank : (rank + 1) * q_rank]
        k_start = q_total + kv_index * kv_rank
        k = slices[0][k_start : k_start + kv_rank]
        v_start = q_total + kv_total + kv_index * kv_rank
        v = slices[0][v_start : v_start + kv_rank]
        parts = [pad_head_dim(t, 0, head_dim, padded) for t in (q, k, v)]
        return torch.cat(parts, dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def text_o_proj_weight_loader(
    num_heads_per_rank: int, head_dim: int, padded_head_dim: int | None = None
) -> SafetensorsWeightLoader:
    """Select the rank input columns of ``o_proj.weight`` and transpose them.

    Args:
        num_heads_per_rank: Q heads on each rank.
        head_dim: Head dimension.
        padded_head_dim: The width of each head in the output. Each pad slot
            gets a zero row. ``None`` gives ``head_dim``.

    Returns:
        A loader that gives ``[num_heads_per_rank * padded_head_dim, hidden]``.

    Example:
        >>> loader = text_o_proj_weight_loader(2, 96, padded_head_dim=128)
    """
    padded = padded_head_dim or head_dim
    shard = num_heads_per_rank * head_dim

    def transform(slices, rank):
        cols = slices[0][:, rank * shard : (rank + 1) * shard]
        return pad_head_dim(cols.T, 0, head_dim, padded)

    return SafetensorsWeightLoader(transform=transform)


def text_gate_up_weight_loader(
    intermediate_size: int, intermediate_size_per_rank: int, part: int
) -> SafetensorsWeightLoader:
    """Select the rank rows of one half of the fused ``gate_up_proj.weight``.

    Args:
        intermediate_size: Total intermediate size. The fused tensor has
            ``2 * intermediate_size`` rows.
        intermediate_size_per_rank: Intermediate rows on each rank.
        part: 0 selects the gate half. 1 selects the up half.

    Returns:
        A loader that gives ``[hidden, intermediate_size_per_rank]``.

    Example:
        >>> gate = text_gate_up_weight_loader(8192, 512, part=0)
    """
    if part not in (0, 1):
        raise ValueError(f"part is {part}. Use 0 for gate or 1 for up.")
    offset = part * intermediate_size

    def transform(slices, rank):
        start = offset + rank * intermediate_size_per_rank
        rows = slices[0][start : start + intermediate_size_per_rank]
        return rows.T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def column_parallel_weight_loader(shard_size: int) -> SafetensorsWeightLoader:
    """Select output rows ``[rank * shard_size, (rank + 1) * shard_size)`` and transpose.

    Example:
        >>> loader = column_parallel_weight_loader(256)
    """

    def transform(slices, rank):
        rows = slices[0][rank * shard_size : (rank + 1) * shard_size]
        return rows.T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def column_parallel_bias_loader(shard_size: int) -> SafetensorsWeightLoader:
    """Select the rank part of a bias of a column-parallel projection.

    Example:
        >>> loader = column_parallel_bias_loader(256)
    """

    def transform(slices, rank):
        return slices[0][rank * shard_size : (rank + 1) * shard_size]

    return SafetensorsWeightLoader(transform=transform)


def row_parallel_weight_loader(shard_size: int) -> SafetensorsWeightLoader:
    """Select input columns ``[rank * shard_size, (rank + 1) * shard_size)`` and transpose.

    Example:
        >>> loader = row_parallel_weight_loader(64)
    """

    def transform(slices, rank):
        cols = slices[0][:, rank * shard_size : (rank + 1) * shard_size]
        return cols.T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def clip_qkv_weight_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Fuse the separate CLIP ``q/k/v_proj.weight`` into the rank QKV weight.

    Example:
        >>> loader = clip_qkv_weight_loader(1, 64)
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        parts = [s[rank * hd : (rank + 1) * hd] for s in slices]
        return torch.cat(parts, dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def clip_qkv_bias_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Fuse the separate CLIP ``q/k/v_proj.bias`` into the rank QKV bias.

    Example:
        >>> loader = clip_qkv_bias_loader(1, 64)
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        return torch.cat([s[rank * hd : (rank + 1) * hd] for s in slices], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def patch_embed_weight_loader(padded_dim: int) -> SafetensorsWeightLoader:
    """Pack the CLIP patch convolution weight as a zero-padded GEMM weight.

    The convolution has stride equal to its kernel size, so it is a GEMM on
    non-overlapped patches. The loader flattens ``[C_out, C_in, kh, kw]`` to
    ``[C_in * kh * kw, C_out]`` in ``(c, kh, kw)`` order. Then it pads the
    rows with zeros to ``padded_dim``. The activations use the same order and
    the same zero padding, so the pad rows add 0 to each output.

    Args:
        padded_dim: Row count after the padding. It must be a multiple of 128.

    Example:
        >>> loader = patch_embed_weight_loader(640)
    """

    def transform(slices, rank):
        del rank
        weight = slices[0][:]
        out_channels = weight.shape[0]
        flat = weight.reshape(out_channels, -1).T  # [C_in * kh * kw, C_out]
        if flat.shape[0] > padded_dim:
            raise ValueError(
                f"Patch dimension {flat.shape[0]} is larger than padded_dim "
                f"{padded_dim}. Increase padded_dim."
            )
        out = flat.new_zeros(padded_dim, out_channels)
        out[: flat.shape[0]] = flat
        return out

    return SafetensorsWeightLoader(transform=transform)
