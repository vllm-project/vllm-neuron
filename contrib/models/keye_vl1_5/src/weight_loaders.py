# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for the Keye-VL-1.5 vision encoder.

The SigLIP checkpoint stores the vision Q, K and V projections as three
separate tensors. These loaders take the head slice of the rank from each
tensor and fuse the slices into the per-rank QKV layout of ``NF.qkv_proj``.

The vision MLP intermediate size (4304) gives 538 columns on each of 8 ranks.
The loaders pad each shard with zeros to a multiple of 128 columns. The pad is
exact, because ``gelu(0) == 0`` and the zero rows of ``fc2`` add nothing.

At vision TP1 the padded shard has 4352 columns. This is more than the 4096
columns that the ``NF.mlp`` prefill kernel accepts. ``mlp_intermediate_chunks``
gives the column ranges for one kernel call each.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    sharding_weight_loader_with_padding,
)

# The NKI MLP kernel tiles the intermediate dimension in blocks of 128.
MLP_INTERMEDIATE_ALIGN = 128
# The prefill (CTE) arm of the NF.mlp kernel gate accepts an intermediate
# dimension of 8 PSUM banks x 512 columns at most (see _can_use_kernel in
# vllm_neuron/functional/mlp.py). The vision hidden size 1152 is too small
# for the I-sharding that raises this limit.
MLP_MAX_INTERMEDIATE_PER_CALL = 8 * 512


def mlp_intermediate_chunks(padded_per_rank: int) -> list[tuple[int, int]]:
    """Split the padded intermediate columns into kernel-sized ranges.

    Each range has a multiple of 128 columns and a maximum of
    ``MLP_MAX_INTERMEDIATE_PER_CALL`` columns. The ranges have almost equal
    sizes. One ``NF.mlp`` call runs for each range, and the caller adds the
    partial outputs. The split is exact, because each output column of fc2 is
    a sum over the intermediate columns.

    Args:
        padded_per_rank: The padded intermediate columns of one rank. The value
            must be a multiple of 128.

    Returns:
        A list of ``(start, end)`` column ranges that cover the columns.

    Raises:
        ValueError: If the column count is not a positive multiple of 128.

    Example:
        >>> mlp_intermediate_chunks(640)
        [(0, 640)]
        >>> mlp_intermediate_chunks(4352)
        [(0, 2176), (2176, 4352)]
    """
    align = MLP_INTERMEDIATE_ALIGN
    if padded_per_rank <= 0 or padded_per_rank % align != 0:
        raise ValueError(
            f"Intermediate size {padded_per_rank} is not a positive multiple of "
            f"{align}. Pad the shard with padded_intermediate_size first."
        )
    limit = MLP_MAX_INTERMEDIATE_PER_CALL
    num_chunks = -(-padded_per_rank // limit)
    chunk = -(-padded_per_rank // (num_chunks * align)) * align
    return [
        (start, min(start + chunk, padded_per_rank))
        for start in range(0, padded_per_rank, chunk)
    ]


def padded_intermediate_size(intermediate_per_rank: int) -> int:
    """Return the per-rank intermediate size, rounded up to the tile size.

    Args:
        intermediate_per_rank: The unpadded intermediate columns of one rank.

    Returns:
        The padded column count.

    Example:
        >>> padded_intermediate_size(538)
        640
    """
    align = MLP_INTERMEDIATE_ALIGN
    return ((intermediate_per_rank + align - 1) // align) * align


def split_qkv_weight_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Return a loader that fuses separate Q, K and V weights for one rank.

    The mapping must give three checkpoint keys in the order Q, K, V. Each
    checkpoint tensor has the shape ``[H, H]``. The rank takes rows
    ``[r * hd, (r + 1) * hd)`` of each tensor, with
    ``hd = num_heads_per_rank * head_dim``.

    Args:
        num_heads_per_rank: The attention heads of one rank.
        head_dim: The dimension of one head.

    Returns:
        A loader that gives the ``[H, 3 * hd]`` parameter of the rank.

    Example:
        >>> loader = split_qkv_weight_loader(2, 72)
        >>> set_weight_loader(attn.qkv_weight, loader)
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        assert len(slices) == 3, "Supply the Q, K and V checkpoint keys."
        parts = [s[rank * hd : (rank + 1) * hd] for s in slices]  # 3 x [hd, H]
        return torch.cat(parts, dim=0).T.contiguous()  # [H, 3 * hd]

    return SafetensorsWeightLoader(transform=transform)


def split_qkv_bias_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Return a loader that fuses separate Q, K and V biases for one rank.

    Args:
        num_heads_per_rank: The attention heads of one rank.
        head_dim: The dimension of one head.

    Returns:
        A loader that gives the ``[3 * hd]`` bias of the rank.

    Example:
        >>> set_weight_loader(attn.qkv_bias, split_qkv_bias_loader(2, 72))
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        assert len(slices) == 3, "Supply the Q, K and V checkpoint keys."
        return torch.cat([s[rank * hd : (rank + 1) * hd] for s in slices], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def padded_mlp_loaders(
    intermediate_per_rank: int, num_shards: int
) -> dict[str, SafetensorsWeightLoader]:
    """Return the sharding loaders of the padded vision MLP.

    The parameters use the ``in_out`` layout: ``fc1_weight`` is
    ``[H, I_pad]``, ``fc1_bias`` is ``[I_pad]`` and ``fc2_weight`` is
    ``[I_pad, H]``.

    Args:
        intermediate_per_rank: The unpadded intermediate columns of one rank.
        num_shards: The vision tensor-parallel degree.

    Returns:
        A dict with the keys ``fc1_weight``, ``fc1_bias`` and ``fc2_weight``.

    Example:
        >>> loaders = padded_mlp_loaders(538, 8)
        >>> set_weight_loader(mlp.fc1_weight, loaders["fc1_weight"])
    """
    padded = padded_intermediate_size(intermediate_per_rank)
    common = dict(
        shard_size=intermediate_per_rank,
        num_shards=num_shards,
        padded_size=padded,
        unpadded_size=intermediate_per_rank,
    )
    return {
        "fc1_weight": sharding_weight_loader_with_padding(
            shard_dim=1, is_storage_transposed=True, pad_dim=1, **common
        ),
        # The bias is 1-D. pad_dim=1 pads the last dimension.
        "fc1_bias": sharding_weight_loader_with_padding(
            shard_dim=0, pad_dim=1, **common
        ),
        "fc2_weight": sharding_weight_loader_with_padding(
            shard_dim=0, is_storage_transposed=True, pad_dim=0, **common
        ),
    }


def patch_embed_weight_loader() -> SafetensorsWeightLoader:
    """Return a loader that flattens the Conv2d patch weight into a matmul weight.

    The checkpoint tensor has the shape ``[D, C, P, P]``. The loader gives the
    ``[C * P * P, D]`` matrix, so ``patches @ weight`` equals the convolution
    for a stride equal to the kernel size.

    Returns:
        A loader that gives the ``[C * P * P, D]`` weight.

    Example:
        >>> set_weight_loader(embed.weight, patch_embed_weight_loader())
    """

    def transform(slices, rank):
        w = slices[0][:]  # [D, C, P, P]
        return w.reshape(w.shape[0], -1).T.contiguous()  # [C * P * P, D]

    return SafetensorsWeightLoader(transform=transform)
