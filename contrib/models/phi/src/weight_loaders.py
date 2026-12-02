# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Phi weight loaders
==================

<-- MODEL-SPECIFIC: Phi applies RoPE to the first ``rotary_dim`` channels of
each head only (partial RoPE). HF Phi pairs ``(j, j + rotary_dim / 2)`` inside
the rotary channels. The fused decode kernel and the torch prefill path use
the rotate-half pairing ``(p, p + S / 2)`` over the first ``S`` channels of the
head, where ``S`` is the RoPE span (see ``phi_rope_span``). The kernel passes
the channels after ``S`` through.

The loaders permute the head channels of the Q and K weights and biases at
load time, so that the two pairings agree:

    new channel order = rot[:R/2] + pass[:N] + rot[R/2:] + pass[N:2N] + pass[2N:]

where ``R = rotary_dim``, ``N = (S - R) / 2`` and ``pass`` holds the original
channels ``R .. head_dim - 1`` in order. Then channel ``p < R/2`` pairs with
channel ``p + S / 2``, which holds the HF rotary channel ``p + R/2``. Inside the
span, the pass-through channels get ``cos = 1`` and ``sin = 0`` (see
``PhiPartialRotaryEmbedding``), so they do not rotate.

Q and K get the same permutation, so ``Q @ K^T`` does not change. V and the
output projection keep the original order. The KV cache stores the permuted K.
"""

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def _on_cpu(transform):
    """Run a loader transform with the CPU as the default device.

    The model runner loads the weights under a ``meta`` default device. Then
    the checkpoint read and each new tensor go to ``meta`` and hold no values.
    """

    def wrapped(slices, rank: int) -> torch.Tensor:
        with torch.device("cpu"):
            return transform(slices, rank)

    return wrapped


# The decode kernel ``attention_block_tkg`` applies RoPE with ``RoPE_sbuf``.
# That function accepts a RoPE width of 64 or 128 rows only.
_KERNEL_ROPE_SPANS = (64, 128)


def phi_rope_span(head_dim: int, rotary_dim: int) -> int:
    """Return the number of head channels that the RoPE stage covers.

    The result is the smallest kernel RoPE width (64 or 128) that is not
    smaller than ``rotary_dim`` and not larger than ``head_dim``. If no kernel
    width fits, the result is ``head_dim``.

    Args:
        head_dim: Channels in one attention head.
        rotary_dim: Channels that RoPE rotates.

    Returns:
        The RoPE span ``S``. The kernel cos/sin tables have ``S / 2`` rows.

    Example::

        >>> phi_rope_span(80, 32)
        64
        >>> phi_rope_span(8, 4)
        8
    """
    for span in _KERNEL_ROPE_SPANS:
        if rotary_dim <= span <= head_dim:
            return span
    return head_dim


def phi_head_dim_permutation(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """Return the head-channel permutation for the partial RoPE layout.

    Position ``p`` of the result holds the index of the original channel that
    moves to channel ``p``. The RoPE span is ``phi_rope_span(head_dim,
    rotary_dim)``.

    Args:
        head_dim: Channels in one attention head.
        rotary_dim: Channels that RoPE rotates. Must be even.

    Returns:
        A ``[head_dim]`` int64 tensor.

    Example::

        >>> phi_head_dim_permutation(8, 4).tolist()
        [0, 1, 4, 5, 2, 3, 6, 7]
    """
    span = phi_rope_span(head_dim, rotary_dim)
    if rotary_dim % 2 != 0 or (span - rotary_dim) % 2 != 0:
        raise ValueError(
            f"rotary_dim ({rotary_dim}) and the RoPE span minus rotary_dim "
            f"({span - rotary_dim}) must be even."
        )
    half_rot = rotary_dim // 2
    num_pad = (span - rotary_dim) // 2
    passthrough = list(range(rotary_dim, head_dim))
    order = (
        list(range(0, half_rot))
        + passthrough[:num_pad]
        + list(range(half_rot, rotary_dim))
        + passthrough[num_pad:]
    )
    # Make the permutation on the CPU. The caller can run under a ``meta``
    # default device, and a meta tensor holds no values.
    return torch.tensor(order, dtype=torch.long, device="cpu")


def _rank_head_rows(
    num_heads_per_rank: int,
    head_dim: int,
    perm: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    """Return the row index of each output channel inside one rank shard.

    Make each index tensor on ``device``, the device of the loaded shard.
    """
    if perm is None:
        head_order = torch.arange(head_dim, dtype=torch.long, device=device)
    else:
        head_order = perm.to(device=device, dtype=torch.long)
    base = torch.arange(num_heads_per_rank, dtype=torch.long, device=device) * head_dim
    return (base[:, None] + head_order[None, :]).reshape(-1)


def _load_rank_rows(
    slice_obj,
    rank: int,
    num_heads_per_rank: int,
    head_dim: int,
    perm: torch.Tensor | None,
) -> torch.Tensor:
    """Load the dim-0 rows of one rank and apply the head-channel order."""
    rows = num_heads_per_rank * head_dim
    start = rank * rows
    ndim = len(slice_obj.get_shape())
    index = (slice(start, start + rows),) + (slice(None),) * (ndim - 1)
    shard = slice_obj[index]
    return shard[_rank_head_rows(num_heads_per_rank, head_dim, perm, shard.device)]


def phi_fused_qkv_weight_loader(
    num_q_heads_per_rank: int,
    num_kv_heads_per_rank: int,
    head_dim: int,
    rotary_dim: int,
) -> SafetensorsWeightLoader:
    """Make a loader that fuses Q, K and V into one ``[H, qkv_size]`` shard.

    The checkpoint stores each projection as ``[out, H]``. The loader takes the
    heads of the rank, applies the partial RoPE permutation to Q and K, keeps
    V in the original order, and returns the transpose of the concatenation.

    Args:
        num_q_heads_per_rank: Query heads of one rank.
        num_kv_heads_per_rank: KV heads of one rank.
        head_dim: Channels in one head.
        rotary_dim: Channels that RoPE rotates.

    Returns:
        A loader for the slices ``[q_proj.weight, k_proj.weight, v_proj.weight]``.

    Example::

        >>> loader = phi_fused_qkv_weight_loader(4, 4, 80, 32)
        >>> # loader.load([q_slice, k_slice, v_slice], rank) -> [2560, 960]
    """
    perm = phi_head_dim_permutation(head_dim, rotary_dim)

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 3, "phi_fused_qkv_weight_loader needs q, k and v"
        q = _load_rank_rows(slices[0], rank, num_q_heads_per_rank, head_dim, perm)
        k = _load_rank_rows(slices[1], rank, num_kv_heads_per_rank, head_dim, perm)
        v = _load_rank_rows(slices[2], rank, num_kv_heads_per_rank, head_dim, None)
        return torch.cat([q, k, v], dim=0).T

    return SafetensorsWeightLoader(transform=_on_cpu(transform))


def phi_fused_qkv_bias_loader(
    num_q_heads_per_rank: int,
    num_kv_heads_per_rank: int,
    head_dim: int,
    rotary_dim: int,
) -> SafetensorsWeightLoader:
    """Make a loader that fuses the Q, K and V biases into one ``[1, qkv_size]`` shard.

    The channel order agrees with ``phi_fused_qkv_weight_loader``.

    Args:
        num_q_heads_per_rank: Query heads of one rank.
        num_kv_heads_per_rank: KV heads of one rank.
        head_dim: Channels in one head.
        rotary_dim: Channels that RoPE rotates.

    Returns:
        A loader for the slices ``[q_proj.bias, k_proj.bias, v_proj.bias]``.

    Example::

        >>> loader = phi_fused_qkv_bias_loader(4, 4, 80, 32)
        >>> # loader.load([q_b, k_b, v_b], rank) -> [1, 960]
    """
    perm = phi_head_dim_permutation(head_dim, rotary_dim)

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 3, "phi_fused_qkv_bias_loader needs q, k and v"
        q = _load_rank_rows(slices[0], rank, num_q_heads_per_rank, head_dim, perm)
        k = _load_rank_rows(slices[1], rank, num_kv_heads_per_rank, head_dim, perm)
        v = _load_rank_rows(slices[2], rank, num_kv_heads_per_rank, head_dim, None)
        return torch.cat([q, k, v], dim=0).unsqueeze(0)

    return SafetensorsWeightLoader(transform=_on_cpu(transform))


def sharded_row_bias_loader(shard_size: int) -> SafetensorsWeightLoader:
    """Make a loader that returns the ``[1, shard_size]`` bias shard of a rank.

    Args:
        shard_size: Bias elements of one rank.

    Returns:
        A loader for one 1D bias slice.

    Example::

        >>> loader = sharded_row_bias_loader(1280)
        >>> # loader.load([fc1_b], rank) -> [1, 1280]
    """

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "sharded_row_bias_loader needs one slice"
        start = rank * shard_size
        return slices[0][start : start + shard_size].unsqueeze(0)

    return SafetensorsWeightLoader(transform=_on_cpu(transform))


def replicated_row_bias_loader() -> SafetensorsWeightLoader:
    """Make a loader that returns the full bias as ``[1, n]`` on each rank.

    Returns:
        A loader for one 1D bias slice.

    Example::

        >>> loader = replicated_row_bias_loader()
        >>> # loader.load([dense_b], rank) -> [1, 2560]
    """

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "replicated_row_bias_loader needs one slice"
        return slices[0][:].unsqueeze(0)

    return SafetensorsWeightLoader(transform=_on_cpu(transform))
