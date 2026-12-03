# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for GLM-OCR.

The text decoder needs two custom loaders:

- The fused QKV loader permutes the Q and K output columns of each head.
  GLM-OCR applies RoPE to interleaved pairs (``x[0::2]``, ``x[1::2]``). The
  NKI kernels apply RoPE to split halves (``x[:d/2]``, ``x[d/2:]``). The
  permutation moves the even dims to the first half and the odd dims to the
  second half. Q and K get the same permutation, so ``q . k`` does not change.
  V and the O projection do not change.
- The gate/up loader splits the fused ``gate_up_proj`` checkpoint tensor
  ``[2 * I, H]``. The gate is the first ``I`` rows, and the up projection is
  the last ``I`` rows.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
)


def rope_interleave_to_half_perm(head_dim: int) -> torch.Tensor:
    """Return the per-head column order that changes interleaved RoPE to half-split RoPE.

    Args:
        head_dim: Dimension of one attention head. It must be even.

    Returns:
        A ``[head_dim]`` int64 CPU tensor
        ``[0, 2, ..., head_dim - 2, 1, 3, ..., head_dim - 1]``.

    Example:
        >>> rope_interleave_to_half_perm(4).tolist()
        [0, 2, 1, 3]
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim {head_dim} is odd. RoPE needs an even head_dim.")
    # Set the device explicitly. The model runner builds the model in a
    # ``torch.device("meta")`` context. Without the device argument, the index
    # is a meta tensor, and the gather on the CPU checkpoint gives NaN values.
    return torch.cat(
        [
            torch.arange(0, head_dim, 2, dtype=torch.int64, device="cpu"),
            torch.arange(1, head_dim, 2, dtype=torch.int64, device="cpu"),
        ]
    )


def permuted_fused_qkv_weight_loader(
    q_size: int,
    kv_size: int,
    head_dim: int,
    num_shards: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Fuse the Q, K and V weights and permute the Q and K head columns for half-split RoPE.

    The result has the layout ``[H, q_size + 2 * kv_size]``, the same as
    ``fused_qkv_weight_loader(shard_dim=1, is_storage_transposed=True)``.

    Args:
        q_size: Q output size on one rank (heads per rank x head_dim).
        kv_size: K output size on one rank (KV heads per rank x head_dim).
        head_dim: Dimension of one attention head.
        num_shards: Tensor-parallel degree.
        num_kv_replicas: Number of ranks that hold the same KV head.

    Returns:
        A SafetensorsWeightLoader for the fused QKV parameter.

    Example:
        >>> loader = permuted_fused_qkv_weight_loader(256, 128, 128, num_shards=8)
    """
    inner = fused_qkv_weight_loader(
        q_size=q_size,
        kv_size=kv_size,
        shard_dim=1,
        num_shards=num_shards,
        is_storage_transposed=True,
        num_kv_replicas=num_kv_replicas,
    )
    perm = rope_interleave_to_half_perm(head_dim)

    def transform(slices, rank):
        fused = inner.load(slices, rank)  # [H, q + 2 * kv]
        if fused.device != perm.device:
            raise RuntimeError(
                f"The QKV permutation index is on {perm.device}, but the checkpoint "
                f"tensor is on {fused.device}. Build the index on the CPU."
            )
        hidden = fused.shape[0]
        q = fused[:, :q_size].reshape(hidden, q_size // head_dim, head_dim)
        k = fused[:, q_size : q_size + kv_size].reshape(
            hidden, kv_size // head_dim, head_dim
        )
        v = fused[:, q_size + kv_size :]
        q = q[..., perm].reshape(hidden, q_size)
        k = k[..., perm].reshape(hidden, kv_size)
        return torch.cat([q, k, v], dim=1).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def gate_up_split_weight_loader(
    intermediate_size: int,
    intermediate_size_per_rank: int,
    part: str,
) -> SafetensorsWeightLoader:
    """Load one TP shard of the gate or up part from a fused ``gate_up_proj`` weight.

    The checkpoint tensor is ``[2 * I, H]``. The gate is rows ``[0, I)`` and the
    up projection is rows ``[I, 2 * I)``. The result is ``[H, I / tp]``.

    Args:
        intermediate_size: Full intermediate size ``I``.
        intermediate_size_per_rank: ``I / tp``.
        part: ``"gate"`` or ``"up"``.

    Returns:
        A SafetensorsWeightLoader for the gate or up parameter.

    Example:
        >>> loader = gate_up_split_weight_loader(4608, 576, "gate")
    """
    if part not in ("gate", "up"):
        raise ValueError(f"part={part!r} is not valid. Use 'gate' or 'up'.")
    base = 0 if part == "gate" else intermediate_size

    def transform(slices, rank):
        start = base + rank * intermediate_size_per_rank
        end = start + intermediate_size_per_rank
        return slices[0][start:end, :].T.contiguous()

    return SafetensorsWeightLoader(transform=transform)
