# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for the Phi-4-reasoning-vision text decoder.

The text checkpoint stores two fused projections:

- ``self_attn.qkv_proj.weight`` is ``[q_all | k_all | v_all]`` on the rows.
- ``mlp.gate_up_proj.weight`` is ``[gate_all | up_all]`` on the rows.

A contiguous row slice gives rank 0 only Q (or only gate). These loaders
take the head slice (or the intermediate slice) of each part for one rank.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def phi3_qkv_weight_loader(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_shards: int,
) -> SafetensorsWeightLoader:
    """Shard the fused Phi-3 QKV weight for one tensor-parallel rank.

    The checkpoint weight is ``[(Nq + 2 * Nkv) * D, H]``. Rank ``r`` takes
    its Q heads, its K heads and its V heads. The result is transposed to
    ``[H, (Nq + 2 * Nkv) * D / num_shards]`` for ``NF.qkv_proj``.

    Args:
        num_q_heads: Total query heads.
        num_kv_heads: Total key/value heads. It must divide by ``num_shards``.
        head_dim: Dimension of one head.
        num_shards: Tensor-parallel degree.

    Returns:
        A loader with the per-rank transform.

    Example:
        >>> loader = phi3_qkv_weight_loader(40, 10, 128, num_shards=2)
    """
    if num_q_heads % num_shards or num_kv_heads % num_shards:
        raise ValueError(
            f"Head counts ({num_q_heads} Q, {num_kv_heads} KV) do not divide by "
            f"the tensor-parallel degree {num_shards}. Use a degree that divides "
            "both head counts."
        )
    q_total = num_q_heads * head_dim
    kv_total = num_kv_heads * head_dim
    q_rank = q_total // num_shards
    kv_rank = kv_total // num_shards

    def transform(slices, rank):
        w = slices[0]
        q = w[rank * q_rank : (rank + 1) * q_rank]
        k = w[q_total + rank * kv_rank : q_total + (rank + 1) * kv_rank]
        v = w[
            q_total + kv_total + rank * kv_rank : q_total
            + kv_total
            + (rank + 1) * kv_rank
        ]
        return torch.cat([q, k, v], dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def phi3_gate_up_weight_loader(
    intermediate_size: int,
    num_shards: int,
    part: str,
) -> SafetensorsWeightLoader:
    """Shard one half of the fused Phi-3 gate/up weight for one rank.

    The checkpoint weight is ``[2 * I, H]`` with gate rows first. The
    upstream math is ``up * silu(gate)``. Rank ``r`` takes rows
    ``[r * I / n, (r + 1) * I / n)`` of the selected half. The result is
    transposed to ``[H, I / n]``.

    Args:
        intermediate_size: Total MLP intermediate size ``I``.
        num_shards: Tensor-parallel degree.
        part: ``"gate"`` or ``"up"``.

    Returns:
        A loader with the per-rank transform.

    Example:
        >>> gate = phi3_gate_up_weight_loader(17920, num_shards=2, part="gate")
    """
    if part not in ("gate", "up"):
        raise ValueError(f"Part {part!r} is not known. Use 'gate' or 'up'.")
    if intermediate_size % num_shards:
        raise ValueError(
            f"intermediate_size {intermediate_size} does not divide by the "
            f"tensor-parallel degree {num_shards}."
        )
    per_rank = intermediate_size // num_shards
    base = 0 if part == "gate" else intermediate_size

    def transform(slices, rank):
        start = base + rank * per_rank
        return slices[0][start : start + per_rank].T.contiguous()

    return SafetensorsWeightLoader(transform=transform)
