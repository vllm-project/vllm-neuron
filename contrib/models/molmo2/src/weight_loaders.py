# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for the fused tensors of the Molmo2 text decoder checkpoint.

The Molmo2 checkpoint stores three text tensors in a layout that the generic
loaders of ``vllm_neuron.utils.weight_loader`` do not cover:

- ``self_attn.att_proj.weight`` fuses Q, K and V on the output dimension in
  one tensor, ``[(Nq + 2 * Nkv) * D, H]``, rows in the order ``[Q | K | V]``.
- ``mlp.ff_proj.weight`` fuses the up and the gate projections on the output
  dimension, ``[2 * I, H]``, rows in the order ``[up | gate]``.
- ``wte.embedding`` (151,936 rows) and ``wte.new_embedding`` (128 rows) are
  the two parts of one token embedding table.

Each loader returns the per-rank tensor in the parameter layout (input x
output for a projection weight). The model casts the dtype after the load.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def fused_att_proj_weight_loader(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_heads_per_rank: int,
    kv_heads_per_rank: int,
    num_kv_replicas: int,
) -> SafetensorsWeightLoader:
    """Load one TP shard of the fused ``att_proj`` weight.

    Rank ``r`` takes the Q heads ``[r * q_per_rank, (r + 1) * q_per_rank)``
    and the KV heads ``[(r // num_kv_replicas) * kv_per_rank, ...)``. When the
    TP degree is larger than the KV head count, ``num_kv_replicas`` ranks share
    one KV head. The result is ``[H, (q_per_rank + 2 * kv_per_rank) * D]``.

    Args:
        num_q_heads: Q heads of the checkpoint.
        num_kv_heads: KV heads of the checkpoint.
        head_dim: Head dimension.
        q_heads_per_rank: Q heads on one rank.
        kv_heads_per_rank: KV heads on one rank.
        num_kv_replicas: Ranks that hold the same KV head.

    Returns:
        A SafetensorsWeightLoader for the fused QKV parameter.

    Example:
        >>> loader = fused_att_proj_weight_loader(32, 8, 128, 2, 1, 2)  # TP 16
    """
    q_total = num_q_heads * head_dim
    kv_total = num_kv_heads * head_dim
    q_size = q_heads_per_rank * head_dim
    kv_size = kv_heads_per_rank * head_dim

    def transform(slices, rank):
        w = slices[0]
        q0 = rank * q_size
        kv0 = (rank // num_kv_replicas) * kv_size
        q = w[q0 : q0 + q_size]
        k = w[q_total + kv0 : q_total + kv0 + kv_size]
        v = w[q_total + kv_total + kv0 : q_total + kv_total + kv0 + kv_size]
        return torch.cat([q, k, v], dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def ff_proj_half_weight_loader(
    intermediate_size: int,
    intermediate_per_rank: int,
    half: int,
) -> SafetensorsWeightLoader:
    """Load one TP shard of the up half or the gate half of ``ff_proj``.

    Rows ``[0, I)`` of the checkpoint tensor are the up projection (``x`` in
    the HF code) and rows ``[I, 2 * I)`` are the gate projection. The result
    is ``[H, intermediate_per_rank]``.

    Args:
        intermediate_size: Intermediate size ``I`` of the checkpoint.
        intermediate_per_rank: Intermediate size of one rank.
        half: 0 for the up projection, 1 for the gate projection.

    Returns:
        A SafetensorsWeightLoader for the up or the gate parameter.

    Example:
        >>> gate = ff_proj_half_weight_loader(12288, 768, half=1)  # TP 16
    """
    if half not in (0, 1):
        raise ValueError(f"half must be 0 (up) or 1 (gate). The value is {half}.")

    def transform(slices, rank):
        start = half * intermediate_size + rank * intermediate_per_rank
        return slices[0][start : start + intermediate_per_rank].T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def concat_vocab_weight_loader(
    part_rows: list[int],
    rows_per_rank: int,
) -> SafetensorsWeightLoader:
    """Load one vocabulary shard of an embedding that the checkpoint splits in parts.

    The table is ``cat(parts, dim=0)``. Rank ``r`` takes the rows
    ``[r * rows_per_rank, (r + 1) * rows_per_rank)`` and reads only those rows
    from the parts. Rows past the end of the table are zero.

    Args:
        part_rows: Rows of each checkpoint part, in order.
        rows_per_rank: Rows of one rank.

    Returns:
        A SafetensorsWeightLoader for the vocabulary-sharded embedding.

    Example:
        >>> loader = concat_vocab_weight_loader([151936, 128], 9504)  # TP 16
    """

    def transform(slices, rank):
        if len(slices) != len(part_rows):
            raise ValueError(
                f"The embedding has {len(part_rows)} parts, but the mapping gives "
                f"{len(slices)} checkpoint tensors."
            )
        start = rank * rows_per_rank
        stop = start + rows_per_rank
        embed_dim = slices[0].get_shape()[1]
        pieces = []
        offset = 0
        for part, n in zip(slices, part_rows):
            lo, hi = max(start, offset), min(stop, offset + n)
            if lo < hi:
                pieces.append(part[lo - offset : hi - offset])
            offset += n
        if not pieces:
            return torch.zeros(rows_per_rank, embed_dim)
        out = torch.cat(pieces, dim=0)
        if out.shape[0] < rows_per_rank:
            pad = torch.zeros(rows_per_rank - out.shape[0], embed_dim, dtype=out.dtype)
            out = torch.cat([out, pad], dim=0)
        return out

    return SafetensorsWeightLoader(transform=transform)


__all__ = [
    "concat_vocab_weight_loader",
    "ff_proj_half_weight_loader",
    "fused_att_proj_weight_loader",
]
