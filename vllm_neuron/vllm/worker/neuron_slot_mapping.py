# SPDX-License-Identifier: Apache-2.0
"""Compute the token-to-KV-slot mapping on the host for both model runners.

The V1 and V2 runners share this one implementation, so the decode-context
parallel (DCP) ownership rule that the KV connector and the DCP attention
kernels assume is defined in one place.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

# Writes routed here are discarded: block 0 is the reserved null block.
_NULL_BLOCK_ID = 0


def compute_slot_mapping_cpu(
    block_table_cpu: np.ndarray,
    slot_mapping_np: np.ndarray,
    positions: np.ndarray,
    req_indices: np.ndarray,
    block_size: int,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    cp_kv_cache_interleave_size: int = 1,
) -> None:
    """Populate a slot mapping with vectorized NumPy operations.

    vLLM computes this mapping with a Triton kernel, which is not available on
    Neuron, so the original NumPy form is kept here.

    With context parallelism (``cp_world_size > 1``) a virtual block of
    ``block_size * cp_world_size`` positions is spread over the ranks in runs
    of ``cp_kv_cache_interleave_size`` tokens. Only the tokens that
    ``cp_rank`` owns get a real slot; the others are written to the null
    block. A ``(request, block)`` coordinate outside the block table is also
    written to the null block, with a warning, instead of raising.

    Args:
        block_table_cpu: Block ids arranged as request rows.
        slot_mapping_np: Output array populated in place.
        positions: Absolute token positions.
        req_indices: Request-row index for each token position.
        block_size: Number of slots in each local KV block.
        cp_world_size: Number of context-parallel ranks.
        cp_rank: Context-parallel rank that owns local tokens.
        cp_kv_cache_interleave_size: Consecutive tokens assigned to each rank.

    Example:
        >>> import numpy as np
        >>> block_table = np.array([[5]], dtype=np.int32)
        >>> slots = np.zeros(2, dtype=np.int64)
        >>> compute_slot_mapping_cpu(
        ...     block_table,
        ...     slots,
        ...     np.array([0, 1]),
        ...     np.array([0, 0]),
        ...     block_size=4,
        ... )
        >>> slots.tolist()
        [20, 21]
    """
    max_blocks_per_req = block_table_cpu.shape[1]
    virtual_block_size = block_size * cp_world_size

    block_indices = positions // virtual_block_size
    flat_indices = req_indices * max_blocks_per_req + block_indices

    # Bounds are checked per axis. block_table_cpu may be a numpy array or a
    # torch tensor, so only its shape is read here.
    num_table_rows = block_table_cpu.shape[0]
    oob_mask = (block_indices >= max_blocks_per_req) | (req_indices >= num_table_rows)
    has_oob = bool(oob_mask.any())
    if has_oob:
        oob_sample = np.flatnonzero(oob_mask)[:8]
        logger.warning(
            "slot mapping OOB: %d/%d positions map outside the block table "
            "(max_blocks_per_req=%d, num_table_rows=%d, block_size=%d); "
            "first offenders as (req_index, position): %s; "
            "redirecting their KV writes to the null block.",
            int(oob_mask.sum()),
            len(positions),
            max_blocks_per_req,
            num_table_rows,
            block_size,
            [(int(req_indices[i]), int(positions[i])) for i in oob_sample],
        )
        flat_indices = np.where(oob_mask, 0, flat_indices)
    block_numbers = block_table_cpu.ravel()[flat_indices]

    if cp_world_size > 1:
        virtual_block_offsets = positions % virtual_block_size
        is_local = (
            virtual_block_offsets // cp_kv_cache_interleave_size % cp_world_size
            == cp_rank
        )
        block_offsets = (
            virtual_block_offsets
            // (cp_world_size * cp_kv_cache_interleave_size)
            * cp_kv_cache_interleave_size
            + virtual_block_offsets % cp_kv_cache_interleave_size
        )
        slot_mapping = block_numbers * block_size + block_offsets
        if has_oob:
            slot_mapping = np.where(oob_mask, _NULL_BLOCK_ID, slot_mapping)
        slot_mapping_np[: len(positions)] = np.where(
            is_local, slot_mapping, _NULL_BLOCK_ID
        )
    else:
        block_offsets = positions % block_size
        np.add(
            block_numbers * block_size,
            block_offsets,
            out=slot_mapping_np[: len(positions)],
        )
        if has_oob:
            slot_mapping_np[: len(positions)][oob_mask] = _NULL_BLOCK_ID
