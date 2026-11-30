# SPDX-License-Identifier: Apache-2.0
"""Provide on-device consumers of a decode step's sampled-token future.

With async scheduling, dispatch the next model graph before copying the
previous step's sampled token to the host. Assemble dependent inputs on the
device from the in-flight output to avoid a host round trip. These helpers use
plain PyTorch operations traced by ``torch.compile`` inside the model graph.

Use :func:`build_decode_input_ids_from_store` to gather row inputs from the
slot-keyed store when the batch composition changes.
"""

from __future__ import annotations

import torch


def build_decode_input_ids_from_store(
    input_ids: torch.Tensor,
    row_to_slot: torch.Tensor,
    slot_store: torch.Tensor,
) -> torch.Tensor:
    """Build decode ``input_ids`` from the permanent device slot store.

    Gather each active row by stable slot inside the compiled graph. Use ``-1``
    for padding or newly-prefilled rows whose existing ``input_ids`` value must
    be preserved. Nonnegative slot values must be smaller than the number of
    store rows.

    Args:
        input_ids: ``[padded_num_reqs]`` integer placeholder input.
        row_to_slot: ``[padded_num_reqs]`` mapping from row to stable slot, or
            ``-1`` to preserve the input row.
        slot_store: ``[num_state_rows, 1]`` per-slot sampled-token store.

    Returns:
        New ``[padded_num_reqs]`` input IDs without mutating ``input_ids``.

    Example:
        >>> import torch
        >>> store = torch.tensor([[11], [22], [33]], dtype=torch.int32)
        >>> input_ids = torch.zeros(3, dtype=torch.int32)
        >>> row_to_slot = torch.tensor([2, 0, -1], dtype=torch.int32)
        >>> build_decode_input_ids_from_store(input_ids, row_to_slot, store).tolist()
        [33, 11, 0]
    """
    perm = row_to_slot.to(torch.int64)
    valid = perm >= 0
    store_flat = slot_store.reshape(-1).to(input_ids.dtype)  # [num_state_rows]
    # Clamp negatives to 0 so the gather stays in-bounds; `where` discards those rows.
    gathered = store_flat[torch.clamp(perm, min=0)]
    return torch.where(valid, gathered, input_ids)
