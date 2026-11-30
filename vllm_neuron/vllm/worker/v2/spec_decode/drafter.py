# SPDX-License-Identifier: Apache-2.0
"""Read the drafts of a verify step from the per-slot draft buffer.

A separate draft graph proposes the next step's drafts and stores them per
stable slot in a device buffer ``draft_by_slot[num_state_rows, K]``. The verify
graph of the next step reads them back by slot, so no draft token crosses to
the host and asynchronous scheduling needs no synchronization.
"""

from __future__ import annotations

import torch

# Draft token that no target sample can equal.
NO_DRAFT_TOKEN = -1


def read_drafts_by_slot(
    draft_by_slot: torch.Tensor, row_to_slot: torch.Tensor
) -> torch.Tensor:
    """Return the stored drafts of each verify row.

    Row ``r`` reads ``draft_by_slot[row_to_slot[r]]``.

    Args:
        draft_by_slot: ``[S, K]`` drafts per stable slot.
        row_to_slot: ``[R]`` integer stable slot per row. Padded rows may
            hold any value; their drafts are not used.

    Returns:
        An ``[R, K]`` int32 tensor.

    Example:
        >>> import torch
        >>> store = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        >>> read_drafts_by_slot(store, torch.tensor([1, 0])).tolist()
        [[3, 4], [1, 2]]
    """
    slot = torch.clamp(row_to_slot.to(torch.int64), min=0)
    return torch.index_select(draft_by_slot, 0, slot).to(torch.int32)
