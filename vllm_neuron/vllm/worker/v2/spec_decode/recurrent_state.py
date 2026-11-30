# SPDX-License-Identifier: Apache-2.0
"""Select recurrent state checkpoints in a speculative target graph.

The scheduler selects writable pages. The device selects the accepted page.
The scheduler owns each selected page while its request is active. Keep the page
ID by stable request slot.

The caller sets a slot's page when it admits a request with computed tokens.
Otherwise the slot keeps the page of its previous occupant.

The accepted page is also a write column of the next step. Consumers must load
the complete read state before they store any checkpoint.
"""

from __future__ import annotations

import torch

from vllm_neuron.model.kv_cache import (
    RECURRENT_STATE_CHECKPOINT_EACH_TOKEN,
    aligned_speculative_write_page_ids,
)

_READ_PAGE_IDS = "recurrent_state_read_page_ids"
_READ_VALID = "recurrent_state_read_valid"
_COLD = "recurrent_state_cold"
_WRITE_PAGE_IDS = "recurrent_state_write_page_ids"
_WRITE_VALID = "recurrent_state_write_valid_mask"
# Cache mode and block size of a recurrent group (see build_attention_metadata).
_CACHE_MODE = "recurrent_cache_mode"
_BLOCK_SIZE = "block_size"
_RAW_BLOCK_TABLE = "raw_block_table_tensor"


def _transition_tensors(metadata: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the recurrent write-page tensors after metadata validation."""
    missing = [name for name in (_WRITE_PAGE_IDS, _WRITE_VALID) if name not in metadata]
    if missing:
        raise ValueError(
            f"Recurrent metadata is missing {missing}. Add the recurrent write-page "
            "IDs and validity mask."
        )
    write_pages = metadata[_WRITE_PAGE_IDS]
    write_valid = metadata[_WRITE_VALID]
    if not torch.is_tensor(write_pages) or write_pages.dim() != 2:
        raise ValueError(
            "Recurrent write-page IDs must have shape [rows, checkpoints]. "
            f"Got {type(write_pages).__name__} with shape "
            f"{getattr(write_pages, 'shape', None)}."
        )
    if not torch.is_tensor(write_valid) or write_valid.shape != write_pages.shape:
        raise ValueError(
            "The recurrent write validity mask must match the write-page IDs. "
            f"Got {getattr(write_valid, 'shape', None)} and {write_pages.shape}."
        )
    if write_valid.dtype != torch.bool:
        raise ValueError(
            "The recurrent write validity mask must use torch.bool. "
            f"Got {write_valid.dtype}."
        )
    if write_pages.shape[1] < 1:
        raise ValueError(
            "Recurrent metadata has no checkpoint columns. Add one or more "
            "checkpoint columns."
        )
    return write_pages, write_valid


def _validate_slot_inputs(
    read_pages_by_slot: torch.Tensor,
    row_to_slot: torch.Tensor,
    slot_active_row: torch.Tensor,
    num_rows: int,
) -> None:
    """Validate the stable-slot tensors for one recurrent transition."""
    if read_pages_by_slot.dim() != 1:
        raise ValueError(
            "Accepted recurrent pages must have shape [slots]. "
            f"Got {read_pages_by_slot.shape}."
        )
    if row_to_slot.dim() != 1 or row_to_slot.shape[0] != num_rows:
        raise ValueError(
            "The recurrent row-to-slot tensor must have shape [rows]. "
            f"Got {row_to_slot.shape} for {num_rows} rows."
        )
    if slot_active_row.shape != read_pages_by_slot.shape:
        raise ValueError(
            "The active-row tensor must have one entry for each stable slot. "
            f"Got {slot_active_row.shape} and {read_pages_by_slot.shape}."
        )
    if row_to_slot.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "The recurrent row-to-slot tensor must use an integer dtype. "
            f"Got {row_to_slot.dtype}."
        )


def with_recurrent_read_page(
    metadata: dict,
    read_pages_by_slot: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    row_to_slot: torch.Tensor,
    slot_active_row: torch.Tensor,
    num_draft: torch.Tensor | None = None,
) -> dict:
    """Use the accepted recurrent page and mask unused checkpoints.

    Write only the checkpoints that this step computes. A masked checkpoint
    column gets the null page ID, so a consumer skips it. The device computed count
    remains authoritative after a draft rejection.

    An aligned group (``recurrent_cache_mode == "align"`` in the metadata)
    selects its verify pages by token position. The host counts can be ahead of
    the device counts under asynchronous scheduling, so a verify step selects
    the pages again here from the device counts and the raw block rows. See
    :func:`aligned_speculative_write_page_ids`.

    A verify step (``num_draft`` given) also sets
    ``RECURRENT_STATE_CHECKPOINT_EACH_TOKEN``, so the model writes the state
    after each verified token to its write column. The flag and the masked
    write pages come from this one call, so they cannot disagree.

    Args:
        metadata: Recurrent transition metadata for one cache group.
        read_pages_by_slot: Accepted physical page ID for each stable slot.
        num_computed_tokens: Device token progress for each stable slot.
        row_to_slot: Stable slot for each target row.
        slot_active_row: Active output row for each slot, or minus one.
        num_draft: Real draft count for each verify row. Omit it for prefill.

    Returns:
        New metadata with the accepted read page and valid checkpoints.

    Example:
        >>> metadata = {
        ...     "recurrent_state_write_page_ids": torch.tensor([[11]]),
        ...     "recurrent_state_write_valid_mask": torch.tensor([[True]]),
        ... }
        >>> updated = with_recurrent_read_page(
        ...     metadata,
        ...     read_pages_by_slot=torch.tensor([7]),
        ...     num_computed_tokens=torch.tensor([4]),
        ...     row_to_slot=torch.tensor([0]),
        ...     slot_active_row=torch.tensor([0]),
        ... )
        >>> updated["recurrent_state_read_page_ids"].tolist()
        [[7]]
    """
    write_pages, write_valid = _transition_tensors(metadata)
    num_rows = write_pages.shape[0]
    _validate_slot_inputs(read_pages_by_slot, row_to_slot, slot_active_row, num_rows)
    if num_computed_tokens.shape != read_pages_by_slot.shape:
        raise ValueError(
            "The computed-token tensor must have one entry for each stable slot. "
            f"Got {num_computed_tokens.shape} and {read_pages_by_slot.shape}."
        )
    if num_draft is not None and num_draft.shape != (num_rows,):
        raise ValueError(
            "The draft-count tensor must have shape [rows]. "
            f"Got {num_draft.shape} for {num_rows} rows."
        )

    slots = row_to_slot.to(torch.int64)
    pages = torch.index_select(read_pages_by_slot, 0, slots)
    computed = torch.index_select(num_computed_tokens, 0, slots)
    active = torch.index_select(slot_active_row, 0, slots) >= 0
    read_valid = active & (computed > 0) & (pages > 0)

    if metadata.get(_CACHE_MODE) == "align" and num_draft is not None:
        raw_rows = metadata.get(_RAW_BLOCK_TABLE)
        if not torch.is_tensor(raw_rows) or raw_rows.shape[0] != num_rows:
            raise ValueError(
                "Aligned speculative recurrent metadata needs the raw block rows. "
                f"Pass {_RAW_BLOCK_TABLE} with {num_rows} rows."
            )
        write_pages, write_valid = aligned_speculative_write_page_ids(
            raw_rows,
            computed,
            num_draft,
            block_size=metadata[_BLOCK_SIZE],
            num_checkpoints=write_pages.shape[1],
        )
        write_pages = write_pages.to(read_pages_by_slot.dtype)

    updated = dict(metadata)
    updated[_READ_PAGE_IDS] = torch.where(
        read_valid, pages, torch.zeros_like(pages)
    ).reshape(-1, 1)
    updated[_READ_VALID] = read_valid
    updated[_COLD] = ~read_valid

    valid_checkpoints = write_valid & active.reshape(-1, 1) & (write_pages > 0)
    if num_draft is not None:
        checkpoint = torch.arange(
            write_pages.shape[1], dtype=torch.int32, device=write_pages.device
        )
        valid_checkpoints = valid_checkpoints & (
            checkpoint.reshape(1, -1) <= num_draft.reshape(-1, 1)
        )
    updated[_WRITE_VALID] = valid_checkpoints
    updated[_WRITE_PAGE_IDS] = torch.where(
        valid_checkpoints, write_pages, torch.zeros_like(write_pages)
    )
    if num_draft is not None:
        updated[RECURRENT_STATE_CHECKPOINT_EACH_TOKEN] = True
    return updated


def commit_recurrent_read_page(
    read_pages_by_slot: torch.Tensor,
    metadata: dict,
    checkpoint_index: torch.Tensor,
    row_to_slot: torch.Tensor,
    slot_active_row: torch.Tensor,
) -> torch.Tensor:
    """Store each accepted recurrent page for the next target graph.

    Update active stable slots only. Preserve the page of each padded row.
    Select pages with a masked reduction to avoid a dynamic gather.
    This tensor stores page IDs only. The scheduler owns the physical pages.

    The graph cannot raise on device. A checkpoint index outside the write
    columns, or an invalid selected page, keeps the slot's previous page ID.
    That page can be a write column of this step, so its content can already
    be this step's state. Only malformed scheduler input reaches this case.

    Args:
        read_pages_by_slot: Accepted physical page ID for each stable slot.
        metadata: Recurrent transition metadata from the target model.
        checkpoint_index: Accepted checkpoint column for each target row.
        row_to_slot: Stable slot for each target row.
        slot_active_row: Active output row for each slot, or minus one.

    Returns:
        The accepted-page tensor after the in-place stable-slot update.

    Example:
        >>> metadata = {
        ...     "recurrent_state_write_page_ids": torch.tensor([[11]]),
        ...     "recurrent_state_write_valid_mask": torch.tensor([[True]]),
        ... }
        >>> commit_recurrent_read_page(
        ...     torch.tensor([7]),
        ...     metadata,
        ...     checkpoint_index=torch.tensor([0]),
        ...     row_to_slot=torch.tensor([0]),
        ...     slot_active_row=torch.tensor([0]),
        ... ).tolist()
        [11]
    """
    write_pages, write_valid = _transition_tensors(metadata)
    num_rows = write_pages.shape[0]
    _validate_slot_inputs(read_pages_by_slot, row_to_slot, slot_active_row, num_rows)
    if checkpoint_index.shape != (num_rows,):
        raise ValueError(
            "The accepted checkpoint tensor must have shape [rows]. "
            f"Got {checkpoint_index.shape} for {num_rows} rows."
        )
    if write_pages.dtype != read_pages_by_slot.dtype:
        raise ValueError(
            "The recurrent page tensors must use the same dtype. "
            f"Got {write_pages.dtype} and {read_pages_by_slot.dtype}."
        )
    if checkpoint_index.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "The accepted checkpoint tensor must use an integer dtype. "
            f"Got {checkpoint_index.dtype}."
        )

    column = torch.arange(
        write_pages.shape[1], dtype=checkpoint_index.dtype, device=write_pages.device
    )
    selected_column = column.reshape(1, -1) == checkpoint_index.reshape(-1, 1)
    selected = (
        torch.where(
            selected_column & write_valid, write_pages, torch.zeros_like(write_pages)
        )
        .sum(dim=1)
        .to(read_pages_by_slot.dtype)
    )

    # Commit by stable slot, using the authoritative slot-to-row inverse. This
    # keeps padded rows from racing a real row even if malformed input maps both
    # rows to the same slot.
    active_row = slot_active_row.to(torch.int64)
    source_row = torch.clamp(active_row, min=0, max=num_rows - 1)
    selected_by_slot = torch.index_select(selected, 0, source_row)
    selected_is_valid = (
        (active_row >= 0) & (active_row < num_rows) & (selected_by_slot > 0)
    )
    read_pages_by_slot.copy_(
        torch.where(selected_is_valid, selected_by_slot, read_pages_by_slot)
    )
    return read_pages_by_slot
