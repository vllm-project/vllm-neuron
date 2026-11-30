# SPDX-License-Identifier: Apache-2.0
"""Commit the emitted tokens of one step to the device request state.

The device state is authoritative and slot keyed. A verify step can emit a
different number of tokens for each row, so the commit advances each slot by
its own count inside the compiled graph. No host synchronization is necessary.
"""

from __future__ import annotations

import torch


def commit_accepted_tokens(
    token_ids: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    total_len: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    prefill_len: torch.Tensor,
    slot_active_row: torch.Tensor,
    query_len_by_slot: torch.Tensor,
    row_to_slot: torch.Tensor,
    output_tokens: torch.Tensor,
    num_emitted: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Commit the emitted tokens of each output row to its slot, in place.

    For each output row ``r`` with slot ``s = row_to_slot[r]``, active when
    ``slot_active_row[s] >= 0``:

    - Advance the computed count by ``num_emitted[r]`` when the slot is
      already in decode (``num_computed_tokens[s] >= prefill_len[s]``).
      Advance it by ``query_len_by_slot[s]`` when the step is a prefill
      chunk.
    - Commit tokens when the slot is in decode, or when the new computed
      count reaches ``prefill_len[s]`` (the final prefill chunk).
    - Write ``output_tokens[r, j]`` for ``j < num_emitted[r]`` to column
      ``total_len[s] + j`` of ``token_ids``. Skip each column at or after
      ``max_model_len``.
    - Add the number of written tokens to ``total_len[s]``. Set
      ``last_sampled_tokens[s]`` to the last written token.

    Inactive slots keep all of their state. The computed count advances even
    when the token store is full, and a full slot keeps its last sampled
    token. Pass ``num_emitted[r] == 1`` for a prefill row. With ``K == 0``
    (``output_tokens = sampled[:, None]`` and ``num_emitted`` all ones) the
    result is bit-identical to the single-token commit of the decode graph.

    Write every result with ``index_put_`` at the slots of ``row_to_slot``
    only, like the decode graph. A slot that no output row names is neither
    read nor written, so a host write into a free slot while this graph is
    in flight is kept. A padded row names the inactive sink slot and writes
    the sink's own values back to it.

    Args:
        token_ids: ``[S, max_model_len]`` int32 token history.
        num_computed_tokens: ``[S]`` int32 computed-token counts.
        total_len: ``[S]`` int32 stored token lengths.
        last_sampled_tokens: ``[S, 1]`` int32 sampled-token store.
        prefill_len: ``[S]`` int32 prefill completion lengths.
        slot_active_row: ``[S]`` int32 output row per slot, or ``-1`` for an
            inactive slot.
        query_len_by_slot: ``[S]`` int32 scheduled token count per slot.
        row_to_slot: ``[R]`` integer slot of each output row. Each active slot
            is named by its own row only.
        output_tokens: ``[R, K + 1]`` integer emitted tokens in output-row
            order, with ``R >= 1``. A compiled graph always has at least one
            output row, padded when no request is active. Only columns
            ``0 .. num_emitted[r] - 1`` are read.
        num_emitted: ``[R]`` integer emitted-token count per output row, in
            ``[1, K + 1]``.

    Returns:
        The token history, computed counts, total lengths, and sampled-token
        store, in that order, each updated in place.

    Raises:
        ValueError: If ``output_tokens`` has no rows, or if ``output_tokens``,
            ``num_emitted`` and ``row_to_slot`` do not agree in shape.

    Example:
        >>> import torch
        >>> token_ids = torch.zeros(2, 8, dtype=torch.int32)
        >>> state = commit_accepted_tokens(
        ...     token_ids,
        ...     num_computed_tokens=torch.tensor([4, 0], dtype=torch.int32),
        ...     total_len=torch.tensor([5, 0], dtype=torch.int32),
        ...     last_sampled_tokens=torch.zeros(2, 1, dtype=torch.int32),
        ...     prefill_len=torch.tensor([4, 0], dtype=torch.int32),
        ...     slot_active_row=torch.tensor([0, -1], dtype=torch.int32),
        ...     query_len_by_slot=torch.tensor([3, 0], dtype=torch.int32),
        ...     row_to_slot=torch.tensor([0]),
        ...     output_tokens=torch.tensor([[11, 12, -1]], dtype=torch.int32),
        ...     num_emitted=torch.tensor([2], dtype=torch.int32),
        ... )
        >>> state[0] is token_ids
        True
        >>> state[0][0].tolist(), state[1].tolist(), state[2].tolist()
        ([0, 0, 0, 0, 0, 11, 12, 0], [6, 0], [7, 0])
        >>> state[3].reshape(-1).tolist()
        [12, 0]
    """
    if (
        output_tokens.dim() != 2
        or output_tokens.shape[0] < 1
        or tuple(num_emitted.shape) != (output_tokens.shape[0],)
        or tuple(row_to_slot.shape) != (output_tokens.shape[0],)
    ):
        raise ValueError(
            "output_tokens must have shape [R, K + 1] with R >= 1, and num_emitted "
            f"and row_to_slot must have shape [R]. Got {tuple(output_tokens.shape)}, "
            f"{tuple(num_emitted.shape)} and {tuple(row_to_slot.shape)}."
        )
    max_model_len = token_ids.shape[1]
    num_rows, width = output_tokens.shape

    slots = row_to_slot.to(torch.int64)
    num_computed = num_computed_tokens[slots]
    stored = total_len[slots]
    prefill = prefill_len[slots]
    active = slot_active_row[slots] >= 0
    # Read the two operands that the verify graph computes through a gather of
    # every row. The values do not change. On a Neuron device at LNC 2, a step
    # with more than 64 tokens gives wrong values in the second half of the
    # rows when this commit reads these operands directly. The emitted tokens
    # of those rows are then wrong.
    rows = torch.arange(num_rows, dtype=torch.int64, device=token_ids.device)
    emitted = torch.index_select(num_emitted.reshape(-1), 0, rows).to(
        num_computed.dtype
    )
    already_decode = num_computed >= prefill
    step_len = torch.where(
        already_decode, emitted, query_len_by_slot[slots].to(num_computed.dtype)
    )
    delta = torch.where(active, step_len, torch.zeros_like(num_computed))
    new_num_computed = num_computed + delta
    commit = active & (already_decode | (new_num_computed == prefill))

    # Read every emitted column of each row's slot in one gather and write
    # them in one scatter. A skipped cell writes back the value it read, so it
    # is a no-op. Per-column read-then-scatter rounds lose writes on Neuron.
    tokens = torch.index_select(
        output_tokens.to(token_ids.dtype), 0, rows
    )  # [R, K + 1]
    offsets = torch.arange(width, dtype=torch.int64, device=token_ids.device)
    base_col = stored.to(torch.int64)
    cols = base_col.unsqueeze(1) + offsets.unsqueeze(0)  # [R, K + 1]
    write = (
        commit.unsqueeze(1)
        & (offsets.unsqueeze(0) < emitted.to(torch.int64).unsqueeze(1))
        & (cols < max_model_len)
    )
    safe_cols = torch.clamp(cols, max=max_model_len - 1)
    flat_idx = (slots.unsqueeze(1) * max_model_len + safe_cols).reshape(-1)
    flat_tokens = token_ids.view(-1)
    old_tokens = torch.index_select(flat_tokens, 0, flat_idx).reshape(num_rows, width)
    values = torch.where(write, tokens, old_tokens)
    # Columns past the end clamp onto the last column. Give each of them the
    # value of the last in-range column, so duplicate indices agree.
    last_in_range = torch.clamp(
        (max_model_len - 1) - base_col, min=0, max=width - 1
    ).unsqueeze(1)
    values = torch.where(
        cols > max_model_len - 1, torch.gather(values, 1, last_in_range), values
    )
    flat_tokens.index_put_((flat_idx,), values.reshape(-1))
    num_written = write.sum(dim=1).to(total_len.dtype)
    num_computed_tokens.index_put_((slots,), new_num_computed)
    total_len.index_put_((slots,), stored + num_written)

    last_col = torch.clamp(num_written.to(torch.int64) - 1, min=0)
    last_token = tokens[rows, last_col].to(last_sampled_tokens.dtype)
    first_col = torch.zeros_like(slots)
    old_last_sampled = last_sampled_tokens[slots, first_col]
    last_sampled_tokens.index_put_(
        (slots, first_col),
        torch.where(num_written > 0, last_token, old_last_sampled),
    )
    return token_ids, num_computed_tokens, total_len, last_sampled_tokens
