# SPDX-License-Identifier: Apache-2.0
"""Build EAGLE draft-model inputs from the committed device token history.

An EAGLE draft model reads, at each position ``p``, the target hidden state at
``p`` and the token at ``p + 1``. After a target step commits its emitted
tokens, the token history already holds the right input for every position
that matters:

- For a verify row that started at computed count ``n`` and accepted ``a``
  drafts, the commit writes the emitted tokens at columns ``n + 1 .. n + a + 1``.
  Column ``p + 1`` for ``p = n .. n + a`` therefore holds the accepted drafts
  followed by the correction or bonus token. Columns past ``n + a + 1`` hold
  stale tokens. Their draft KV entries are overwritten by the next step.
- For a prefill chunk, column ``p + 1`` holds the next prompt token. On the
  final chunk, the column after the last prompt token holds the token that the
  target just sampled.

All functions here have fixed shapes and no data-dependent Python control
flow, so ``torch.compile(fullgraph=True)`` can trace them.
"""

from __future__ import annotations

import torch

from vllm_neuron.vllm.worker.neuron_forward_adapter import PAD_TOKEN


def verify_token_valid(
    input_valid_mask: torch.Tensor,
    num_draft: torch.Tensor,
    num_spec_tokens: int,
) -> torch.Tensor:
    """Return the validity mask of the tokens of fixed-stride verify rows.

    Token ``j`` of row ``r`` is valid when row ``r`` is valid and
    ``j <= num_draft[r]``. Out-of-range draft counts are clamped to
    ``[0, num_spec_tokens]``, the same rule the verify step uses.

    Args:
        input_valid_mask: ``[R]`` bool mask of real rows.
        num_draft: ``[R]`` integer number of real drafts per row.
        num_spec_tokens: Draft positions ``K`` per row.

    Returns:
        An ``[R * (K + 1)]`` bool tensor.

    Example:
        >>> import torch
        >>> verify_token_valid(
        ...     torch.tensor([True, False]), torch.tensor([1, 2]), 2
        ... ).tolist()
        [True, True, False, False, False, False]
    """
    width = num_spec_tokens + 1
    drafts = torch.clamp(num_draft.to(torch.int64), min=0, max=num_spec_tokens)
    offsets = torch.arange(width, dtype=torch.int64, device=input_valid_mask.device)
    valid = input_valid_mask.reshape(-1, 1) & (
        offsets.reshape(1, -1) <= drafts.reshape(-1, 1)
    )
    return valid.reshape(-1)


def verify_draft_input_ids(
    token_store: torch.Tensor,
    positions: torch.Tensor,
    token_valid: torch.Tensor,
    row_to_slot: torch.Tensor,
    num_spec_tokens: int,
) -> torch.Tensor:
    """Gather the draft input token of every verify-row token.

    Token ``t = r * (K + 1) + j`` reads ``token_store[slot, positions[t] + 1]``
    with ``slot = row_to_slot[r]``. The column is clamped to the last column of
    the history. Invalid tokens get :data:`PAD_TOKEN`.

    Args:
        token_store: ``[S, L]`` committed token history.
        positions: ``[R * (K + 1)]`` integer positions of the verify tokens.
        token_valid: ``[R * (K + 1)]`` bool token mask.
        row_to_slot: ``[R]`` integer stable slot per row. Values of invalid
            rows are not used.
        num_spec_tokens: Draft positions ``K`` per row.

    Returns:
        An ``[R * (K + 1)]`` tensor with the dtype of ``token_store``.

    Example:
        >>> import torch
        >>> store = torch.arange(12, dtype=torch.int32).reshape(2, 6)
        >>> verify_draft_input_ids(
        ...     store,
        ...     positions=torch.tensor([3, 5, 1, 0]),
        ...     token_valid=torch.tensor([True, True, True, False]),
        ...     row_to_slot=torch.tensor([1, 0]),
        ...     num_spec_tokens=1,
        ... ).tolist()
        [10, 11, 2, 0]
    """
    width = num_spec_tokens + 1
    num_rows = row_to_slot.shape[0]
    max_len = token_store.shape[1]
    slot = torch.clamp(row_to_slot.to(torch.int64), min=0)
    token_slot = slot.reshape(-1, 1).expand(num_rows, width).reshape(-1)
    col = torch.clamp(positions.to(torch.int64) + 1, min=0, max=max_len - 1)
    ids = torch.index_select(token_store.reshape(-1), 0, token_slot * max_len + col)
    return torch.where(token_valid, ids, torch.full_like(ids, PAD_TOKEN))


def verify_num_emitted(output_tokens: torch.Tensor) -> torch.Tensor:
    """Return the number of tokens each verify row emitted, at least one.

    Row ``r`` emitted the leading nonnegative entries of ``output_tokens[r]``.
    A row without an emitted token (a padded row) counts as one, so its last
    emitted column stays in range.

    Args:
        output_tokens: ``[R, W]`` emitted tokens, ``-1`` after the last
            emitted token of each row.

    Returns:
        An ``[R]`` int64 tensor.

    Example:
        >>> import torch
        >>> out = torch.tensor([[5, 6, -1], [7, -1, -1], [-1, -1, -1]])
        >>> verify_num_emitted(out).tolist()
        [2, 1, 1]
    """
    return torch.clamp((output_tokens >= 0).to(torch.int64).sum(dim=1), min=1)


def verify_draft_sampling_positions(output_tokens: torch.Tensor) -> torch.Tensor:
    """Return the token index of each verify row's last emitted token.

    Row ``r`` emitted the leading nonnegative entries of ``output_tokens[r]``.
    The draft model continues from the last of them, at token index
    ``r * (K + 1) + num_emitted[r] - 1``. A row without an emitted token (a
    padded row) uses its first token.

    Args:
        output_tokens: ``[R, K + 1]`` emitted tokens, ``-1`` after the last
            emitted token of each row.

    Returns:
        An ``[R]`` int64 tensor.

    Example:
        >>> import torch
        >>> out = torch.tensor([[5, 6, -1], [7, -1, -1], [-1, -1, -1]])
        >>> verify_draft_sampling_positions(out).tolist()
        [1, 3, 6]
    """
    num_rows, width = output_tokens.shape
    rows = torch.arange(num_rows, dtype=torch.int64, device=output_tokens.device)
    return rows * width + verify_num_emitted(output_tokens) - 1


def prefill_draft_input_ids(
    token_store: torch.Tensor,
    linear_idx: torch.Tensor,
    positions: torch.Tensor,
    input_valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Gather the draft input token of every prefill token.

    A prefill token gathers its own history cell through ``linear_idx``
    (``slot * L + position``). Its draft input is the next cell of the same
    row, or the same cell at the last column. Invalid tokens get
    :data:`PAD_TOKEN`.

    Args:
        token_store: ``[S, L]`` committed token history.
        linear_idx: ``[P]`` integer flat index of each token's history cell.
        positions: ``[P]`` integer token positions.
        input_valid_mask: ``[P]`` bool token mask.

    Returns:
        A ``[P]`` tensor with the dtype of ``token_store``.

    Example:
        >>> import torch
        >>> store = torch.arange(8, dtype=torch.int32).reshape(2, 4)
        >>> prefill_draft_input_ids(
        ...     store,
        ...     linear_idx=torch.tensor([4, 5, 6, 7, 0]),
        ...     positions=torch.tensor([0, 1, 2, 3, 0]),
        ...     input_valid_mask=torch.tensor([True, True, True, True, False]),
        ... ).tolist()
        [5, 6, 7, 7, 0]
    """
    max_len = token_store.shape[1]
    step = (positions.to(torch.int64) + 1 < max_len).to(torch.int64)
    ids = torch.index_select(
        token_store.reshape(-1), 0, linear_idx.to(torch.int64) + step
    )
    return torch.where(input_valid_mask, ids, torch.full_like(ids, PAD_TOKEN))


def group_slot_mapping(
    slot_mappings_by_group: tuple[torch.Tensor | None, ...] | None,
    group: int,
) -> torch.Tensor:
    """Return the verify KV-write slots of one draft attention group.

    Args:
        slot_mappings_by_group: One ``[T]`` slot tensor per cache group from
            the verify graph. Recurrent groups have ``None``.
        group: Cache group index of the draft layers.

    Returns:
        The ``[T]`` KV-write slots of the group.

    Raises:
        ValueError: If the group has no slot tensor.

    Example:
        >>> slots = torch.arange(4)
        >>> group_slot_mapping((None, slots), 1) is slots
        True
    """
    if slot_mappings_by_group is None:
        raise ValueError(
            "The verify draft graph has no slot mappings. Pass one slot tensor "
            "per cache group."
        )
    if not 0 <= group < len(slot_mappings_by_group):
        raise ValueError(
            f"The draft graph has no slot mapping for cache group {group}. "
            "Pass one entry per cache group."
        )
    slots = slot_mappings_by_group[group]
    if slots is None:
        raise ValueError(
            f"The draft layers use cache group {group}, which is a recurrent "
            "group. Put the draft layers in an attention cache group."
        )
    return slots


def with_draft_slot_mapping(attn_metadata: dict, slot_mapping: torch.Tensor) -> dict:
    """Return per-layer metadata that writes the KV cache at ``slot_mapping``.

    The draft layers share one KV-cache group, so one replacement dictionary
    is shared by every layer, like the host-built metadata. The caller's
    dictionaries are not modified.

    Args:
        attn_metadata: Per-layer metadata of the draft layers.
        slot_mapping: KV-write slot of each draft-graph token.

    Returns:
        The replaced metadata, keyed by the same layer names.

    Example:
        >>> import torch
        >>> meta = {"a": {"slot_mapping": None, "block_size": 4}}
        >>> meta["b"] = meta["a"]
        >>> new = with_draft_slot_mapping(meta, torch.tensor([7]))
        >>> new["a"] is new["b"], new["a"]["slot_mapping"].tolist()
        (True, [7])
        >>> meta["a"]["slot_mapping"] is None
        True
    """
    first = next(iter(attn_metadata.values()))
    replaced = dict(first)
    replaced["slot_mapping"] = slot_mapping
    return {name: replaced for name in attn_metadata}


def write_drafts_by_slot(
    draft_by_slot: torch.Tensor,
    row_to_slot: torch.Tensor,
    slot_active_row: torch.Tensor,
    drafts: torch.Tensor,
) -> torch.Tensor:
    """Store each active row's drafts in its stable slot, in place.

    Row ``r`` writes ``drafts[r]`` to slot ``s = row_to_slot[r]`` when the
    slot is active (``slot_active_row[s] >= 0``). Write with ``index_put_`` at
    the slots of ``row_to_slot`` only, like the state commit: a slot that no
    row names is neither read nor written, so a host write into a free slot
    while this graph is in flight is kept. A padded row names the inactive
    sink slot and writes the sink's own drafts back to it.

    Args:
        draft_by_slot: ``[S, K]`` drafts per stable slot.
        row_to_slot: ``[R]`` integer slot of each row. Each active slot is
            named by its own row only.
        slot_active_row: ``[S]`` integer output row per slot, or ``-1``.
        drafts: ``[R, K]`` drafts in output-row order.

    Returns:
        ``draft_by_slot``, updated in place.

    Example:
        >>> import torch
        >>> old = torch.full((3, 2), 9, dtype=torch.int32)
        >>> new = write_drafts_by_slot(
        ...     old,
        ...     torch.tensor([1, 2]),
        ...     torch.tensor([-1, 0, -1]),
        ...     torch.tensor([[1, 2], [3, 4]]),
        ... )
        >>> new is old, new.tolist()
        (True, [[9, 9], [1, 2], [9, 9]])
    """
    num_rows, num_spec = drafts.shape
    slots = row_to_slot.to(torch.int64)
    active = (slot_active_row[slots] >= 0).reshape(-1, 1)
    # One flat gather and one flat scatter, as the token commit does.
    cols = torch.arange(num_spec, dtype=torch.int64, device=draft_by_slot.device)
    flat_idx = (slots.unsqueeze(1) * num_spec + cols.unsqueeze(0)).reshape(-1)
    flat_drafts = draft_by_slot.view(-1)
    old = torch.index_select(flat_drafts, 0, flat_idx).reshape(num_rows, num_spec)
    values = torch.where(active, drafts.to(draft_by_slot.dtype), old)
    flat_drafts.index_put_((flat_idx,), values.reshape(-1))
    return draft_by_slot
