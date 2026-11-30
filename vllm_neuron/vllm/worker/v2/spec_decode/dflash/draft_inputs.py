# SPDX-License-Identifier: Apache-2.0
"""Build DFlash draft-model inputs from the outputs of a V2 target graph.

A DFlash step has two parts:

- Context: every token that the target step scored writes draft KV at its own
  position, projected from the target's auxiliary hidden states. Only tokens
  that the request keeps write: a rejected draft, a pad token, or a padding row
  names the null slot.
- Query block: each request runs ``B = K + 1`` tokens ``[bonus, mask, ...,
  mask]`` at positions ``seq_len .. seq_len + K``, where ``seq_len`` is the
  request length after the step and the bonus is the token at ``seq_len``. The
  block attends the context below ``seq_len`` and itself, and tokens
  ``1 .. K`` predict the drafts.

For a verify row that started at computed count ``n`` and emitted ``e``
tokens, ``seq_len = n + e`` and the bonus is the last emitted token. The
rejected positions ``n + e .. n + K`` lie inside the query block, so the query
block overwrites their KV and the context step does not write them.

For a prefill chunk, ``seq_len`` is the position after the last scored token,
and the bonus is the committed token history at ``seq_len``: the next prompt
token of an intermediate chunk, or the token that the target just sampled on
the final chunk.

All functions here have fixed shapes and no data-dependent Python control
flow, so ``torch.compile(fullgraph=True)`` can trace them.
"""

from __future__ import annotations

import torch

from vllm_neuron.vllm.worker.neuron_forward_adapter import PAD_TOKEN
from vllm_neuron.vllm.worker.neuron_input_build import NULL_BLOCK_ID

from ..draft_inputs import verify_num_emitted


def verify_context_slots(
    slot_mapping: torch.Tensor, output_tokens: torch.Tensor
) -> torch.Tensor:
    """Return the draft KV-write slot of each verify token.

    Token ``j`` of row ``r`` keeps its verify slot when the row emitted at
    least ``j + 1`` tokens, so its position is part of the request. A rejected
    draft gets the null slot. The verify slots of pad tokens and padding rows
    are already the null slot.

    Args:
        slot_mapping: ``[R * W]`` int64 KV-write slots that the verify graph
            used for the draft KV-cache group.
        output_tokens: ``[R, W]`` emitted tokens.

    Returns:
        An ``[R * W]`` int64 tensor.

    Example:
        >>> import torch
        >>> verify_context_slots(
        ...     torch.tensor([40, 41, 42, 50, 51, 52]),
        ...     torch.tensor([[5, 6, -1], [7, -1, -1]]),
        ... ).tolist()
        [40, 41, 0, 50, 0, 0]
    """
    num_rows, width = output_tokens.shape
    columns = torch.arange(width, dtype=torch.int64, device=output_tokens.device)
    kept = columns.reshape(1, -1) < verify_num_emitted(output_tokens).reshape(-1, 1)
    slots = slot_mapping.to(torch.int64).reshape(num_rows, width)
    return torch.where(kept, slots, torch.full_like(slots, NULL_BLOCK_ID)).reshape(-1)


def verify_seq_lens(
    positions: torch.Tensor, output_tokens: torch.Tensor
) -> torch.Tensor:
    """Return the length of each verify row's request after the step.

    Token ``j = 0`` of row ``r`` is at the row's computed count ``n``, so the
    length is ``positions[r * W] + num_emitted[r]``.

    Args:
        positions: ``[R * W]`` verify positions.
        output_tokens: ``[R, W]`` emitted tokens.

    Returns:
        An ``[R]`` int64 tensor.

    Example:
        >>> import torch
        >>> verify_seq_lens(
        ...     torch.tensor([6, 7, 8, 3, 3, 3]),
        ...     torch.tensor([[5, 6, -1], [7, -1, -1]]),
        ... ).tolist()
        [8, 4]
    """
    num_rows, width = output_tokens.shape
    first = positions.to(torch.int64).reshape(num_rows, width)[:, 0]
    return first + verify_num_emitted(output_tokens)


def verify_bonus_tokens(output_tokens: torch.Tensor) -> torch.Tensor:
    """Return each verify row's last emitted token.

    A row without an emitted token gets :data:`PAD_TOKEN`, so the query block
    never embeds a negative id.

    Args:
        output_tokens: ``[R, W]`` emitted tokens.

    Returns:
        An ``[R]`` tensor with the dtype of ``output_tokens``.

    Example:
        >>> import torch
        >>> verify_bonus_tokens(
        ...     torch.tensor([[5, 6, -1], [7, -1, -1], [-1, -1, -1]])
        ... ).tolist()
        [6, 7, 0]
    """
    last = (verify_num_emitted(output_tokens) - 1).reshape(-1, 1)
    bonus = torch.gather(output_tokens, 1, last).reshape(-1)
    return torch.where(bonus >= 0, bonus, torch.full_like(bonus, PAD_TOKEN))


def prefill_seq_lens(
    positions: torch.Tensor, sampling_positions: torch.Tensor
) -> torch.Tensor:
    """Return the request length after a prefill chunk.

    Args:
        positions: ``[P]`` integer token positions of the chunk.
        sampling_positions: ``[R]`` token index of each row's last scored
            token.

    Returns:
        An ``[R]`` int64 tensor.

    Example:
        >>> import torch
        >>> prefill_seq_lens(torch.tensor([4, 5, 6, 0]), torch.tensor([2])).tolist()
        [7]
    """
    last = torch.index_select(positions, 0, sampling_positions.to(torch.int64))
    return last.to(torch.int64) + 1


def prefill_bonus_tokens(
    token_store: torch.Tensor,
    linear_idx: torch.Tensor,
    positions: torch.Tensor,
    sampling_positions: torch.Tensor,
) -> torch.Tensor:
    """Return the committed token after each prefill row's last scored token.

    The last scored token reads its own history cell through ``linear_idx``
    (``slot * L + position``). The bonus is the next cell of the same row, or
    the same cell at the last column.

    Args:
        token_store: ``[S, L]`` committed token history.
        linear_idx: ``[P]`` integer flat index of each token's history cell.
        positions: ``[P]`` integer token positions.
        sampling_positions: ``[R]`` token index of each row's last scored
            token.

    Returns:
        An ``[R]`` tensor with the dtype of ``token_store``.

    Example:
        >>> import torch
        >>> store = torch.arange(8, dtype=torch.int32).reshape(2, 4)
        >>> prefill_bonus_tokens(
        ...     store,
        ...     linear_idx=torch.tensor([4, 5, 0]),
        ...     positions=torch.tensor([0, 1, 0]),
        ...     sampling_positions=torch.tensor([1]),
        ... ).tolist()
        [6]
    """
    max_len = token_store.shape[1]
    index = sampling_positions.to(torch.int64)
    cell = torch.index_select(linear_idx.to(torch.int64), 0, index)
    position = torch.index_select(positions.to(torch.int64), 0, index)
    step = (position + 1 < max_len).to(torch.int64)
    return torch.index_select(token_store.reshape(-1), 0, cell + step)


def query_block_positions_and_slots(
    seq_lens: torch.Tensor,
    row_valid: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    block_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the positions and KV-write slots of the query blocks.

    Token ``j`` of row ``r`` is at position ``seq_lens[r] + j`` and writes the
    slot ``block_table[r, pos // block_size] * block_size + pos %
    block_size``. It gets the null slot when its row is not valid, when its
    block column is outside ``block_table``, or when the block id is not a
    real block (``<= 0``: the null block or the ``-1`` padding of kernel block
    rows). Such a token's KV is never read: the next step writes the position
    again before any query attends it.

    Args:
        seq_lens: ``[R]`` integer request lengths after the target step.
        row_valid: ``[R]`` bool mask of real rows.
        block_table: ``[R, C]`` integer block ids of the draft KV-cache group.
        block_size: Number of token slots in each block.
        block_len: Query-block length ``B``.

    Returns:
        ``(positions, slot_mapping)``: two ``[R * B]`` int64 tensors.

    Example:
        >>> import torch
        >>> positions, slots = query_block_positions_and_slots(
        ...     seq_lens=torch.tensor([3, 7, 1]),
        ...     row_valid=torch.tensor([True, True, False]),
        ...     block_table=torch.tensor([[2, -1], [3, 4], [6, 6]]),
        ...     block_size=4,
        ...     block_len=2,
        ... )
        >>> positions.tolist()
        [3, 4, 7, 8, 1, 2]
        >>> slots.tolist()
        [11, 0, 19, 0, 0, 0]
    """
    num_rows, num_cols = block_table.shape
    offsets = torch.arange(block_len, dtype=torch.int64, device=seq_lens.device)
    positions = seq_lens.to(torch.int64).reshape(-1, 1) + offsets.reshape(1, -1)
    block_col = positions // block_size
    safe_col = torch.clamp(block_col, max=num_cols - 1)
    block_ids = torch.gather(block_table.to(torch.int64), 1, safe_col)
    writable = row_valid.reshape(-1, 1) & (block_col < num_cols) & (block_ids > 0)
    slots = torch.where(
        writable,
        block_ids * block_size + positions % block_size,
        torch.full_like(positions, NULL_BLOCK_ID),
    )
    return positions.reshape(-1), slots.reshape(-1)


def query_block_input_ids(
    bonus_tokens: torch.Tensor, mask_token_id: int, block_len: int
) -> torch.Tensor:
    """Return the ``[bonus, mask, ..., mask]`` token ids of each query block.

    Args:
        bonus_tokens: ``[R]`` bonus token of each row.
        mask_token_id: Token id of the mask positions.
        block_len: Query-block length ``B``.

    Returns:
        An ``[R * B]`` tensor with the dtype of ``bonus_tokens``.

    Example:
        >>> import torch
        >>> query_block_input_ids(torch.tensor([5, 6]), 9, 3).tolist()
        [5, 9, 9, 6, 9, 9]
    """
    masks = torch.full(
        (bonus_tokens.shape[0], block_len - 1),
        mask_token_id,
        dtype=bonus_tokens.dtype,
        device=bonus_tokens.device,
    )
    return torch.cat([bonus_tokens.reshape(-1, 1), masks], dim=1).reshape(-1)


def query_block_draft_indices(
    num_rows: int, block_len: int, device: torch.device
) -> torch.Tensor:
    """Return the query-token indices whose hidden states predict the drafts.

    Row ``r`` predicts its drafts from tokens ``r * B + j`` for ``j = 1 ..
    B - 1``.

    Args:
        num_rows: Number of query blocks ``R``.
        block_len: Query-block length ``B``.
        device: Device of the result.

    Returns:
        An ``[R * (B - 1)]`` int64 tensor.

    Example:
        >>> import torch
        >>> query_block_draft_indices(2, 3, torch.device("cpu")).tolist()
        [1, 2, 4, 5]
    """
    rows = torch.arange(num_rows, dtype=torch.int64, device=device)
    cols = torch.arange(1, block_len, dtype=torch.int64, device=device)
    return (rows.reshape(-1, 1) * block_len + cols.reshape(1, -1)).reshape(-1)
