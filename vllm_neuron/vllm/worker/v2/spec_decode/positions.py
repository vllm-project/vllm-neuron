# SPDX-License-Identifier: Apache-2.0
"""Derive verify-row positions and KV slots from the device state.

With asynchronous scheduling the host does not know how many drafts the
previous step accepted. The host counts are advisory. Compute the positions
and the KV-write slots of a verify step in the graph from the authoritative
device computed-token counts, so the host does not wait for the previous step.
"""

from __future__ import annotations

import torch

from vllm_neuron.vllm.worker.neuron_input_build import NULL_BLOCK_ID


def verify_positions_and_slot_mapping(
    num_computed_tokens: torch.Tensor,
    row_to_slot: torch.Tensor,
    num_draft: torch.Tensor,
    input_valid_mask: torch.Tensor,
    block_rows: torch.Tensor,
    block_size: int,
    num_spec_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute positions and KV slots for fixed-stride verify rows.

    Verify row ``r`` owns tokens ``t = r * (K + 1) + j`` for ``j = 0 .. K``.
    Token ``t`` is valid when ``input_valid_mask[r]`` is true and
    ``j <= num_draft[r]``. A valid token gets the position
    ``num_computed_tokens[row_to_slot[r]] + j`` and the KV slot
    ``block_rows[r, pos // block_size] * block_size + pos % block_size``.

    A pad token of a real row (``j > num_draft[r]``) gets the position of the
    last valid token of the row, ``num_computed_tokens[row_to_slot[r]] +
    num_draft[r]``, and the pad slot ``NULL_BLOCK_ID``. The decode attention
    mask shows a row the cached prefix below one position of the row: the
    torch mask uses the smallest position, and the NKI mask kernel uses the
    first position. A pad position below the valid positions would make the
    two rules disagree, and the torch mask would hide the prefix from the
    valid tokens. With this rule the positions of a row do not decrease, so
    both rules give the computed count of the row. The pad tokens come after
    the valid tokens, and the causal mask among the active tokens uses the
    token index, so the valid tokens do not attend to the pad tokens. The
    last valid position is always a real position of the request, so the pad
    position is in range.

    A padding row (``input_valid_mask[r]`` false) gets position zero and the
    pad slot for each token, the same values as the padding of the host-built
    decode inputs.

    A valid token whose block column is outside ``block_rows`` also gets the
    pad slot, so its KV write cannot overwrite the cache of another position.
    The scheduler allocates blocks for every scheduled token, so this case
    does not occur for well-formed inputs.

    With ``K == 0`` and device counts equal to the host counts, the outputs
    equal the positions and slot mapping of the host-built decode inputs.

    Args:
        num_computed_tokens: ``[max_num_reqs]`` int32 device computed-token
            counts, keyed by stable slot.
        row_to_slot: ``[R]`` int64 stable slot per verify row. Values for
            invalid rows are not read.
        num_draft: ``[R]`` int32 number of real drafts per row, in
            ``[0, K]``.
        input_valid_mask: ``[R]`` bool mask of real rows.
        block_rows: ``[R, W]`` integer block IDs in row order, zero padded.
            Use the raw rows, not the kernel rows with the ``-1`` sentinel.
        block_size: Number of token slots in each KV block.
        num_spec_tokens: Number of draft positions ``K`` in each row.

    Returns:
        A tuple ``(positions, slot_mapping, token_valid)``. ``positions`` is
        an ``[R * (K + 1)]`` int32 tensor, ``slot_mapping`` is an
        ``[R * (K + 1)]`` int64 tensor, and ``token_valid`` is an
        ``[R * (K + 1)]`` bool tensor.

    Raises:
        ValueError: If ``block_size`` or ``num_spec_tokens`` is out of range,
            or if the row operands do not agree in shape.

    Example:
        >>> import torch
        >>> positions, slots, valid = verify_positions_and_slot_mapping(
        ...     num_computed_tokens=torch.tensor([6, 3], dtype=torch.int32),
        ...     row_to_slot=torch.tensor([1, 0], dtype=torch.int64),
        ...     num_draft=torch.tensor([1, 0], dtype=torch.int32),
        ...     input_valid_mask=torch.tensor([True, False]),
        ...     block_rows=torch.tensor([[7, 9], [0, 0]], dtype=torch.int32),
        ...     block_size=4,
        ...     num_spec_tokens=2,
        ... )
        >>> positions.tolist()
        [3, 4, 4, 0, 0, 0]
        >>> slots.tolist()
        [31, 36, 0, 0, 0, 0]
        >>> valid.tolist()
        [True, True, False, False, False, False]
    """
    if block_size < 1:
        raise ValueError(f"block_size must be positive. Got {block_size}.")
    if num_spec_tokens < 0:
        raise ValueError(
            f"num_spec_tokens must not be negative. Got {num_spec_tokens}."
        )
    if block_rows.dim() != 2 or block_rows.shape[1] < 1:
        raise ValueError(
            "block_rows must have shape [R, W] with W >= 1. "
            f"Got {tuple(block_rows.shape)}."
        )
    num_rows = block_rows.shape[0]
    for name, operand in (
        ("row_to_slot", row_to_slot),
        ("num_draft", num_draft),
        ("input_valid_mask", input_valid_mask),
    ):
        if tuple(operand.shape) != (num_rows,):
            raise ValueError(
                f"{name} must have shape {(num_rows,)}. Got {tuple(operand.shape)}."
            )
    width = num_spec_tokens + 1
    device = num_computed_tokens.device

    req_slot = torch.clamp(row_to_slot.to(torch.int64), min=0)
    base = num_computed_tokens.to(torch.int64)[req_slot]  # [R]
    offsets = torch.arange(width, dtype=torch.int64, device=device)  # [K + 1]
    draft_count = num_draft.to(torch.int64).reshape(-1, 1)  # [R, 1]
    token_valid = input_valid_mask.reshape(-1, 1) & (
        offsets.reshape(1, -1) <= draft_count
    )  # [R, K + 1]
    # A pad token of a real row repeats the last valid position, so it cannot
    # lower the smallest position of the row. See the docstring.
    last_offset = torch.clamp(draft_count, min=0, max=num_spec_tokens)
    row_offsets = torch.minimum(offsets.reshape(1, -1), last_offset)  # [R, K + 1]
    positions = torch.where(
        input_valid_mask.reshape(-1, 1),
        base.reshape(-1, 1) + row_offsets,
        torch.zeros((), dtype=torch.int64, device=device),
    )

    positions = positions.to(torch.int32).reshape(-1)
    token_valid = token_valid.reshape(-1)
    slot_mapping = verify_slot_mapping(positions, token_valid, block_rows, block_size)
    return positions, slot_mapping, token_valid


def verify_model_positions(
    num_computed_tokens: torch.Tensor,
    row_to_slot: torch.Tensor,
    num_draft: torch.Tensor,
    input_valid_mask: torch.Tensor,
    num_spec_tokens: int,
) -> torch.Tensor:
    """Compute the positions that the target model reads in a verify step.

    The values equal the positions of
    :func:`verify_positions_and_slot_mapping`, but the tensor is computed on
    its own, in int32. When the model reads the same positions tensor that the
    KV slot mapping is computed from, the compiled verify graph with one row
    feeds the model wrong values: the RoPE angles of the upper half of the
    rotary frequencies become zero, and the attention with the fused decode
    mask is also off. The positions read back as a graph output are still
    right. The int32 arithmetic also keeps the compiler from merging this
    computation with the int64 one of the slot mapping.

    Args:
        num_computed_tokens: ``[max_num_reqs]`` int32 device computed-token
            counts, keyed by stable slot.
        row_to_slot: ``[R]`` int64 stable slot per verify row. Values for
            invalid rows are not read.
        num_draft: ``[R]`` int32 number of real drafts per row, in
            ``[0, K]``.
        input_valid_mask: ``[R]`` bool mask of real rows.
        num_spec_tokens: Number of draft positions ``K`` in each row.

    Returns:
        The ``[R * (K + 1)]`` int32 positions.

    Example:
        >>> import torch
        >>> verify_model_positions(
        ...     num_computed_tokens=torch.tensor([6, 3], dtype=torch.int32),
        ...     row_to_slot=torch.tensor([1, 0], dtype=torch.int64),
        ...     num_draft=torch.tensor([1, 0], dtype=torch.int32),
        ...     input_valid_mask=torch.tensor([True, False]),
        ...     num_spec_tokens=2,
        ... ).tolist()
        [3, 4, 4, 0, 0, 0]
    """
    device = num_computed_tokens.device
    base = num_computed_tokens.to(torch.int32)[torch.clamp(row_to_slot, min=0)]
    row_offsets = torch.minimum(
        torch.arange(num_spec_tokens + 1, dtype=torch.int32, device=device).reshape(
            1, -1
        ),
        torch.clamp(
            num_draft.to(torch.int32).reshape(-1, 1), min=0, max=num_spec_tokens
        ),
    )  # [R, K + 1]
    positions = torch.where(
        input_valid_mask.reshape(-1, 1),
        base.reshape(-1, 1) + row_offsets,
        torch.zeros((), dtype=torch.int32, device=device),
    )
    return positions.reshape(-1)


def verify_slot_mapping(
    positions: torch.Tensor,
    token_valid: torch.Tensor,
    block_rows: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Compute the KV-write slots of verify tokens through one block table.

    Each KV-cache group owns a block table, so every group resolves the same
    verify positions through its own rows. A valid token at position ``pos``
    of row ``r`` gets ``block_rows[r, pos // block_size] * block_size + pos %
    block_size``. An invalid token, or a valid token whose block column is
    outside ``block_rows``, gets ``NULL_BLOCK_ID``.

    Args:
        positions: ``[R * W]`` verify positions from
            :func:`verify_positions_and_slot_mapping`.
        token_valid: ``[R * W]`` bool mask of real tokens.
        block_rows: ``[R, C]`` integer block IDs of one group, zero padded.
        block_size: Number of token slots in each block of the group.

    Returns:
        The ``[R * W]`` int64 slot mapping.

    Example:
        >>> import torch
        >>> verify_slot_mapping(
        ...     positions=torch.tensor([3, 4, 4, 0], dtype=torch.int32),
        ...     token_valid=torch.tensor([True, True, False, False]),
        ...     block_rows=torch.tensor([[7, 9], [0, 0]], dtype=torch.int32),
        ...     block_size=4,
        ... ).tolist()
        [31, 36, 0, 0]
    """
    num_rows, num_cols = block_rows.shape
    positions = positions.to(torch.int64).reshape(num_rows, -1)
    token_valid = token_valid.reshape(num_rows, -1)
    block_col = positions // block_size
    in_table = block_col < num_cols
    safe_col = torch.clamp(block_col, max=num_cols - 1)
    block_ids = torch.gather(block_rows.to(torch.int64), 1, safe_col)
    kv_slots = block_ids * block_size + positions % block_size
    slot_mapping = torch.where(
        token_valid & in_table,
        kv_slots,
        torch.full_like(kv_slots, NULL_BLOCK_ID),
    )
    return slot_mapping.reshape(-1)
