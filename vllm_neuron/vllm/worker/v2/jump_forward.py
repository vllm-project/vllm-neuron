# SPDX-License-Identifier: Apache-2.0
"""Jump-forward decode graph of the V2 runner.

Jump-forward (JF) decoding advances a structured-output request by the tokens
that its grammar forces next. The scheduler tokenizes the forced string,
advances the grammar over those tokens, and attaches them to the step in
``scheduler_output._jf_decode_tokens``. The runner then runs one decode step
in which row ``r`` owns the ``W = 1 + max_jump_forward_tokens`` token slots
``r * W + j``:

- ``j = 0`` is the carried last token of the request, the input of a plain
  decode step.
- ``j = 1 .. n_r`` are the ``n_r`` forced tokens of the request.
- The remaining slots are padding. Their KV writes go to the null slot.

The model computes the KV of the ``1 + n_r`` real tokens in one pass and
samples one token at slot ``n_r``, under the grammar mask that the scheduler
built after the forced tokens. The row then emits ``[forced..., sampled]``.
A row without forced tokens (``n_r == 0``) is a plain decode row.

The JF graph needs synchronous scheduling, which structured outputs require,
so the host computed-token counts are exact. The host builds the positions and
the KV-write slots of every token, with the same layout as a speculative
verify row (see :func:`~.spec_decode.positions.verify_positions_and_slot_mapping`).
The functions here are the device-side parts of the graph. They have fixed
shapes and no data-dependent Python control flow, so ``torch.compile`` traces
them inside the decode graph.
"""

from __future__ import annotations

import torch

# Fill value for output columns after the last emitted token. The output
# trimming stops at the first negative token, as for a verify row.
_NO_TOKEN = -1


def jump_forward_input_ids(
    carry: torch.Tensor,
    forced_tokens: torch.Tensor,
    num_forced: torch.Tensor,
    input_valid_mask: torch.Tensor,
    pad_token: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the input IDs of a jump-forward decode step.

    Args:
        carry: ``[R]`` input token of each row at ``j = 0``, the same token a
            plain decode step reads.
        forced_tokens: ``[R, W - 1]`` forced tokens of each row. Columns at
            and after ``num_forced[r]`` are not read.
        num_forced: ``[R]`` integer forced-token count of each row.
        input_valid_mask: ``[R]`` bool mask of the real rows.
        pad_token: In-vocabulary token ID fed at the padding slots.

    Returns:
        A pair ``(input_ids, num_forced)``. ``input_ids`` is the ``[R * W]``
        input in token-slot order, with ``pad_token`` at the padding slots
        and at every slot of a padding row. ``num_forced`` is the ``[R]``
        int32 count clamped to ``[0, W - 1]``, zero for a padding row.

    Example:
        >>> import torch
        >>> ids, n = jump_forward_input_ids(
        ...     carry=torch.tensor([5, 6], dtype=torch.int32),
        ...     forced_tokens=torch.tensor([[7, 8], [9, 9]], dtype=torch.int32),
        ...     num_forced=torch.tensor([1, 2], dtype=torch.int32),
        ...     input_valid_mask=torch.tensor([True, False]),
        ...     pad_token=0,
        ... )
        >>> ids.tolist(), n.tolist()
        ([5, 7, 0, 0, 0, 0], [1, 0])
    """
    num_rows, num_extra = forced_tokens.shape
    if tuple(carry.shape) != (num_rows,):
        raise ValueError(
            f"carry must have shape {(num_rows,)}. Got {tuple(carry.shape)}."
        )
    num_forced = torch.where(
        input_valid_mask,
        torch.clamp(num_forced.to(torch.int32), min=0, max=num_extra),
        torch.zeros_like(num_forced, dtype=torch.int32),
    )
    columns = torch.arange(num_extra + 1, dtype=torch.int32, device=carry.device)
    token_valid = input_valid_mask.reshape(-1, 1) & (
        columns.reshape(1, -1) <= num_forced.reshape(-1, 1)
    )
    input_ids = torch.cat([carry.reshape(-1, 1), forced_tokens.to(carry.dtype)], dim=1)
    input_ids = torch.where(
        token_valid, input_ids, torch.full_like(input_ids, pad_token)
    )
    return input_ids.reshape(-1), num_forced


def jump_forward_output_tokens(
    forced_tokens: torch.Tensor,
    sampled: torch.Tensor,
    num_forced: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the tokens that each row of a jump-forward step emits.

    Row ``r`` emits its ``num_forced[r]`` forced tokens followed by the token
    sampled at slot ``num_forced[r]``.

    Args:
        forced_tokens: ``[R, W - 1]`` forced tokens of each row.
        sampled: ``[R]`` token sampled for each row.
        num_forced: ``[R]`` int32 forced-token count from
            :func:`jump_forward_input_ids`.

    Returns:
        A pair ``(output_tokens, num_emitted)``. ``output_tokens`` is an
        ``[R, W]`` tensor with the dtype of ``sampled``. It holds the emitted
        tokens in columns ``0 .. num_emitted[r] - 1`` and ``-1`` in the other
        columns. ``num_emitted`` is the ``[R]`` int32 count
        ``num_forced + 1``.

    Example:
        >>> import torch
        >>> out, n = jump_forward_output_tokens(
        ...     forced_tokens=torch.tensor([[7, 8], [9, 9]], dtype=torch.int32),
        ...     sampled=torch.tensor([3, 4], dtype=torch.int32),
        ...     num_forced=torch.tensor([1, 0], dtype=torch.int32),
        ... )
        >>> out.tolist(), n.tolist()
        ([[7, 3, -1], [4, -1, -1]], [2, 1])
    """
    num_rows, num_extra = forced_tokens.shape
    width = num_extra + 1
    columns = torch.arange(width, dtype=torch.int32, device=sampled.device).reshape(
        1, -1
    )
    count = num_forced.to(torch.int32).reshape(-1, 1)
    padded_forced = torch.cat(
        [
            forced_tokens.to(sampled.dtype),
            torch.full(
                (num_rows, 1), _NO_TOKEN, dtype=sampled.dtype, device=sampled.device
            ),
        ],
        dim=1,
    )
    output_tokens = torch.where(
        columns < count,
        padded_forced,
        torch.where(
            columns == count,
            sampled.reshape(-1, 1).expand(num_rows, width),
            torch.full_like(padded_forced, _NO_TOKEN),
        ),
    )
    return output_tokens, num_forced.to(torch.int32) + 1
