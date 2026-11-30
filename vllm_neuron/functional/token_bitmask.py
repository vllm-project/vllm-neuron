# SPDX-License-Identifier: Apache-2.0
"""Packed token bitmask of structured outputs.

A row has ceil(vocab_size / 32) int32 words, and bit i of word w allows token
32 * w + i (the xgrammar layout). The same memory as uint8 bytes: bit i of byte b
allows token 8 * b + i. The packed bits are 8 times smaller than a bool mask, so
the host sends them to the device and the device unpacks them.
"""

import torch

# Partitions of a NeuronCore: an elementwise op on [rows, width] uses one per row.
_PARTITIONS = 128


def unpack_token_bitmask(packed: torch.Tensor, width: int) -> torch.Tensor:
    """Unpack the uint8 bytes of a token bitmask to a bool mask.

    Args:
        packed: uint8 [rows, ceil(width / 8)]. Bit i of byte b allows token
            8 * b + i of the row.
        width: Number of tokens in a row.

    Returns:
        Bool tensor [rows, width]. True allows the token.

    Raises:
        ValueError: The dtype or the width of the bitmask is not correct.

    Example:
        >>> import torch
        >>> packed = torch.tensor([[0b101, 255]], dtype=torch.uint8)
        >>> unpack_token_bitmask(packed, 12)[0, :4].tolist()
        [True, False, True, False]
    """
    num_bytes = (width + 7) // 8
    if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.shape[1] != num_bytes:
        raise ValueError(
            f"Token bitmask {packed.dtype} {tuple(packed.shape)} does not match "
            f"width {width}. Give uint8 [rows, {num_bytes}] bytes."
        )
    # Build the bit values in the graph. With a uint8 literal [1, 2, ..., 128],
    # neuronx-cc can make every bit test pass for a nonzero byte.
    bit_values = torch.bitwise_left_shift(
        torch.ones(8, dtype=torch.uint8, device=packed.device),
        torch.arange(8, dtype=torch.uint8, device=packed.device),
    )
    allowed = torch.bitwise_and(packed.unsqueeze(-1), bit_values) != 0
    return allowed.reshape(packed.shape[0], -1)[:, :width]


def apply_token_bitmask(
    logits: torch.Tensor, token_bitmask: torch.Tensor
) -> torch.Tensor:
    """Set the logits of the tokens that a packed bitmask blocks to -inf.

    The work runs on a view that splits each row into equal parts of whole bitmask
    bytes, so that it uses up to all 128 partitions of a NeuronCore. On GPT-OSS,
    [16, 201088] logits run as [128, 25136].

    Args:
        logits: [rows, width] logits.
        token_bitmask: uint8 [rows, ceil(width / 8)] bitmask of the tokens of the
            logits (``unpack_token_bitmask``).

    Returns:
        The logits, with -inf for each blocked token.

    Raises:
        ValueError: The bitmask does not match the logits.

    Example:
        >>> import torch
        >>> logits = torch.zeros(1, 12)
        >>> apply_token_bitmask(logits, torch.tensor([[0b101, 255]], dtype=torch.uint8))[0, :4].tolist()
        [0.0, -inf, 0.0, -inf]
    """
    rows, width = logits.shape
    num_bytes = (width + 7) // 8
    if token_bitmask.dtype != torch.uint8 or token_bitmask.shape != (rows, num_bytes):
        raise ValueError(
            f"Token bitmask {token_bitmask.dtype} {tuple(token_bitmask.shape)} does not "
            f"match logits {tuple(logits.shape)}. Give uint8 [{rows}, {num_bytes}] bytes."
        )
    parts = _row_parts(rows, width)
    view = logits.reshape(rows * parts, width // parts)
    allowed = unpack_token_bitmask(
        token_bitmask.reshape(rows * parts, -1), width // parts
    )
    return view.masked_fill(~allowed, float("-inf")).reshape(rows, width)


def _row_parts(rows: int, width: int) -> int:
    """Return the number of equal parts of a row for ``apply_token_bitmask``.

    Examples:
        >>> _row_parts(16, 201088), _row_parts(16, 16032), _row_parts(1, 201088)
        (8, 6, 16)
        >>> _row_parts(16, 12)
        1
    """
    for parts in range(max(_PARTITIONS // rows, 1), 1, -1):
        if width % (8 * parts) == 0:
            return parts
    return 1
