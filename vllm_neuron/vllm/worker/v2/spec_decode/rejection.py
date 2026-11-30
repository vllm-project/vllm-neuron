# SPDX-License-Identifier: Apache-2.0
"""Draft acceptance for fixed-stride verify rows.

Greedy acceptance compares each draft token with the target token that the
model sampled at the same verify position. It accepts the drafts up to the
first mismatch. It emits the target tokens for the accepted positions plus one
more target token: the correction token at the first mismatch, or the bonus
token when all drafts match.

Synthetic acceptance (``rejection_sample_method="synthetic"``) accepts drafts
at configured rates, for throughput benchmarks. Each row uses one uniform
coin, which the verify graph draws with ``torch.rand`` (see
:func:`draw_synthetic_coins`).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

# Fill value for output columns after the last emitted token.
_REJECTED_TOKEN_ID = -1


def _check_shapes(
    target_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_draft: torch.Tensor,
) -> tuple[int, int]:
    """Return ``(R, K)`` and raise ValueError if the shapes do not agree."""
    if target_tokens.dim() != 2:
        raise ValueError(
            f"target_tokens must have shape [R, K + 1]. Got {tuple(target_tokens.shape)}."
        )
    num_rows, width = target_tokens.shape
    num_spec = width - 1
    if tuple(draft_tokens.shape) != (num_rows, num_spec):
        raise ValueError(
            f"draft_tokens must have shape {(num_rows, num_spec)}. "
            f"Got {tuple(draft_tokens.shape)}."
        )
    if tuple(num_draft.shape) != (num_rows,):
        raise ValueError(
            f"num_draft must have shape {(num_rows,)}. Got {tuple(num_draft.shape)}."
        )
    return num_rows, num_spec


def greedy_accept(
    target_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_draft: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accept draft tokens greedily and select the tokens to emit.

    For row ``r``, count the leading draft positions ``i < num_draft[r]``
    where ``draft_tokens[r, i] == target_tokens[r, i]``. The row emits that
    count plus one tokens. The emitted tokens are the first
    ``num_emitted[r]`` target tokens of the row, because an accepted draft
    equals its target token. A row with ``num_draft[r] == 0`` emits its first
    target token. Draft columns at and after ``num_draft[r]`` are padding and
    are never compared.

    All shapes are fixed and the function contains no data-dependent Python
    control flow, so ``torch.compile(fullgraph=True)`` can trace it. With
    ``K == 0`` the function returns the target tokens and a count of one for
    each row.

    Args:
        target_tokens: ``[R, K + 1]`` int32 target tokens. Column ``j`` is the
            token that the target model sampled at verify position ``j``.
        draft_tokens: ``[R, K]`` int32 draft tokens. Column ``i`` is the
            draft token at verify position ``i + 1``.
        num_draft: ``[R]`` int32 number of real drafts per row, in
            ``[0, K]``.

    Returns:
        A pair ``(output_tokens, num_emitted)``. ``output_tokens`` is an
        ``[R, K + 1]`` tensor with the dtype of ``target_tokens``. It holds
        the emitted tokens in columns ``0 .. num_emitted[r] - 1`` and ``-1``
        in the other columns. ``num_emitted`` is an ``[R]`` int32 tensor with
        values in ``[1, K + 1]``.

    Raises:
        ValueError: If the input shapes do not agree.

    Example:
        >>> import torch
        >>> target = torch.tensor([[5, 6, 7], [5, 9, 7]], dtype=torch.int32)
        >>> draft = torch.tensor([[5, 6], [5, 6]], dtype=torch.int32)
        >>> num_draft = torch.tensor([2, 2], dtype=torch.int32)
        >>> out, n = greedy_accept(target, draft, num_draft)
        >>> out.tolist(), n.tolist()
        ([[5, 6, 7], [5, 9, -1]], [3, 2])
    """
    num_rows, num_spec = _check_shapes(target_tokens, draft_tokens, num_draft)
    width = num_spec + 1

    device = target_tokens.device
    num_draft_i32 = num_draft.to(torch.int32)
    num_accepted = torch.zeros(num_rows, dtype=torch.int32, device=device)
    still_accepting = torch.ones(num_rows, dtype=torch.bool, device=device)
    # Unroll over the static draft width. A running AND keeps only the
    # leading run of matches, so no cumprod or argmax is necessary.
    for i in range(num_spec):
        match = (draft_tokens[:, i] == target_tokens[:, i]) & (i < num_draft_i32)
        still_accepting = still_accepting & match
        num_accepted = num_accepted + still_accepting.to(torch.int32)
    num_emitted = num_accepted + 1

    columns = torch.arange(width, dtype=torch.int32, device=device)
    emitted = columns.unsqueeze(0) < num_emitted.unsqueeze(1)
    output_tokens = torch.where(
        emitted,
        target_tokens,
        torch.full_like(target_tokens, _REJECTED_TOKEN_ID),
    )
    return output_tokens, num_emitted


def draw_synthetic_coins(num_rows: int, device: torch.device) -> torch.Tensor:
    """Draw one uniform coin for each verify row.

    The draw is the ``[R, 1]`` float32 ``torch.rand`` of the V1 rejection
    sampler (``vllm_neuron.nn.rejection_sampler``), which runs this draw on
    the device. The verify graph calls this function, so the device generator
    of the rank supplies the coins. Every rank seeds its generator with the
    vLLM seed and runs the same graphs in the same order, so all ranks draw
    the same coins. The rows have the scheduler order on every rank, so the
    ranks give the same coin to a request.

    Args:
        num_rows: The number of verify rows ``R``.
        device: The device of the coins.

    Returns:
        An ``[R]`` float32 tensor with values in ``[0, 1)``.

    Example:
        >>> import torch
        >>> _ = torch.manual_seed(0)
        >>> coins = draw_synthetic_coins(4, torch.device("cpu"))
        >>> _ = torch.manual_seed(0)
        >>> torch.equal(coins, draw_synthetic_coins(4, torch.device("cpu")))
        True
    """
    return torch.rand((num_rows, 1), dtype=torch.float32, device=device)[:, 0]


def synthetic_accept(
    target_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_draft: torch.Tensor,
    coins: torch.Tensor,
    acceptance_rates: Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accept draft tokens with one coin per row and select the tokens to emit.

    Draft position ``i`` of row ``r`` is accepted when ``i < num_draft[r]``,
    ``draft_tokens[r, i] >= 0`` and ``coins[r] < acceptance_rates[i]``. The row
    accepts the leading run of these positions. The rates are the
    unconditional rates of ``synthetic_acceptance_rates``, which vLLM makes
    non-increasing. One uniform coin therefore accepts ``i + 1`` or more drafts
    with the probability ``acceptance_rates[i]``.

    The row emits the accepted drafts, then the target token at the first
    position that is not accepted. A ``-1`` draft (fed to the model as the pad
    token) is never accepted. The shapes, the outputs and the tracing
    properties are those of :func:`greedy_accept`.

    Args:
        target_tokens: ``[R, K + 1]`` int32 target tokens.
        draft_tokens: ``[R, K]`` int32 draft tokens. Column ``i`` is the
            draft token at verify position ``i + 1``.
        num_draft: ``[R]`` int32 number of real drafts per row, in
            ``[0, K]``.
        coins: ``[R]`` float coins in ``[0, 1)``, from
            :func:`draw_synthetic_coins`.
        acceptance_rates: ``K`` acceptance rates, one for each draft
            position.

    Returns:
        A pair ``(output_tokens, num_emitted)``, as from
        :func:`greedy_accept`.

    Raises:
        ValueError: If the input shapes or the number of rates do not agree.

    Example:
        >>> import torch
        >>> target = torch.tensor([[5, 6, 7], [5, 6, 7]], dtype=torch.int32)
        >>> draft = torch.tensor([[8, 9], [8, 9]], dtype=torch.int32)
        >>> num_draft = torch.tensor([2, 2], dtype=torch.int32)
        >>> coins = torch.tensor([0.2, 0.7])
        >>> out, n = synthetic_accept(target, draft, num_draft, coins, (1.0, 0.5))
        >>> out.tolist(), n.tolist()
        ([[8, 9, 7], [8, 6, -1]], [3, 2])
    """
    num_rows, num_spec = _check_shapes(target_tokens, draft_tokens, num_draft)
    if len(acceptance_rates) != num_spec:
        raise ValueError(
            f"Got {len(acceptance_rates)} synthetic acceptance rates for "
            f"{num_spec} draft positions. Give one rate for each draft position."
        )

    num_draft_i32 = num_draft.to(torch.int32)
    num_accepted = torch.zeros(num_rows, dtype=torch.int32, device=target_tokens.device)
    still_accepting = torch.ones(
        num_rows, dtype=torch.bool, device=target_tokens.device
    )
    for i, rate in enumerate(acceptance_rates):
        accept = (coins < float(rate)) & (i < num_draft_i32) & (draft_tokens[:, i] >= 0)
        still_accepting = still_accepting & accept
        num_accepted = num_accepted + still_accepting.to(torch.int32)

    columns = torch.arange(num_spec + 1, dtype=torch.int32, device=target_tokens.device)
    accepted = columns.unsqueeze(0) < num_accepted.unsqueeze(1)
    boundary = columns.unsqueeze(0) == num_accepted.unsqueeze(1)
    drafts = torch.cat(
        [
            draft_tokens.to(target_tokens.dtype),
            torch.full_like(target_tokens[:, :1], _REJECTED_TOKEN_ID),
        ],
        dim=1,
    )
    output_tokens = torch.where(
        accepted,
        drafts,
        torch.where(
            boundary, target_tokens, torch.full_like(target_tokens, _REJECTED_TOKEN_ID)
        ),
    )
    return output_tokens, num_accepted + 1
