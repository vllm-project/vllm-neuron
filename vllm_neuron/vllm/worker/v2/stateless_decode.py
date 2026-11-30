# SPDX-License-Identifier: Apache-2.0
"""Stateless decode graph of giga-kernel (GK) decode on the V2 runner.

For a GK decode model (``neuron_config.gk_decode``) the V2 runner compiles the
model itself for decode and calls its forward directly, with the inputs of each
step built on the host. The graph is stateless: it neither reads nor writes the
device request state (token store, counters, sampling rows), and only writes
the KV cache. Speculative decoding always runs the V2 verify graph instead. The
graph builds its input IDs with the in-graph reorder of a
``supports_async_reorder`` model::

    input_ids = where(mask, host_input_ids, index_select(future, 0, perm))

``future`` is the previous decode step's sampled tokens, ``perm`` maps each row
to the previous row of the same request, and ``mask`` selects the host input ID
for every other row. The sampling parameters come from the host per row.

Decode therefore does not advance the device request state. A slot keeps what
admission wrote, which is all that a later graph of the slot reads: a prefill
graph reads the prompt tokens of its own slot, and a resumed request is
admitted again with its full token history. The GK model serves decode only,
so the mode runs on a disaggregated-inference decode server.

With structured outputs, every decode call takes a logit mask, the all-True
mask on a step without a grammar bitmask. Under LM-head data parallelism the
model gathers the rows of the LM-head DP group but each rank samples its own
vocabulary shard, so the ranks of the group exchange the mask on the host
every step. With logprobs the call returns the gathered
logits of the step next to the sampled tokens.

A row takes its input ID in one of three ways:

* A row that still consumes a prompt position (the DI decode bootstrap row)
  takes that prompt token from the host copy kept at admission.
* A row whose request was a row of the previous decode step, with the same row
  count, takes the reordered future.
* Any other row reads its request's last sampled token back from the graph that
  produced it. Every TP rank makes the same decision and reads the same graph
  output, so the ranks stay in step.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Columns of a sampling-parameter row: top_k, top_p, temperature.
SAMPLING_PARAM_COLUMNS = 3


def lm_head_dp_mask_send_buffer(
    shard_mask: Callable[[int, int], np.ndarray],
    lm_head_tp_rank: int,
    lm_head_tp_size: int,
    lm_head_dp_size: int,
    shard_width: int,
) -> np.ndarray:
    """Stack the vocabulary slice of each LM-head DP peer for an all-to-all.

    The ranks of an LM-head DP group hold different shards of the LM-head
    vocabulary. A rank sends each peer the peer's shard of its own rows, so
    after the all-to-all every rank holds the rows of the whole group for its
    own shard.

    Args:
        shard_mask: Return the ``[rows, width]`` mask of the local rows for the
            vocabulary range that starts at the first argument.
        lm_head_tp_rank: This rank's position in the LM-head TP group.
        lm_head_tp_size: Size of the LM-head TP group.
        lm_head_dp_size: Size of the LM-head DP group.
        shard_width: Vocabulary width of one LM-head shard.

    Returns:
        The ``[lm_head_dp_size * rows, shard_width]`` bool send buffer, peer
        by peer in group order.

    Raises:
        ValueError: If the LM-head TP size is not a multiple of the DP size.
    """
    if lm_head_tp_size % lm_head_dp_size != 0:
        raise ValueError(
            f"lm_head_tp_size {lm_head_tp_size} is not a multiple of "
            f"lm_head_dp_size {lm_head_dp_size}"
        )
    base_tp_size = lm_head_tp_size // lm_head_dp_size
    tp_position = lm_head_tp_rank % base_tp_size
    chunks = [
        shard_mask((dp_rank * base_tp_size + tp_position) * shard_width, shard_width)
        for dp_rank in range(lm_head_dp_size)
    ]
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=bool)


@dataclass(frozen=True)
class DecodeRowPlan:
    """Host operands of the in-graph reorder for one decode step.

    Attributes:
        host_input_ids: ``[B]`` int32 input IDs for the rows the mask selects.
        perm: ``[B]`` int64 row of the previous step's output per row.
        mask: ``[B]`` bool, True where the row takes ``host_input_ids``.
        num_reordered: Rows that take the reordered future.
        num_prompt: Rows that take a host prompt token.
        num_readback: Rows that read a sampled token back from the device.
    """

    host_input_ids: np.ndarray
    perm: np.ndarray
    mask: np.ndarray
    num_reordered: int
    num_prompt: int
    num_readback: int


def plan_decode_rows(
    row_req_ids: Sequence[str],
    num_computed: Sequence[int],
    prefill_len: Sequence[int],
    prompt_tokens: Sequence[Sequence[int]],
    num_rows: int,
    prev_row_by_req: dict[str, int] | None,
    read_back: Callable[[str], int],
) -> DecodeRowPlan:
    """Plan how each row of a decode step gets its input ID.

    Args:
        row_req_ids: Request ID of each active row, in row order.
        num_computed: Host computed-token count of each active row.
        prefill_len: Prefill length of each active row.
        prompt_tokens: Full prefill token list of each active row.
        num_rows: Row count ``B`` of the graph, active rows plus padding.
        prev_row_by_req: Row of each request in the previous decode step's
            output, or None when that output cannot be reordered (no previous
            decode step, or another row count).
        read_back: Return a request's last sampled token from the device.

    Returns:
        The host operands. Padding rows read host ID 0 at perm 0.

    Raises:
        ValueError: If there are more active rows than ``num_rows``.
    """
    num_active = len(row_req_ids)
    if num_active > num_rows:
        raise ValueError(f"{num_active} active rows exceed the graph's {num_rows}")
    host_input_ids = np.zeros(num_rows, dtype=np.int32)
    perm = np.zeros(num_rows, dtype=np.int64)
    mask = np.ones(num_rows, dtype=bool)
    num_reordered = num_prompt = num_readback = 0
    for row, req_id in enumerate(row_req_ids):
        computed = int(num_computed[row])
        if computed < int(prefill_len[row]):
            host_input_ids[row] = int(prompt_tokens[row][computed])
            num_prompt += 1
        elif prev_row_by_req is not None and req_id in prev_row_by_req:
            perm[row] = prev_row_by_req[req_id]
            mask[row] = False
            num_reordered += 1
        else:
            host_input_ids[row] = int(read_back(req_id))
            num_readback += 1
    return DecodeRowPlan(
        host_input_ids=host_input_ids,
        perm=perm,
        mask=mask,
        num_reordered=num_reordered,
        num_prompt=num_prompt,
        num_readback=num_readback,
    )


class StatelessDecodeState:
    """Host state of the stateless decode graph in the V2 runner.

    Keep a host copy of each slot's prefill tokens and sampling row, the
    previous decode step's output with its row of each request, and for each
    request the graph output that holds its last sampled token.
    """

    # Log the input-ID sources every this many decode steps.
    LOG_EVERY_STEPS = 2000

    def __init__(self, num_state_rows: int) -> None:
        self.sampling_rows = np.zeros(
            (num_state_rows, SAMPLING_PARAM_COLUMNS), dtype=np.float32
        )
        self.prompt_tokens: dict[int, list[int]] = {}
        self._prev_output: torch.Tensor | None = None
        self._prev_row_by_req: dict[str, int] = {}
        self._last_source: dict[str, tuple[torch.Tensor, int]] = {}
        self.steps = 0
        self.rows_reordered = 0
        self.rows_prompt = 0
        self.rows_readback = 0

    def admit(
        self,
        slot: int,
        req_id: str,
        prefill_token_ids: list[int],
        sampling_row: np.ndarray,
    ) -> None:
        """Record the host data of an admitted (or resumed) request."""
        self.prompt_tokens[slot] = prefill_token_ids
        self.sampling_rows[slot] = sampling_row
        # The previous occupant of the request ID is gone. Its tokens are in
        # the new prefill token list.
        self._last_source.pop(req_id, None)
        self._prev_row_by_req.pop(req_id, None)

    def remove(self, req_id: str, slot: int | None) -> None:
        """Drop the host data of a finished or preempted request."""
        self._last_source.pop(req_id, None)
        self._prev_row_by_req.pop(req_id, None)
        if slot is not None:
            self.prompt_tokens.pop(slot, None)

    def plan(
        self,
        row_req_ids: Sequence[str],
        slots: Sequence[int],
        num_computed: Sequence[int],
        prefill_len: Sequence[int],
        num_rows: int,
    ) -> tuple[DecodeRowPlan, torch.Tensor | None]:
        """Plan one decode step and return the future the reorder reads.

        Returns:
            The plan, and the previous decode output when the plan reorders
            it, else None (the caller passes a zero future of ``[B]``).
        """
        prev = self._prev_output
        # The future must match the input IDs ([B] int32), or the call would
        # retrace the graph.
        usable = (
            prev is not None
            and tuple(prev.shape) == (num_rows,)
            and prev.dtype == torch.int32
        )
        host_values: dict[int, np.ndarray] = {}

        def read_back(req_id: str) -> int:
            source = self._last_source.get(req_id)
            if source is None:
                raise RuntimeError(
                    f"Stateless decode: request {req_id!r} continues decode, but no "
                    "graph output holds its last sampled token."
                )
            tensor, row = source
            key = id(tensor)
            if key not in host_values:
                host_values[key] = tensor.reshape(-1).cpu().numpy()
            return int(host_values[key][row])

        plan = plan_decode_rows(
            row_req_ids,
            num_computed,
            prefill_len,
            [self.prompt_tokens.get(int(slot), ()) for slot in slots],
            num_rows,
            self._prev_row_by_req if usable else None,
            read_back,
        )
        self.steps += 1
        self.rows_reordered += plan.num_reordered
        self.rows_prompt += plan.num_prompt
        self.rows_readback += plan.num_readback
        if self.steps % self.LOG_EVERY_STEPS == 0:
            logger.info(
                "Stateless decode input IDs after %d steps: %d reordered rows, "
                "%d prompt-token rows, %d read-back rows",
                self.steps,
                self.rows_reordered,
                self.rows_prompt,
                self.rows_readback,
            )
        return plan, (prev if usable and plan.num_reordered else None)

    def host_sampling_params(self, slots: Sequence[int], num_rows: int) -> np.ndarray:
        """Return the ``[B, 3]`` sampling rows of a step. Padding rows are zero."""
        out = np.zeros((num_rows, SAMPLING_PARAM_COLUMNS), dtype=np.float32)
        if len(slots):
            out[: len(slots)] = self.sampling_rows[np.asarray(slots, dtype=np.int64)]
        return out

    def record_decode(self, sampled: torch.Tensor, row_req_ids: Sequence[str]) -> None:
        """Record a submitted decode step's output as the next step's future."""
        self._prev_output = sampled
        self._prev_row_by_req = {req_id: row for row, req_id in enumerate(row_req_ids)}
        for row, req_id in enumerate(row_req_ids):
            self._last_source[req_id] = (sampled, row)

    def record_prefill(
        self, sampled: torch.Tensor, req_id: str, final_chunk: bool
    ) -> None:
        """Record a submitted prefill step. Its output cannot be reordered."""
        self._prev_output = None
        self._prev_row_by_req = {}
        if final_chunk:
            self._last_source[req_id] = (sampled, 0)
