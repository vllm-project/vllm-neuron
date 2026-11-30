# SPDX-License-Identifier: Apache-2.0
"""M-RoPE positions of the V2 Neuron model runner.

Keep the M-RoPE position table of each request and build the
``[3, padded_num_tokens]`` positions of each step. The table of a request
stays through a preemption, as in the V1 runner, because a resumed request
comes back as a new request.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Number of M-RoPE position axes (temporal, height, width).
MROPE_NUM_AXES = 3


def mrope_rotary_positions(
    positions: np.ndarray,
    row_of_token: np.ndarray,
    row_tables: Sequence[tuple[np.ndarray, int] | None],
    padded_num_tokens: int,
) -> np.ndarray:
    """Build the ``[3, padded_num_tokens]`` M-RoPE position IDs of one step.

    A token inside the prompt of its row reads the precomputed table of the
    row. A token after the prompt gets ``position + delta`` on all three
    axes. A row without a table (for example a synthetic warmup row) uses the
    1-D position on all three axes. Padding tokens get position 0, as the
    1-D positions do.

    Args:
        positions: ``[T]`` int64 1-D positions of the scored tokens.
        row_of_token: ``[T]`` int64 batch row of each scored token.
        row_tables: Per batch row, the ``([3, prompt_len] table, delta)``
            pair, or ``None``.
        padded_num_tokens: Token width of the compiled graph.

    Returns:
        A ``[3, padded_num_tokens]`` int64 array.

    Example:
        >>> table = np.array([[0, 1, 1], [0, 1, 2], [0, 2, 1]])
        >>> out = mrope_rotary_positions(
        ...     np.array([1, 2, 3]), np.array([0, 0, 0]), [(table, -1)], 4)
        >>> out.tolist()
        [[1, 1, 2, 0], [1, 2, 2, 0], [2, 1, 2, 0]]
    """
    num_tokens = positions.shape[0]
    assert num_tokens <= padded_num_tokens, (
        f"{num_tokens} scored tokens exceed the graph width {padded_num_tokens}"
    )
    positions = positions.astype(np.int64, copy=False)
    row_of_token = row_of_token.astype(np.int64, copy=False)
    num_rows = len(row_tables)
    delta_by_row = np.zeros(num_rows, dtype=np.int64)
    prompt_len_by_row = np.zeros(num_rows, dtype=np.int64)
    for row, entry in enumerate(row_tables):
        if entry is not None:
            prompt_len_by_row[row] = entry[0].shape[1]
            delta_by_row[row] = entry[1]

    out = np.zeros((MROPE_NUM_AXES, padded_num_tokens), dtype=np.int64)
    if num_tokens == 0:
        return out
    out[:, :num_tokens] = positions + delta_by_row[row_of_token]

    # Tokens inside the prompt read the table of their row. In V2 only a
    # prefill row (at most one per step) or a decode bootstrap row has them.
    in_prompt = positions < prompt_len_by_row[row_of_token]
    if in_prompt.any():
        for row in np.unique(row_of_token[in_prompt]).tolist():
            token_idx = np.nonzero(in_prompt & (row_of_token == row))[0]
            table = row_tables[row][0]
            out[:, token_idx] = table[:, positions[token_idx]]
    return out


class NeuronRopeState:
    """Keep the M-RoPE position table of each request.

    Args:
        model: The loaded model. It implements ``get_mrope_input_positions``.

    Example:
        >>> rope = NeuronRopeState(model)  # doctest: +SKIP
        >>> rope.add_request("r0", [1, 2, 3], [])  # doctest: +SKIP
    """

    def __init__(self, model: Any):
        self.model = model
        # req_id -> ([3, prompt_len] int64 M-RoPE table, decode delta).
        self._tables: dict[str, tuple[np.ndarray, int]] = {}

    def add_request(
        self, req_id: str, prompt_token_ids: list[int], mm_features
    ) -> None:
        """Compute the M-RoPE table of a new request.

        A resumed request keeps the table that its first admission computed.

        Args:
            req_id: Scheduler request ID.
            prompt_token_ids: Prompt token IDs of the request.
            mm_features: The ``MultiModalFeatureSpec`` list of the request.

        Example:
            >>> rope.add_request("r0", [1, 2, 3], [])  # doctest: +SKIP
        """
        if req_id in self._tables:
            return
        mrope_features = [
            f for f in (mm_features or []) if f.modality != "prompt_embeds"
        ]
        table, delta = self.model.get_mrope_input_positions(
            list(prompt_token_ids), mrope_features
        )
        table_np = np.asarray(table, dtype=np.int64)
        assert table_np.shape == (MROPE_NUM_AXES, len(prompt_token_ids)), (
            f"M-RoPE table of {req_id!r} has shape {table_np.shape}; expected "
            f"({MROPE_NUM_AXES}, {len(prompt_token_ids)})"
        )
        self._tables[req_id] = (table_np, int(delta))

    def remove_request(self, req_id: str) -> None:
        """Forget the table of a finished request.

        Args:
            req_id: Scheduler request ID.

        Example:
            >>> rope.remove_request("r0")  # doctest: +SKIP
        """
        self._tables.pop(req_id, None)

    def get_entry(self, req_id: str | None) -> tuple[np.ndarray, int] | None:
        """Return the M-RoPE table and delta of a request, or ``None``.

        Args:
            req_id: Scheduler request ID, or ``None`` for a synthetic row.

        Returns:
            The ``([3, prompt_len] table, delta)`` pair, or ``None``.

        Example:
            >>> rope.get_entry("r0")  # doctest: +SKIP
        """
        if req_id is None:
            return None
        return self._tables.get(req_id)

    def prepare_positions(
        self,
        positions: np.ndarray,
        row_of_token: np.ndarray,
        row_req_ids: Sequence[str | None],
        padded_num_tokens: int,
    ) -> np.ndarray:
        """Build the M-RoPE positions of one step.

        Args:
            positions: ``[T]`` int64 1-D positions of the scored tokens.
            row_of_token: ``[T]`` int64 batch row of each scored token.
            row_req_ids: Request ID of each batch row, or ``None`` for a
                synthetic row.
            padded_num_tokens: Token width of the compiled graph.

        Returns:
            A ``[3, padded_num_tokens]`` int64 array.

        Example:
            >>> rope.prepare_positions(pos, rows, ["r0"], 16)  # doctest: +SKIP
        """
        return mrope_rotary_positions(
            positions,
            row_of_token,
            [self.get_entry(r) for r in row_req_ids],
            padded_num_tokens,
        )


def get_rope_state(model_config: Any, model: torch.nn.Module) -> NeuronRopeState | None:
    """Create a ``NeuronRopeState`` when the model uses M-RoPE.

    vLLM sets ``uses_mrope`` from the HF rope configuration. Use M-RoPE only
    when the model also implements ``SupportsMRoPE``. The Qwen3-ASR text
    decoder declares M-RoPE in its configuration and uses 1-D RoPE.

    Args:
        model_config: The vLLM model configuration.
        model: The loaded (uncompiled) model.

    Returns:
        The rope state, or ``None`` for a model with 1-D positions.

    Example:
        >>> rope = get_rope_state(vllm_config.model_config, model)  # doctest: +SKIP
    """
    from vllm_neuron.model.interfaces import SupportsMRoPE

    if not getattr(model_config, "uses_mrope", False):
        return None
    unwrapped = getattr(model, "_orig_mod", model)
    if not isinstance(unwrapped, SupportsMRoPE):
        logger.info(
            "Model %s declares M-RoPE in its config but does not implement "
            "SupportsMRoPE. Use standard positions.",
            type(unwrapped).__name__,
        )
        return None
    return NeuronRopeState(model)
