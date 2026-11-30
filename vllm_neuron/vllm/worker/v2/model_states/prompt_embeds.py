# SPDX-License-Identifier: Apache-2.0
"""Keep user-provided prompt embeddings and build the prefill operands.

A server with prompt embeddings enabled compiles each prefill graph with two
more inputs: ``inputs_embeds [P, H]`` and ``is_token_ids [P]``. The model
keeps the token embedding where ``is_token_ids`` is True and takes the
``inputs_embeds`` row elsewhere. Decode graphs do not change, because every
decode position holds a sampled token.

A prefill step runs one request. Its window covers absolute positions
``num_computed .. num_computed + query_len - 1``. A position below the length
of the request's embeddings uses its embedding row, unless the per-position
``prompt_is_token_ids`` mask of a mixed prompt marks it as a token.
"""

from __future__ import annotations

import numpy as np
import torch


class NeuronPromptEmbedsState:
    """Host state for user-provided prompt embeddings, keyed by slot.

    Args:
        hidden_size: The width of one embedding row.
        dtype: The dtype of the embedding operand.
    """

    def __init__(self, hidden_size: int, dtype: torch.dtype) -> None:
        self.hidden_size = hidden_size
        self.dtype = dtype
        # slot -> (embeddings [N, H] on the host, is-token-ids mask [N] or None).
        self._by_slot: dict[int, tuple[torch.Tensor, np.ndarray | None]] = {}
        # (token bucket, device) -> operands of a window with no embedding
        # position. Reused across steps; the graph never writes them.
        self._passthrough: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def add_request(self, slot: int, new_req) -> None:
        """Store the prompt embeddings of a request admitted into ``slot``.

        Args:
            slot: The request-state slot of the request.
            new_req (NewRequestData): Scheduler data of the request.
        """
        prompt_embeds = getattr(new_req, "prompt_embeds", None)
        if prompt_embeds is None:
            self._by_slot.pop(slot, None)
            return
        embeds = prompt_embeds.to(device="cpu", dtype=self.dtype).contiguous()
        mask = getattr(new_req, "prompt_is_token_ids", None)
        self._by_slot[slot] = (
            embeds,
            None if mask is None else np.asarray(mask, dtype=bool),
        )

    def remove_request(self, slot: int) -> None:
        """Drop the prompt embeddings stored for ``slot``."""
        self._by_slot.pop(slot, None)

    def _embedding_positions(self, slot: int, positions: np.ndarray) -> np.ndarray:
        """Return a mask of the ``positions`` that take an embedding row."""
        entry = self._by_slot.get(slot)
        if entry is None:
            return np.zeros(positions.shape, dtype=bool)
        embeds, is_token = entry
        use = positions < embeds.shape[0]
        if is_token is not None:
            use[use] = ~is_token[positions[use]]
        return use

    def needs_embedding(self, slot: int, position: int) -> bool:
        """Return whether ``position`` of the request in ``slot`` is an embedding."""
        return bool(self._embedding_positions(slot, np.array([position]))[0])

    def prefill_operands(
        self,
        slot: int | None,
        positions: np.ndarray,
        token_bucket: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the embedding operands of one prefill graph.

        Args:
            slot: The slot of the step's request, or ``None`` for a synthetic
                step.
            positions: The absolute positions of the scored tokens.
            token_bucket: The token capacity of the graph.
            device: The device of the operands.

        Returns:
            ``inputs_embeds [token_bucket, H]`` and ``is_token_ids
            [token_bucket]``.
        """
        use = (
            self._embedding_positions(slot, positions)
            if slot is not None
            else np.zeros(positions.shape, dtype=bool)
        )
        if not use.any():
            return self._passthrough_operands(token_bucket, device)
        embeds, _ = self._by_slot[slot]
        rows = np.nonzero(use)[0]
        inputs_embeds = torch.zeros(token_bucket, self.hidden_size, dtype=self.dtype)
        inputs_embeds[torch.from_numpy(rows)] = embeds[
            torch.from_numpy(positions[rows].astype(np.int64))
        ]
        is_token_ids = np.ones(token_bucket, dtype=bool)
        is_token_ids[rows] = False
        return inputs_embeds.to(device), torch.from_numpy(is_token_ids).to(device)

    def _passthrough_operands(
        self, token_bucket: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached operands that keep every token embedding."""
        key = (token_bucket, str(device))
        cached = self._passthrough.get(key)
        if cached is None:
            cached = (
                torch.zeros(
                    token_bucket, self.hidden_size, dtype=self.dtype, device=device
                ),
                torch.ones(token_bucket, dtype=torch.bool, device=device),
            )
            self._passthrough[key] = cached
        return cached
