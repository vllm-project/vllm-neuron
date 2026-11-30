# SPDX-License-Identifier: Apache-2.0
"""Compiled draft graph of DFlash speculative decoding on the V2 runner.

The draft graph runs after each target graph on the device queue, like the
EAGLE draft graph, and takes the same arguments. It writes the draft model's
context KV at the positions the request keeps, runs one non-causal query
block per row, and stores the ``K`` drafts in the per-slot draft buffer that
the next verify graph reads. Nothing is read back to the host in between.

The adapter has two fixed-shape flavors, selected by whether ``linear_idx``
is passed, matching the two target-graph flavors:

- Verify (decode): ``R`` rows of ``W = K + 1`` tokens, or of one token for a
  step near max_model_len. The context positions and slots are the ones the
  verify graph computed from the device counts.
- Prefill: the tokens of one prefill chunk, with the host positions and slot
  mapping of the target prefill.

See :mod:`.draft_inputs` for how the inputs follow from the target outputs.
"""

from __future__ import annotations

import torch

from vllm_neuron.vllm.worker.neuron_input_build import NULL_BLOCK_ID

from ..draft_inputs import (
    group_slot_mapping,
    with_draft_slot_mapping,
    write_drafts_by_slot,
)
from ..drafter import NO_DRAFT_TOKEN
from .draft_inputs import (
    prefill_bonus_tokens,
    prefill_seq_lens,
    query_block_draft_indices,
    query_block_input_ids,
    query_block_positions_and_slots,
    verify_bonus_tokens,
    verify_context_slots,
    verify_seq_lens,
)


def context_kv_fence(
    caches: list[torch.Tensor], seq_lens: torch.Tensor
) -> torch.Tensor:
    """Return an int64 zero that is computed from every KV cache in ``caches``.

    The query block reads the context KV through the attention kernel, in the
    same graph that writes it. On the device the kernel's cache reads are not
    ordered after that write, so a query can read the KV that the cache held
    before the write. Adding this value to the query positions makes every
    attention input depend on a read of each cache after the write, so the
    kernels start after the write.

    The value is selected by ``seq_lens < 0``, which never holds but is not
    known at compile time, so the dependency is kept.

    Args:
        caches: The KV caches that the context write updated.
        seq_lens: ``[R]`` request lengths after the target step.

    Returns:
        A 0-dim int64 tensor equal to zero.

    Example:
        >>> import torch
        >>> context_kv_fence([torch.ones(2, 3)], torch.tensor([4, 5])).item()
        0
    """
    probe = torch.stack([c.reshape(-1)[0].to(torch.float32) for c in caches]).sum()
    never = (seq_lens < 0).any()
    return torch.where(never, probe, torch.zeros_like(probe)).to(torch.int64)


class NeuronDFlashDraftAdapter(torch.nn.Module):
    """Wrap a DFlash draft model with the draft graph's tensor contract.

    Args:
        model: ``DFlashQwen3ForCausalLM``-compatible draft model. Its
            ``config`` has ``block_size`` and ``mask_token_id``, its
            ``write_context_kv`` writes the context KV of every layer, and its
            ``propose_query_block`` returns the flat drafts.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model
        self.block_len = model.config.block_size
        self.mask_token_id = model.config.mask_token_id

    def _kv_caches(self) -> list[torch.Tensor]:
        """Return the K and V cache of every draft layer."""
        caches = []
        for layer in self.model.model.layers:
            caches += [layer.self_attn.k_cache, layer.self_attn.v_cache]
        return caches

    def forward(
        self,
        aux_hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        token_store: torch.Tensor,
        row_to_slot: torch.Tensor,
        input_valid_mask: torch.Tensor,
        slot_active_row: torch.Tensor,
        draft_by_slot: torch.Tensor,
        sampled_tokens: torch.Tensor,
        rank: torch.Tensor,
        linear_idx: torch.Tensor | None = None,
        sampling_positions: torch.Tensor | None = None,
        spec_num_draft: torch.Tensor | None = None,
        slot_mappings_by_group: tuple[torch.Tensor | None, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write the context KV, propose drafts, and store them by slot.

        The arguments are those of the shared hidden-state draft graph (see
        :class:`..hidden_state.draft_adapter.NeuronHiddenStateDraftAdapter`).
        ``spec_num_draft`` and ``rank`` are not read: the emitted tokens give
        the kept context, and the draft model reads its rank from its own
        tensor-parallel group. ``row_to_slot`` gives the slot of each row's
        drafts.

        Returns:
            ``(draft_by_slot, sampled_tokens)``: the ``[S, K]`` draft buffer,
            updated in place at the slots of the rows only, and a computed
            copy of ``sampled_tokens``. The copy is an output of this graph,
            so reading it back waits for the draft graph, including its
            KV-cache writes, to finish.
        """
        del rank, spec_num_draft
        meta = next(iter(attn_metadata.values()))
        if linear_idx is None:
            # The verify graph returns one slot tensor per cache group. The
            # draft layers share one attention group.
            slot_mapping = group_slot_mapping(slot_mappings_by_group, meta["kv_group"])
            context_slots = verify_context_slots(slot_mapping, sampled_tokens)
            seq_lens = verify_seq_lens(positions, sampled_tokens)
            bonus = verify_bonus_tokens(sampled_tokens)
            row_valid = input_valid_mask
        else:
            host_slots = meta["slot_mapping"].to(torch.int64)
            context_slots = torch.where(
                input_valid_mask, host_slots, torch.full_like(host_slots, NULL_BLOCK_ID)
            )
            seq_lens = prefill_seq_lens(positions, sampling_positions)
            bonus = prefill_bonus_tokens(
                token_store, linear_idx, positions, sampling_positions
            )
            row_valid = torch.index_select(
                input_valid_mask, 0, sampling_positions.to(torch.int64)
            )

        self.model.write_context_kv(
            aux_hidden_states, positions.to(torch.int64), context_slots
        )

        num_rows = seq_lens.shape[0]
        query_positions, query_slots = query_block_positions_and_slots(
            seq_lens,
            row_valid,
            meta["block_table_tensor"],
            meta["block_size"],
            self.block_len,
        )
        query_positions = query_positions + context_kv_fence(
            self._kv_caches(), seq_lens
        )
        input_ids = query_block_input_ids(
            bonus.to(token_store.dtype), self.mask_token_id, self.block_len
        )
        drafts, _ = self.model.propose_query_block(
            input_ids=input_ids,
            positions=query_positions,
            attn_metadata=with_draft_slot_mapping(attn_metadata, query_slots),
            draft_indices=query_block_draft_indices(
                num_rows, self.block_len, seq_lens.device
            ),
        )
        drafts = drafts.reshape(num_rows, self.block_len - 1)
        new_draft_by_slot = write_drafts_by_slot(
            draft_by_slot, row_to_slot, slot_active_row, drafts
        )
        sampled_out = torch.where(
            sampled_tokens >= 0,
            sampled_tokens,
            torch.full_like(sampled_tokens, NO_DRAFT_TOKEN),
        )
        return new_draft_by_slot, sampled_out
