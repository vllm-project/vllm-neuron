# SPDX-License-Identifier: Apache-2.0
"""Compiled draft graph of a draft model that reads target hidden states.

EAGLE3 and MTP share this graph. An EAGLE3 draft reads auxiliary layers of the
target, and an MTP draft reads the target's final hidden states.

Each step runs two graphs back to back on the device queue: the target graph
(prefill or verify), then this draft graph. The draft graph writes the draft
model's KV cache at the positions the target just processed, proposes ``K``
drafts per row, and stores them in the per-slot draft buffer that the next
verify graph reads. Nothing is read back to the host in between.

The adapter has two fixed-shape flavors, selected by whether ``linear_idx``
is passed, matching the two target-graph flavors:

- Verify (decode): ``R`` rows of ``K + 1`` tokens, or of one token for a step
  near max_model_len. The positions and KV-write slots are the ones the verify
  graph computed from the device counts. The draft model continues from each
  row's last emitted token.
- Prefill: the tokens of one prefill chunk, with the host positions and slot
  mapping of the target prefill. The draft model continues from the last
  scored token.

Draft inputs come from the committed token history (see
:mod:`..draft_inputs`), so the draft graph runs after the target commit.
"""

from __future__ import annotations

import torch

from ..draft_inputs import (
    group_slot_mapping,
    prefill_draft_input_ids,
    verify_draft_input_ids,
    verify_draft_sampling_positions,
    verify_token_valid,
    write_drafts_by_slot,
)
from ..drafter import NO_DRAFT_TOKEN


def _with_slot_mapping(
    attn_metadata: dict,
    slot_mappings_by_group: tuple[torch.Tensor | None, ...],
) -> dict:
    """Return metadata that writes each draft cache group at its verified slots.

    Layers in one KV-cache group share one replacement dictionary, like the
    host-built metadata.
    """
    groups = {}
    output = {}
    for name, metadata in attn_metadata.items():
        group = metadata["kv_group"]
        if group not in groups:
            replaced = dict(metadata)
            replaced["slot_mapping"] = group_slot_mapping(slot_mappings_by_group, group)
            groups[group] = replaced
        output[name] = groups[group]
    return output


class NeuronHiddenStateDraftAdapter(torch.nn.Module):
    """Wrap a hidden-state draft model with the draft graph's tensor contract.

    Args:
        model: An EAGLE3 draft such as ``Eagle3LlamaForCausalLM``, or an MTP
            draft with the same interface. Its forward takes ``input_ids``,
            ``positions``, ``initial_target_hidden_states``, ``attn_metadata``,
            ``sampling_positions`` and ``rank``, and returns
            ``(stacked, drafts, logits)`` with ``[R, K]`` drafts.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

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
        """Fill the draft KV cache, propose drafts, and store them by slot.

        Args:
            aux_hidden_states: ``[T, A*H]`` target hidden states of the target
                step: ``A = 3`` auxiliary layers for EAGLE3, ``A = 1`` final
                layer for MTP.
            positions: ``[T]`` token positions of the target step.
            attn_metadata: Per-layer metadata of the draft layers, built for the
                target step.
            token_store: ``[S, L]`` token history after the target commit.
            row_to_slot: ``[R]`` stable slot per output row.
            input_valid_mask: ``[R]`` real-row mask (verify) or ``[T]``
                real-token mask (prefill).
            slot_active_row: ``[S]`` output row per active slot, or ``-1``.
            draft_by_slot: ``[S, K]`` stored drafts.
            sampled_tokens: The target step's emitted tokens: ``[R, W]`` for
                verify, with ``W`` tokens per row, ``[R]`` for prefill.
            rank: Tensor-parallel rank tensor.
            linear_idx: ``[T]`` flat token-history index of each prefill
                token. Omit for verify.
            sampling_positions: ``[R]`` token index of each prefill row's
                last scored token. Prefill only.
            spec_num_draft: ``[R]`` real drafts per verify row. Verify only.
            slot_mappings_by_group: One ``[T]`` KV-write slot tensor per cache
                group. Recurrent groups use ``None``. Verify only.

        Returns:
            ``(draft_by_slot, sampled_tokens)``: the ``[S, K]`` draft buffer,
            updated in place at the slots of the rows only, and a computed
            copy of ``sampled_tokens``. The copy is an output of this graph,
            so reading it back waits for the draft graph, including its
            KV-cache writes, to finish.
        """
        if linear_idx is None:
            num_spec = positions.shape[0] // row_to_slot.shape[0] - 1
            token_valid = verify_token_valid(input_valid_mask, spec_num_draft, num_spec)
            input_ids = verify_draft_input_ids(
                token_store, positions, token_valid, row_to_slot, num_spec
            )
            draft_metadata = _with_slot_mapping(
                attn_metadata,
                slot_mappings_by_group,
            )
            draft_sampling_positions = verify_draft_sampling_positions(sampled_tokens)
        else:
            input_ids = prefill_draft_input_ids(
                token_store, linear_idx, positions, input_valid_mask
            )
            draft_metadata = attn_metadata
            draft_sampling_positions = sampling_positions.to(torch.int64)

        _, drafts, _ = self.model(
            input_ids=input_ids,
            positions=positions.to(torch.int64),
            initial_target_hidden_states=aux_hidden_states,
            attn_metadata=draft_metadata,
            sampling_positions=draft_sampling_positions,
            rank=rank,
        )
        new_draft_by_slot = write_drafts_by_slot(
            draft_by_slot, row_to_slot, slot_active_row, drafts
        )
        sampled_out = torch.where(
            sampled_tokens >= 0,
            sampled_tokens,
            torch.full_like(sampled_tokens, NO_DRAFT_TOKEN),
        )
        return new_draft_by_slot, sampled_out
