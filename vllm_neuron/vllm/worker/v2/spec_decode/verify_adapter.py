# SPDX-License-Identifier: Apache-2.0
"""Target graph of a speculative-decoding step on the V2 runner.

Prefill graphs are unchanged: a call with ``linear_idx`` delegates to
:class:`NeuronForwardAdapter`. A decode call runs one fixed-stride verify
step. Each row owns ``K + 1`` tokens. Token ``j = 0`` is the carried last
token, or the token at the last prompt position for a bootstrap row. Tokens
``j = 1 .. K`` are the drafts that the previous draft graph stored for the
slot of the row. A step with a row near max_model_len has one token per row
and no drafts. The row width follows from the operand shapes, so each width
is its own graph. The graph derives the positions and the KV-write slots from
the device computed-token counts, so asynchronous scheduling does not need
the acceptance of the previous step on the host.

The model call is unchanged. The model samples at every token. The graph
accepts the drafts greedily against the sampled targets, or with synthetic
acceptance when the adapter has synthetic rates, and commits the emitted
tokens to the device state. Both flavors also return the auxiliary
hidden states of the target for the draft graph, and the gathered logits when
log probabilities or debug logits are enabled.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vllm_neuron.functional.combine_sampled_tokens import (
    build_decode_input_ids_from_store,
)
from vllm_neuron.vllm.worker.neuron_forward_adapter import (
    PAD_TOKEN,
    NeuronForwardAdapter,
    _gathered_logits,
    _reinterpret_uint32_as_int32,
)

from .drafter import read_drafts_by_slot
from .positions import (
    verify_model_positions,
    verify_positions_and_slot_mapping,
)
from .recurrent_state import (
    commit_recurrent_read_page,
    with_recurrent_read_page,
)
from .rejection import draw_synthetic_coins, greedy_accept, synthetic_accept
from .state_commit import commit_accepted_tokens


# The dtype of the emitted verify tokens. The draft precompile builds its
# placeholder of the verify output with the same dtype, so the precompiled
# draft graphs match the warmup inputs.
VERIFY_TOKEN_DTYPE = torch.int64


def _with_slot_mapping(
    attn_metadata: dict,
    slot_mapping: torch.Tensor,
    block_rows_by_group: tuple[torch.Tensor | None, ...],
    primary_group: int,
    *,
    num_computed_tokens: torch.Tensor,
    row_to_slot: torch.Tensor,
    num_draft: torch.Tensor,
    input_valid_mask: torch.Tensor,
    num_spec_tokens: int,
) -> tuple[dict, tuple[torch.Tensor | None, ...]]:
    """Set and return each attention group's slots from untrimmed block rows."""
    groups: dict[int, dict] = {}
    output = {}
    slots_by_group: list[torch.Tensor | None] = [None] * len(block_rows_by_group)
    for name, metadata in attn_metadata.items():
        group = metadata["kv_group"]
        if group not in groups:
            replaced = dict(metadata)
            if "recurrent_state_read_page_ids" not in metadata:
                if group >= len(block_rows_by_group):
                    raise ValueError(
                        "Speculative verify has no block-row entry for "
                        f"attention group {group}. Pass one entry per cache group."
                    )
                block_rows = block_rows_by_group[group]
                if block_rows is None:
                    raise ValueError(
                        "Speculative verify has no untrimmed block rows for "
                        f"attention group {group}. Pass one raw block-row tensor "
                        "for every attention group."
                    )
                if group == primary_group:
                    group_slots = slot_mapping
                else:
                    _, group_slots, _ = verify_positions_and_slot_mapping(
                        num_computed_tokens=num_computed_tokens,
                        row_to_slot=row_to_slot,
                        num_draft=num_draft,
                        input_valid_mask=input_valid_mask,
                        block_rows=block_rows,
                        block_size=metadata["block_size"],
                        num_spec_tokens=num_spec_tokens,
                    )
                replaced["slot_mapping"] = group_slots
                slots_by_group[group] = group_slots
            groups[group] = replaced
        output[name] = groups[group]
    return output, tuple(slots_by_group)


class NeuronSpecVerifyAdapter(NeuronForwardAdapter):
    """Run prefill unchanged and decode as a fixed-stride verify step.

    Args:
        model: The target model, configured to return the hidden states that
            its draft reads: auxiliary layers for EAGLE3, the final hidden
            states for MTP.
        emit_gathered_logits: Also return the gathered logits of every sampled
            token as the last output, for log probabilities and debug logits.
        synthetic_acceptance_rates: The ``K`` unconditional acceptance rates
            of synthetic rejection sampling, or ``None`` for greedy
            acceptance. The choice is fixed when the graph is traced.

    A verify step with recurrent read pages asks the model for one recurrent
    checkpoint per verified token through the recurrent metadata
    (``RECURRENT_STATE_CHECKPOINT_EACH_TOKEN``), so that the step can keep the
    state of the last accepted token.
    """

    def __init__(
        self,
        model,
        emit_gathered_logits: bool = False,
        synthetic_acceptance_rates: Sequence[float] | None = None,
    ) -> None:
        super().__init__(
            model,
            emit_gathered_logits=emit_gathered_logits,
            emit_aux_hidden_states=True,
        )
        self.synthetic_acceptance_rates = (
            None
            if synthetic_acceptance_rates is None
            else tuple(float(rate) for rate in synthetic_acceptance_rates)
        )

    def forward(
        self,
        positions: torch.Tensor,
        attn_metadata,
        sampling_positions: torch.Tensor,
        row_to_slot: torch.Tensor,
        input_valid_mask: torch.Tensor,
        slot_active_row: torch.Tensor,
        query_len_by_slot: torch.Tensor,
        prefill_len: torch.Tensor,
        token_store: torch.Tensor,
        num_computed_tokens: torch.Tensor,
        total_len: torch.Tensor,
        last_sampled_tokens: torch.Tensor,
        sampling_params: torch.Tensor,
        rank: torch.Tensor,
        next_token_by_slot: torch.Tensor,
        linear_idx: torch.Tensor | None = None,
        spec_num_draft: torch.Tensor | None = None,
        spec_block_rows_raw: tuple[torch.Tensor | None, ...] | None = None,
        draft_by_slot: torch.Tensor | None = None,
        recurrent_read_pages_by_group: tuple[torch.Tensor | None, ...] = (),
    ):
        """Execute one prefill step, or one verify step for decode.

        The verify-only arguments are ``spec_num_draft`` (``[R]`` int32 real
        drafts per row, from the scheduled token count),
        ``spec_block_rows_raw`` (one ``[R, C]`` int32 zero-padded block-row
        tensor per attention group, with ``None`` for recurrent groups), and
        ``draft_by_slot`` (the ``[S, K]`` stored drafts per slot). On the
        verify path the host ``positions`` and metadata ``slot_mapping`` are
        placeholders: the graph computes them from the device counts.

        A verify step has ``W = K + 1`` or ``W = 1`` tokens per row, given by
        ``positions`` of shape ``[R * W]``.

        ``recurrent_read_pages_by_group`` holds the accepted page ID per
        stable slot. Recurrent groups have int32 tensors. Attention groups
        have ``None``. Attention-only models omit the tuple.

        Returns:
            For prefill, the base adapter outputs followed by the ``[T, A*H]``
            hidden states that the draft reads (``A = 3`` auxiliary layers for
            EAGLE3, ``A = 1`` final layer for MTP). For verify, the ``[R, W]``
            emitted tokens (``-1`` after the last emitted token of each row), the
            state bundle (its four inputs, updated in place at the slots of
            the rows only), the non-aliased next-token carry, the
            ``[R * W, A*H]`` draft hidden states, the ``[R * W]``
            positions, and one ``[R * W]`` KV-write slot tensor per cache
            group. Recurrent groups use ``None``. With gathered logits enabled,
            both end with the gathered logits of every sampled token: ``[R, V]``
            for prefill, ``[R * W, V]`` for verify. A hybrid call returns
            ``(outputs, pages)``: the outputs above and the updated recurrent
            page tuple.
        """
        # Access cache carriers before any mutable request-state operand.
        self._touch_kv_caches()
        if linear_idx is not None:
            metadata = self._with_recurrent_pages(
                attn_metadata,
                recurrent_read_pages_by_group,
                num_computed_tokens,
                row_to_slot,
                slot_active_row,
            )
            result = super().forward(
                positions=positions,
                attn_metadata=metadata,
                sampling_positions=sampling_positions,
                row_to_slot=row_to_slot,
                input_valid_mask=input_valid_mask,
                slot_active_row=slot_active_row,
                query_len_by_slot=query_len_by_slot,
                prefill_len=prefill_len,
                token_store=token_store,
                num_computed_tokens=num_computed_tokens,
                total_len=total_len,
                last_sampled_tokens=last_sampled_tokens,
                sampling_params=sampling_params,
                rank=rank,
                next_token_by_slot=next_token_by_slot,
                linear_idx=linear_idx,
            )
            if recurrent_read_pages_by_group:
                pages = self._commit_recurrent_pages(
                    metadata,
                    recurrent_read_pages_by_group,
                    row_to_slot,
                    slot_active_row,
                )
                return result, pages
            return result
        num_rows = row_to_slot.shape[0]
        width = positions.shape[0] // num_rows
        num_spec = width - 1
        attention = next(
            (
                metadata
                for metadata in attn_metadata.values()
                if "recurrent_state_read_page_ids" not in metadata
            ),
            None,
        )
        if attention is None:
            raise ValueError(
                "Speculative verify has no attention cache group. Configure at "
                "least one attention group for target verification."
            )
        primary_group = attention["kv_group"]
        if spec_block_rows_raw is None or primary_group >= len(spec_block_rows_raw):
            raise ValueError(
                "Speculative verify has no untrimmed block rows for its primary "
                f"attention group {primary_group}. Pass one entry per cache group."
            )
        primary_block_rows = spec_block_rows_raw[primary_group]
        if primary_block_rows is None:
            raise ValueError(
                "Speculative verify marks its primary attention group as "
                f"recurrent at index {primary_group}. Pass that group's raw "
                "attention block rows."
            )
        block_size = attention["block_size"]

        num_draft = torch.where(
            input_valid_mask,
            torch.clamp(spec_num_draft.to(torch.int32), min=0, max=num_spec),
            torch.zeros_like(spec_num_draft, dtype=torch.int32),
        )
        verify_positions, verify_slots, token_valid = verify_positions_and_slot_mapping(
            num_computed_tokens=num_computed_tokens,
            row_to_slot=row_to_slot,
            num_draft=num_draft,
            input_valid_mask=input_valid_mask,
            block_rows=primary_block_rows,
            block_size=block_size,
            num_spec_tokens=num_spec,
        )

        # Token j = 0: the same carry selection as the plain decode graph.
        bootstrap_slot = (slot_active_row >= 0) & (num_computed_tokens < prefill_len)
        bootstrap_col = torch.clamp(
            num_computed_tokens.to(torch.int64), max=token_store.shape[1] - 1
        )
        bootstrap_token_by_slot = torch.gather(
            token_store, dim=1, index=bootstrap_col.unsqueeze(1)
        )
        decode_token_by_slot = torch.where(
            bootstrap_slot.unsqueeze(1), bootstrap_token_by_slot, next_token_by_slot
        )
        placeholder = torch.full_like(row_to_slot, PAD_TOKEN, dtype=token_store.dtype)
        carry = build_decode_input_ids_from_store(
            placeholder, row_to_slot, decode_token_by_slot
        )

        input_ids = carry.to(token_store.dtype)
        if num_spec:
            # Tokens j = 1 .. K: the stored drafts. A -1 draft is fed as the
            # pad token. No target equals -1, so the draft is never accepted
            # and its embedding never reaches an emitted token.
            drafts = read_drafts_by_slot(draft_by_slot, row_to_slot)
            drafts = torch.where(
                input_valid_mask.reshape(-1, 1), drafts, torch.full_like(drafts, -1)
            )
            draft_inputs = torch.where(
                drafts >= 0, drafts, torch.full_like(drafts, PAD_TOKEN)
            ).to(token_store.dtype)
            input_ids = torch.cat(
                [input_ids.reshape(num_rows, 1), draft_inputs], dim=1
            ).reshape(-1)
        input_ids = torch.where(
            token_valid, input_ids, torch.full_like(input_ids, PAD_TOKEN)
        )

        # Every token samples with the parameters of its row.
        sampling_row_to_slot = torch.clamp(row_to_slot, min=0)
        row_params = torch.index_select(sampling_params, 0, sampling_row_to_slot)
        token_params = (
            row_params.unsqueeze(1)
            .expand(num_rows, width, row_params.shape[1])
            .reshape(num_rows * width, row_params.shape[1])
        )

        # The model reads its own copy of the positions, not the tensor the
        # slot mappings were computed from. See verify_model_positions.
        model_positions = verify_model_positions(
            num_computed_tokens=num_computed_tokens,
            row_to_slot=row_to_slot,
            num_draft=num_draft,
            input_valid_mask=input_valid_mask,
            num_spec_tokens=num_spec,
        )
        metadata, slots_by_group = _with_slot_mapping(
            attn_metadata,
            verify_slots,
            spec_block_rows_raw,
            primary_group,
            num_computed_tokens=num_computed_tokens,
            row_to_slot=row_to_slot,
            num_draft=num_draft,
            input_valid_mask=input_valid_mask,
            num_spec_tokens=num_spec,
        )
        metadata = self._with_recurrent_pages(
            metadata,
            recurrent_read_pages_by_group,
            num_computed_tokens,
            row_to_slot,
            slot_active_row,
            num_draft=num_draft,
        )
        # With recurrent pages, the metadata asks the model for one checkpoint
        # per verified token, so the step can commit the page of the last
        # accepted token below (see with_recurrent_read_page).
        result = self.model.forward(
            input_ids=input_ids,
            positions=model_positions,
            attn_metadata=metadata,
            sampling_positions=sampling_positions,
            sampling_params=token_params,
            logit_mask=None,
            rank=rank,
        )
        sampled = _reinterpret_uint32_as_int32(result[0], token_store.dtype)
        targets = sampled.reshape(num_rows, width).to(token_store.dtype)
        if num_spec and self.synthetic_acceptance_rates is not None:
            # Every rank draws the same coins: see draw_synthetic_coins.
            output_tokens, num_emitted = synthetic_accept(
                targets,
                drafts.to(token_store.dtype),
                num_draft,
                draw_synthetic_coins(num_rows, targets.device),
                self.synthetic_acceptance_rates,
            )
        elif num_spec:
            output_tokens, num_emitted = greedy_accept(
                targets, drafts.to(token_store.dtype), num_draft
            )
        else:
            # Without drafts every row emits its one target.
            output_tokens = targets
            num_emitted = torch.ones(num_rows, dtype=torch.int32, device=targets.device)
        # Every row of a verify step decodes, also a bootstrap row at the last
        # prompt position (num_computed == prefill_len - 1). Such a row
        # advances by its emitted tokens and commits them after the prompt.
        # Passing the computed count as the prefill length of those slots
        # makes the commit treat them as decode. With no drafts (one token)
        # the result equals the prefill-chunk commit, which also advances by
        # one and commits.
        commit_prefill_len = torch.where(
            num_computed_tokens >= prefill_len - 1,
            torch.minimum(prefill_len, num_computed_tokens),
            prefill_len,
        )
        bundle = commit_accepted_tokens(
            token_ids=token_store,
            num_computed_tokens=num_computed_tokens,
            total_len=total_len,
            last_sampled_tokens=last_sampled_tokens,
            prefill_len=commit_prefill_len,
            slot_active_row=slot_active_row,
            query_len_by_slot=query_len_by_slot,
            row_to_slot=row_to_slot,
            output_tokens=output_tokens,
            num_emitted=num_emitted,
        )
        next_token_out = bundle[3].clone()
        # Return the emitted tokens as VERIFY_TOKEN_DTYPE (int64). On Trn2 at
        # LNC2, the [R, 4] int32 token output of an MTP K3 verify graph reaches
        # the host with float bits in columns 2 and 3, although the in-graph
        # commit uses the correct tokens. The int64 output is correct for every
        # width. See test_verify_returns_int64_tokens.
        outputs = (
            output_tokens.to(VERIFY_TOKEN_DTYPE),
            bundle,
            next_token_out,
            result[1],
            verify_positions,
            slots_by_group,
        )
        if self.emit_gathered_logits:
            outputs = outputs + (_gathered_logits(result, True),)
        if recurrent_read_pages_by_group:
            pages = self._commit_recurrent_pages(
                metadata,
                recurrent_read_pages_by_group,
                row_to_slot,
                slot_active_row,
                checkpoint_index=num_emitted.to(torch.int32) - 1,
            )
            outputs = (outputs, pages)
        return outputs

    def _with_recurrent_pages(
        self,
        attn_metadata,
        pages_by_group,
        num_computed_tokens,
        row_to_slot,
        slot_active_row,
        num_draft=None,
    ):
        """Replace recurrent reads with each stable slot's accepted page."""
        if not pages_by_group:
            return attn_metadata
        groups = {}
        output = {}
        for name, metadata in attn_metadata.items():
            group = metadata["kv_group"]
            if group not in groups:
                pages = pages_by_group[group]
                groups[group] = (
                    with_recurrent_read_page(
                        metadata,
                        pages,
                        num_computed_tokens,
                        row_to_slot,
                        slot_active_row,
                        num_draft,
                    )
                    if pages is not None
                    else metadata
                )
            output[name] = groups[group]
        return output

    def _commit_recurrent_pages(
        self,
        attn_metadata,
        pages_by_group,
        row_to_slot,
        slot_active_row,
        checkpoint_index=None,
    ):
        """Store accepted recurrent pages and return the stable-slot carriers."""
        committed = set()
        for metadata in attn_metadata.values():
            group = metadata["kv_group"]
            pages = pages_by_group[group]
            if pages is None or group in committed:
                continue
            if checkpoint_index is None:
                # Prefill stores its final running page after internal checkpoints.
                index = torch.full_like(
                    row_to_slot,
                    metadata["recurrent_state_write_page_ids"].shape[1] - 1,
                    dtype=torch.int32,
                )
            else:
                index = checkpoint_index
            commit_recurrent_read_page(
                pages, metadata, index, row_to_slot, slot_active_row
            )
            committed.add(group)
        return pages_by_group
