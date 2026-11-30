# SPDX-License-Identifier: Apache-2.0
"""Adapt standalone Neuron runner inputs to the compiled model forward pass.

Use one runner-owned host-to-device interface to build ``input_ids`` in the
graph, select per-request sampling parameters, call the unchanged model by
keyword, and commit device-authoritative state in the graph. Return sampled
tokens with the aliased state bundle and ordinary next-token carry.

Specialize prefill and decode as separate compiled graphs according to whether
``linear_idx`` is present. Allow index values to change between steps while
keeping their shapes fixed. Compile the adapter on a Neuron device and execute
it eagerly during CPU simulation.

Build one explicit attention-metadata dictionary per KV-cache group and alias
that dictionary across all layer names in the group.

With split sampling (structured outputs under async scheduling), the forward
graph ends at the logits and the sampler graph (``NeuronSplitSamplerAdapter``)
applies the grammar bitmask, samples, and commits the tokens.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from vllm_neuron.functional.combine_sampled_tokens import (
    build_decode_input_ids_from_store,
)
from vllm_neuron.vllm.worker.v2.jump_forward import (
    jump_forward_input_ids,
    jump_forward_output_tokens,
)
from vllm_neuron.vllm.worker.v2.spec_decode.state_commit import (
    commit_accepted_tokens,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec

# In-vocab pad id for masked-out input rows/tokens. 0 is a valid embedding index (never out of range);
# padded rows are excluded from sampling host-side and from attention by the block-table -1 sentinel, so
# the pad embedding never pollutes a real output. NEVER use a negative id (embedding is not defined there).
PAD_TOKEN = 0


# Forked from the V1 model runner's _reinterpret_uint32_as_int32 helper.
def _reinterpret_uint32_as_int32(
    tensor: torch.Tensor, target_dtype: torch.dtype
) -> torch.Tensor:
    """Reinterpret uint32 argmax bits as int32 without a device cast.

    Return other dtype combinations unchanged. Token IDs fit in int32, so
    viewing the same bits is exact and avoids materializing a value cast.

    Args:
        tensor: Tensor containing sampled token IDs.
        target_dtype: Integer dtype required by the token store.

    Returns:
        The bit-reinterpreted tensor, or the original tensor when no
        reinterpretation is required.
    """
    if tensor.dtype == torch.uint32 and target_dtype == torch.int32:
        return tensor.view(torch.int32)
    return tensor


def _gathered_logits(result, has_aux_hidden_states: bool) -> torch.Tensor:
    """Return the gathered logits of a model call.

    A model with auxiliary hidden-state layers returns ``(sampled, aux,
    gathered_logits)``, other models ``(sampled, gathered_logits)``.

    Raises:
        RuntimeError: If the model returned no logits tensor.
    """
    gathered_logits = result[2] if has_aux_hidden_states else result[1]
    if not torch.is_tensor(gathered_logits):
        raise RuntimeError("V2 gathered logits require the model to return a tensor")
    return gathered_logits


def build_attention_metadata(
    kv_cache_groups: Sequence[KVCacheGroupSpec],
    block_tables: list[torch.Tensor],
    slot_mapping: torch.Tensor,
    max_query_len: int,
    decode_token_threshold: int = 1,
    cached_seq_len: torch.Tensor | None = None,
    kv_segment_size: int = 0,
    slot_mappings: "Sequence[torch.Tensor] | None" = None,
    swa_kv_pos_offsets: "Sequence[torch.Tensor | None] | None" = None,
    recurrent_metadata: "Sequence[dict[str, torch.Tensor] | None] | None" = None,
) -> dict[str, dict]:
    """Build per-layer metadata for attention and recurrent model execution.

    Create one metadata dictionary per KV-cache group and share it by
    reference across every layer in that group. Accept all values explicitly
    so the same builder serves real execution and synthetic warmup. Consume
    block rows that already contain the ``-1`` kernel sentinel.

    Use ``max_query_len`` and ``decode_token_threshold`` to distinguish
    prefill from decode. Include ``cached_seq_len`` and ``kv_segment_size``
    only for segmented prefill.

    Args:
        kv_cache_groups (Sequence[KVCacheGroupSpec]): Cache groups with layer
            names and block sizes.
        block_tables: Per-group ``[rows, width]`` int32 kernel block tables.
        slot_mapping: Padded ``[tokens]`` int64 slot mapping, used for every
            group when ``slot_mappings`` is not given.
        max_query_len: Padded prefill token count or one for decode.
        decode_token_threshold: Query length above which execution is prefill.
        cached_seq_len: Optional ``[[length]]`` int32 cached-prefix tensor.
        kv_segment_size: Positive segment size for segmented prefill, or zero.
        slot_mappings: Optional per-group slot mappings. Required whenever
            groups own distinct block tables (e.g. a sliding-window group next
            to a full-attention group): KV writes must resolve slots through
            their own group's table.
        swa_kv_pos_offsets: Optional per-group ``[rows]`` int32 KV position
            offsets. A non-None entry marks a sliding-window group whose block
            table is window-trimmed; the model subtracts the offset from
            position IDs so the causal mask is computed in the trimmed frame.
        recurrent_metadata: Optional recurrent transition tensors per group.
            Attention groups have ``None`` entries.

    Returns:
        A mapping from layer name to its group's shared metadata dictionary,
        which names the group index in ``kv_group``.
    """
    if recurrent_metadata is not None and len(recurrent_metadata) != len(
        kv_cache_groups
    ):
        raise ValueError(
            f"The recurrent metadata has {len(recurrent_metadata)} entries for "
            f"{len(kv_cache_groups)} cache groups. Pass one entry per cache "
            "group, with None for attention groups."
        )
    metadata: dict[str, dict] = {}
    for group_idx, group in enumerate(kv_cache_groups):
        block_table = block_tables[group_idx]
        group_slot_mapping = (
            slot_mappings[group_idx] if slot_mappings is not None else slot_mapping
        )
        per_layer = {
            "block_table_tensor": block_table,
            "slot_mapping": group_slot_mapping,
            "max_query_len": max_query_len,
            "block_size": group.kv_cache_spec.block_size,
            "max_blocks_per_seq": block_table.shape[1],
            "decode_token_threshold": decode_token_threshold,
            "kv_group": group_idx,
        }
        if swa_kv_pos_offsets is not None:
            offset = swa_kv_pos_offsets[group_idx]
            if offset is not None:
                per_layer["swa_kv_pos_offset"] = offset
        if kv_segment_size:
            per_layer["cached_seq_len"] = cached_seq_len
            per_layer["kv_segment_size"] = kv_segment_size
        if recurrent_metadata is not None:
            transition_metadata = recurrent_metadata[group_idx]
            if transition_metadata is not None:
                per_layer.update(transition_metadata)
                per_layer["recurrent_cache_mode"] = group.kv_cache_spec.mamba_cache_mode
                per_layer["recurrent_num_speculative_blocks"] = (
                    group.kv_cache_spec.num_speculative_blocks
                )
        for layer_name in group.layer_names:
            metadata[layer_name] = (
                per_layer  # one dict aliased across the group's layers
            )
    return metadata


def _compute_next_device_state(
    token_ids: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    total_len: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    prefill_len: torch.Tensor,
    slot_active_row: torch.Tensor,
    query_len_by_slot: torch.Tensor,
    row_to_slot: torch.Tensor,
    sampled_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance the state of the slots named by ``row_to_slot`` in place.

    Gather each output row's slot state and advance its computed count by the
    slot's scheduled token count. Commit the sampled token to history only for
    active slots in decode or on their final prefill chunk whose token store
    has capacity. The scheduler normally stops full sequences; the capacity
    guard prevents a late dispatch from overwriting the final stored token.

    Write every result with ``index_put_`` at ``row_to_slot`` only, so a slot
    that no output row names is not written by the graph. A padded row names
    the inactive sink slot and writes the sink's own values back to it.

    Args:
        token_ids: ``[num_state_rows, max_model_len]`` token history.
        num_computed_tokens: ``[num_state_rows]`` computed-token counts.
        total_len: ``[num_state_rows]`` stored token lengths.
        last_sampled_tokens: ``[num_state_rows, 1]`` sampled-token store.
        prefill_len: ``[num_state_rows]`` prefill completion lengths.
        slot_active_row: ``[num_state_rows]`` output row per active slot, or
            ``-1``.
        query_len_by_slot: ``[num_state_rows]`` scheduled token count by slot,
            zero for inactive slots.
        row_to_slot: ``[R]`` int64 slot of each output row.
        sampled_tokens: ``[R]`` sampled tokens in output-row order.

    Returns:
        The token history, computed counts, total lengths, and sampled-token
        store, each updated in place.
    """
    max_model_len = token_ids.shape[1]

    num_computed = num_computed_tokens[row_to_slot]
    stored = total_len[row_to_slot]
    prefill = prefill_len[row_to_slot]
    active = slot_active_row[row_to_slot] >= 0
    new_num_computed = num_computed + query_len_by_slot[row_to_slot].to(
        num_computed.dtype
    )
    already_decode = num_computed >= prefill
    in_bounds = stored < max_model_len
    commit = active & (already_decode | (new_num_computed == prefill)) & in_bounds

    token = sampled_tokens.reshape(-1).to(token_ids.dtype)
    append_col = torch.clamp(stored.to(torch.int64), max=max_model_len - 1)
    old_token_at_append = token_ids[row_to_slot, append_col]
    token_ids.index_put_(
        (row_to_slot, append_col), torch.where(commit, token, old_token_at_append)
    )
    num_computed_tokens.index_put_((row_to_slot,), new_num_computed)
    total_len.index_put_((row_to_slot,), stored + commit.to(stored.dtype))
    first_col = torch.zeros_like(row_to_slot)
    old_last_sampled = last_sampled_tokens[row_to_slot, first_col]
    last_sampled_tokens.index_put_(
        (row_to_slot, first_col),
        torch.where(commit, token.to(last_sampled_tokens.dtype), old_last_sampled),
    )

    return token_ids, num_computed_tokens, total_len, last_sampled_tokens


def _kv_cache_owner_modules(model) -> list:
    """Return the modules that hold the KV caches bound by ``bind_kv_cache``."""
    return [
        m for m in model.modules() if hasattr(m, "k_cache") and hasattr(m, "v_cache")
    ]


def _touch_kv_cache_owners(owners) -> None:
    """Make the KV caches the first graph inputs of the traced forward.

    Mutated inputs are returned in input order and neuronx-cc schedules
    outputs in that order, so the KV writes come before the token_store
    write. Call this before the forward reads any other tensor. It is
    evaluated at trace time and adds no op to the graph.
    """
    for owner in owners:
        for cache in (owner.k_cache, owner.v_cache):
            if cache is not None:
                torch._check(cache.dim() > 0)


def _prefill_input_ids(
    token_store: torch.Tensor,
    linear_idx: torch.Tensor,
    input_valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Gather each scored prefill token from its slot row of the token history.

    Args:
        token_store: ``[num_state_rows, max_model_len]`` token history.
        linear_idx: ``[T]`` flat index into the token history.
        input_valid_mask: ``[T]`` mask of the real tokens.

    Returns:
        ``[T]`` input IDs, with ``PAD_TOKEN`` at the padded positions.
    """
    gathered = torch.index_select(token_store.reshape(-1), 0, linear_idx)
    return torch.where(input_valid_mask, gathered, torch.full_like(gathered, PAD_TOKEN))


def _prompt_embeds_kwargs(
    inputs_embeds: torch.Tensor | None, is_token_ids: torch.Tensor | None
) -> dict:
    """Return the prompt-embedding model arguments, or none when not supplied."""
    if inputs_embeds is None:
        return {}
    return {"inputs_embeds": inputs_embeds, "is_token_ids": is_token_ids}


class NeuronForwardAdapter(torch.nn.Module):
    """Wrap an unchanged model with the runner's compiled forward contract.

    Use an ``nn.Module`` so ``torch.compile`` traces the explicit tensor ABI in
    :meth:`forward`. Retain the wrapped model as an unmodified submodule.
    """

    def __init__(
        self,
        model,
        emit_gathered_logits: bool = False,
        emit_aux_hidden_states: bool = False,
        split_sampling: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.split_sampling = split_sampling
        self.emit_gathered_logits = emit_gathered_logits
        # With auxiliary hidden-state layers set (EAGLE3 targets), the model
        # returns (sampled, aux_hidden_states, gathered_logits).
        self.emit_aux_hidden_states = emit_aux_hidden_states
        self._kv_cache_owners = _kv_cache_owner_modules(model)
        self._recurrent_cache_owners = [
            module for module in model.modules() if hasattr(module, "state_cache_bases")
        ]
        # Keep cache view dtypes in the guard tree. A compile region can use
        # the dtype after the outer graph trace.
        self._recurrent_cache_owner_dtypes = tuple(
            (owner, name, dtype)
            for owner in self._recurrent_cache_owners
            for name in ("dtype", "state_dtype")
            if isinstance(dtype := getattr(owner, name, None), torch.dtype)
        )

    def _touch_kv_caches(self) -> None:
        """Make all cache carriers the first graph inputs."""
        _touch_kv_cache_owners(self._kv_cache_owners)
        for owner in self._recurrent_cache_owners:
            for carrier in owner.state_cache_bases:
                torch._check(carrier.dim() > 0)
        for owner, name, expected_dtype in self._recurrent_cache_owner_dtypes:
            torch._check(getattr(owner, name) == expected_dtype)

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
        logit_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        rotary_position_ids: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        jump_forward_tokens: torch.Tensor | None = None,
        jump_forward_num_tokens: torch.Tensor | None = None,
        adapter_ids: torch.Tensor | None = None,
    ):
        """Execute one model step and commit state inside the graph.

        * Builds prefill inputs from `linear_idx`.
        * Builds initial decode inputs from token history.
        * Builds subsequent decode inputs from the sampled-token store.
        * Selects sampling parameters by stable slot.
        * Runs the model. The model applies ``logit_mask`` before it samples.
        * Updates the state rows of this step's output rows in place.

        With split sampling, the graph ends at the logits, and
        ``NeuronSplitSamplerAdapter`` samples and commits.

        Return sampled tokens, four updated state tensors, and a non-aliased
        ``[num_state_rows, 1]`` clone of the sampled-token store. The
        speculative verify graph reads that clone as its next-token input.
        When gathered logits are enabled, append them last, so the earlier
        output positions do not move.

        A decode call with ``jump_forward_tokens`` runs the jump-forward
        graph (see :mod:`~.v2.jump_forward`): each row feeds its carried token
        and its forced tokens, samples once after them, and commits the forced
        tokens and the sampled token. The first output is then the ``[R, W]``
        emitted tokens instead of the ``[R]`` sampled tokens.

        Args:
            positions: Padded token positions for prefill or decode.
            attn_metadata (dict[str, dict]): Per-layer attention metadata.
            sampling_positions: Hidden-state rows to sample.
            row_to_slot: Mapping from sampled output rows to stable slots.
                A padded row names the sink slot.
            input_valid_mask: Validity mask for input tokens or rows.
            slot_active_row: Mapping from stable slots to output rows.
            query_len_by_slot: Scheduled token count for each stable slot.
            prefill_len: Prefill completion length for each stable slot.
            token_store: Persistent token-history tensor.
            num_computed_tokens: Device-authoritative computed-token counts.
            total_len: Device-authoritative token-history lengths.
            last_sampled_tokens: Persistent sampled-token store.
            sampling_params: Per-slot sampling parameters.
            rank: Tensor-parallel rank tensor passed to the model.
            next_token_by_slot: Non-aliased sampled-token output from the
                previous step. The plain decode does not read it; it stays in
                the signature the speculative verify adapter shares.
            linear_idx: Optional flat prefill gather index. Omit for decode.
            logit_mask: Optional ``[R, V]`` bool structured-output mask in
                output-row order. ``V`` is the vocabulary width of the local
                LM-head shard. ``True`` allows a token. Omit when structured
                outputs are disabled.
            inputs_embeds: Optional ``[T, H]`` prompt embeddings for a
                prefill graph of a server with prompt embeddings enabled.
            is_token_ids: Optional ``[T]`` bool mask that goes with
                ``inputs_embeds``. True keeps the token embedding.
            rotary_position_ids: Optional ``[3, T]`` int64 M-RoPE positions
                for a model that uses M-RoPE.
            encoder_embedding_buffer: Optional on-device encoder cache buffer
                for a multimodal prefill.
            encoder_slot_mapping: Optional ``[T]`` int32 encoder-cache slot
                that each token reads on a multimodal prefill.
            jump_forward_tokens: Optional ``[R, W - 1]`` int32 forced tokens
                of each row of a jump-forward decode step. Omit for every
                other step.
            jump_forward_num_tokens: ``[R]`` int32 forced-token count of each
                row. Required with ``jump_forward_tokens``.
            adapter_ids: Optional ``[T]`` int64 LoRA slot of each token. Omit
                when LoRA is not enabled.

        Returns:
            Sampled tokens, updated state tensors, and the non-aliased
            next-token output. Append the ``[T, 3H]`` auxiliary hidden states
            when they are enabled, then the gathered logits when they are
            enabled. The gathered logits are always the last output. With
            split sampling: the logits of this step for the sampler graph, and
            the full-vocab logits of each row when the gathered logits are
            enabled (None otherwise).

        Raises:
            AssertionError: If the sampled-token store dtype does not match the
                token history dtype.
            RuntimeError: If debug mode does not receive tensor logits.
        """
        self._touch_kv_caches()

        # --- prologue: build input_ids on device (never read on host) ---
        if linear_idx is not None:
            # PREFILL: gather each scored token from its request's stable-slot row in the flattened store.
            input_ids = _prefill_input_ids(token_store, linear_idx, input_valid_mask)
        else:
            # DECODE: a DI bootstrap slot must consume its first uncached
            # history token. Other slots consume their last sampled token from
            # the store the previous graph updated in place. The store keeps
            # one device address across steps, which a freshly allocated
            # output would not. Select the history token by its computed count.
            assert last_sampled_tokens.dtype == token_store.dtype, (
                "sampled-token store must match token_store dtype before "
                f"bootstrap selection; got {last_sampled_tokens.dtype} and "
                f"{token_store.dtype}"
            )
            bootstrap_slot = (slot_active_row >= 0) & (
                num_computed_tokens < prefill_len
            )
            bootstrap_col = torch.clamp(
                num_computed_tokens.to(torch.int64),
                max=token_store.shape[1] - 1,
            )
            bootstrap_token_by_slot = torch.gather(
                token_store,
                dim=1,
                index=bootstrap_col.unsqueeze(1),
            )
            decode_token_by_slot = torch.where(
                bootstrap_slot.unsqueeze(1),
                bootstrap_token_by_slot,
                last_sampled_tokens,
            )
            placeholder = torch.full_like(
                row_to_slot, PAD_TOKEN, dtype=token_store.dtype
            )
            input_ids = build_decode_input_ids_from_store(
                placeholder, row_to_slot, decode_token_by_slot
            )
            if jump_forward_tokens is not None:
                # Each row feeds its carried token and then its forced tokens.
                input_ids, jump_forward_num_tokens = jump_forward_input_ids(
                    input_ids,
                    jump_forward_tokens,
                    jump_forward_num_tokens,
                    input_valid_mask,
                    PAD_TOKEN,
                )
            else:
                input_ids = torch.where(
                    input_valid_mask, input_ids, torch.full_like(input_ids, PAD_TOKEN)
                )

        if self.split_sampling:
            # The sampler graph selects the params. None also skips their
            # lm_head DP all-gather.
            selected_sampling_params = None
        else:
            # Padded rows select the sink slot's parameters; their samples are
            # never committed.
            selected_sampling_params = torch.index_select(
                sampling_params, 0, row_to_slot
            )

        # Pass the prompt-embedding operands only when the runner supplies
        # them, so a server without prompt embeddings keeps its exact call.
        prompt_embeds_kwargs = _prompt_embeds_kwargs(inputs_embeds, is_token_ids)
        # Pass a multimodal operand only when the runner supplies it. A text
        # model keeps its exact call, so its graph does not change.
        multimodal_kwargs = {
            name: value
            for name, value in (
                ("rotary_position_ids", rotary_position_ids),
                ("encoder_embedding_buffer", encoder_embedding_buffer),
                ("encoder_slot_mapping", encoder_slot_mapping),
            )
            if value is not None
        }
        # Pass the LoRA slot ids only with LoRA. A model without LoRA keeps
        # its exact call, and some models do not accept the argument.
        lora_kwargs = {} if adapter_ids is None else {"adapter_ids": adapter_ids}

        # --- call the UNCHANGED model by keyword (args[0..1] are inputs_embeds/is_token_ids) ---
        # Call the model's bound forward instead of the module, so Dynamo does
        # not record the wrapped model in nn_module_stack. Op scopes then start
        # at the model's children, exactly as when the model is the compiled
        # root, and the compiler partitions the graph the same way. Skipping
        # nn.Module.__call__ also skips module hooks; the V2 runner registers
        # none on the model. Going through type(self.model) instead adds a
        # CLASS_MATCH guard that caching precompile cannot serialize, and the
        # compile then fails.
        result = self.model.forward(
            input_ids=input_ids,
            positions=positions,
            attn_metadata=attn_metadata,
            sampling_positions=sampling_positions,
            sampling_params=selected_sampling_params,
            logit_mask=logit_mask,
            rank=rank,
            **prompt_embeds_kwargs,
            **multimodal_kwargs,
            **lora_kwargs,
        )
        if self.split_sampling:
            # The model gives the gathered logits only when the server needs them.
            logits, gathered_logits = result
            return logits, gathered_logits
        sampled_raw = result[0]
        sampled = _reinterpret_uint32_as_int32(sampled_raw, token_store.dtype)

        # --- epilogue: update this step's slot rows in place (aliased outputs) ---
        if jump_forward_tokens is not None and linear_idx is None:
            # A row emits its forced tokens and then its sampled token. A row
            # in decode advances by that count, which equals its scheduled
            # token count, and a DI bootstrap row (no forced tokens) commits
            # as in the plain decode graph.
            sampled, num_emitted = jump_forward_output_tokens(
                jump_forward_tokens, sampled, jump_forward_num_tokens
            )
            bundle = commit_accepted_tokens(
                token_ids=token_store,
                num_computed_tokens=num_computed_tokens,
                total_len=total_len,
                last_sampled_tokens=last_sampled_tokens,
                prefill_len=prefill_len,
                slot_active_row=slot_active_row,
                query_len_by_slot=query_len_by_slot,
                row_to_slot=row_to_slot,
                output_tokens=sampled,
                num_emitted=num_emitted,
            )
        else:
            bundle = _compute_next_device_state(
                token_ids=token_store,
                num_computed_tokens=num_computed_tokens,
                total_len=total_len,
                last_sampled_tokens=last_sampled_tokens,
                prefill_len=prefill_len,
                slot_active_row=slot_active_row,
                query_len_by_slot=query_len_by_slot,
                row_to_slot=row_to_slot,
                sampled_tokens=sampled,
            )
        # Return a non-aliased clone of the store for the speculative verify
        # graph, which reads it as its next-token input.
        next_token_out = bundle[3].clone()
        outputs: tuple = (sampled, bundle, next_token_out)
        if self.emit_aux_hidden_states:
            outputs = outputs + (result[1],)
        if self.emit_gathered_logits:
            outputs = outputs + (_gathered_logits(result, self.emit_aux_hidden_states),)
        return outputs


def _select_slot_rows(values: torch.Tensor, row_to_slot: torch.Tensor) -> torch.Tensor:
    """Return ``values[row_to_slot]`` as a one-hot matmul.

    An index_select of the sampling params next to the GpSIMD top-k hung Trn3.
    The product is exact because every row of the table is finite (see
    ``_sampling_row``).
    """
    slots = torch.arange(values.shape[0], device=row_to_slot.device)
    one_hot = (row_to_slot[:, None] == slots[None, :]).to(values.dtype)
    return one_hot @ values


class NeuronSplitSamplerAdapter(torch.nn.Module):
    """Sampler graph of split sampling.

    Apply the grammar bitmask to this rank's logits and sample with the model's
    ``split_sample``. Then commit the tokens like the ``NeuronForwardAdapter``
    epilogue.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        logits: torch.Tensor,
        token_bitmask: torch.Tensor,
        sampling_params: torch.Tensor,
        row_to_slot: torch.Tensor,
        slot_active_row: torch.Tensor,
        query_len_by_slot: torch.Tensor,
        prefill_len: torch.Tensor,
        token_store: torch.Tensor,
        num_computed_tokens: torch.Tensor,
        total_len: torch.Tensor,
        last_sampled_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Sample the step and commit its tokens.

        Pass the step operands of the forward graph that produced ``logits``.

        Args:
            logits: ``[R, W]`` logits of this rank from the forward graph.
            token_bitmask: ``[R, ceil(W / 8)]`` uint8 packed grammar bitmask of
                the ``W`` logits columns, in output-row order
                (``build_token_bitmask``).
            sampling_params: ``[num_state_rows, 3]`` sampling params by slot.
            row_to_slot: ``[R]`` slot of each output row of the step.
            slot_active_row: ``[num_state_rows]`` output row of each active slot, or -1.
            query_len_by_slot: ``[num_state_rows]`` scheduled tokens by slot.
            prefill_len: ``[num_state_rows]`` prefill length by slot.
            token_store: ``[num_state_rows, max_model_len]`` token history.
            num_computed_tokens: ``[num_state_rows]`` computed-token counts.
            total_len: ``[num_state_rows]`` stored token lengths.
            last_sampled_tokens: ``[num_state_rows, 1]`` sampled-token store.

        Returns:
            The ``[R]`` sampled tokens and the updated state tensors.

        Example:
            >>> tokens, bundle = adapter(logits, token_bitmask, *operands)  # doctest: +SKIP
        """
        sampled = self.model.split_sample(
            logits, _select_slot_rows(sampling_params, row_to_slot), token_bitmask
        )
        sampled = _reinterpret_uint32_as_int32(sampled, token_store.dtype)
        bundle = _compute_next_device_state(
            token_ids=token_store,
            num_computed_tokens=num_computed_tokens,
            total_len=total_len,
            last_sampled_tokens=last_sampled_tokens,
            prefill_len=prefill_len,
            slot_active_row=slot_active_row,
            query_len_by_slot=query_len_by_slot,
            row_to_slot=row_to_slot,
            sampled_tokens=sampled,
        )
        return sampled, bundle


class NeuronPoolingForwardAdapter(torch.nn.Module):
    """Wrap a pooling model with the runner's compiled prefill contract.

    A pooling model runs prefill graphs only. Build ``input_ids`` from the
    token history in the graph, run the model, and return its ``[T, H]``
    hidden states. The runner reads them back and runs the pooler on the
    host, as Model Runner V1 does. The graph commits no request state,
    because the runner builds every prefill operand from host counts.
    """

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model
        self._kv_cache_owners = _kv_cache_owner_modules(model)

    def forward(
        self,
        positions: torch.Tensor,
        attn_metadata,
        input_valid_mask: torch.Tensor,
        token_store: torch.Tensor,
        rank: torch.Tensor,
        linear_idx: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one pooling prefill step.

        Args:
            positions: ``[T]`` padded token positions.
            attn_metadata (dict[str, dict]): Per-layer attention metadata.
            input_valid_mask: ``[T]`` mask of the real tokens.
            token_store: Persistent token-history tensor.
            rank: Tensor-parallel rank tensor passed to the model.
            linear_idx: ``[T]`` flat prefill gather index.
            inputs_embeds: Optional ``[T, H]`` prompt embeddings.
            is_token_ids: Optional ``[T]`` bool mask that goes with
                ``inputs_embeds``.

        Returns:
            The ``[T, H]`` hidden states of the model.
        """
        _touch_kv_cache_owners(self._kv_cache_owners)
        input_ids = _prefill_input_ids(token_store, linear_idx, input_valid_mask)
        return self.model(
            input_ids=input_ids,
            positions=positions,
            attn_metadata=attn_metadata,
            rank=rank,
            **_prompt_embeds_kwargs(inputs_embeds, is_token_ids),
        )
