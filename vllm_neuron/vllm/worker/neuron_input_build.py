# SPDX-License-Identifier: Apache-2.0
"""Build device inputs for the standalone Neuron model runner.

Prepare flat token positions and request indices, batch-ordered block rows,
and slot mappings from :class:`NeuronRequestState`. Perform only host-side
NumPy and integer bookkeeping so input preparation does not read device state
or serialize the asynchronous pipeline. Build decode ``input_ids`` inside the
compiled graph from the per-slot sampled-token store.

Apply the block-table sentinel by position at and beyond each row's valid
block count. Do not replace zero-valued block IDs, because block ID zero is
valid inside the used prefix.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm_neuron.utils.hardware_config import get_logical_nc_config

from .neuron_request_state import block_row_width
from .neuron_slot_mapping import compute_slot_mapping_cpu

if TYPE_CHECKING:
    from .neuron_request_state import NeuronRequestState

# These write-padding and read-sentinel values are fixed Neuron kernel
# contracts. Keeping them local avoids a dependency on the V1 runner.
NULL_BLOCK_ID = 0
PAD_SLOT_ID = -1

__all__ = [
    "NULL_BLOCK_ID",
    "PAD_SLOT_ID",
    "NeuronModelInput",
    "build_flat_positions",
    "build_prefill_linear_idx",
    "gather_block_rows_raw",
    "build_kernel_block_rows",
    "SWA_ATTENTION_PMAX",
    "compute_swa_num_blocks",
    "build_swa_kernel_block_rows",
    "build_slot_mapping",
    "build_token_bitmask",
    "build_logit_mask",
    "build_lora_adapter_ids",
    "compute_slot_mapping_cpu",
]


@dataclass(frozen=True, slots=True)
class NeuronModelInput:
    """Store fixed-shape operands and host metadata for one runner step.

    Use one sampled row for prefill and the padded decode row count for decode.
    Permit index values to vary between steps while retaining graph-stable
    tensor shapes.
    """

    # Common to prefill and decode.
    positions: torch.Tensor  # [P] prefill / [B] decode, int32
    block_tables: list[torch.Tensor]  # Per group [1|B, width], int32
    slot_mapping: torch.Tensor  # [P] / [B], int64
    sampling_positions: torch.Tensor  # [R] hidden-state row, int64
    row_to_slot: torch.Tensor  # [R] output row -> stable slot or sink slot, int64
    input_valid_mask: torch.Tensor  # [P] / [B], bool
    slot_active_row: torch.Tensor  # [num_state_rows] slot -> output row, int32
    query_len_by_slot: torch.Tensor  # [num_state_rows], int32
    prefill_len: torch.Tensor  # [num_state_rows], int32

    # Host bookkeeping.
    idx_mapping_np: np.ndarray  # [num_active] output row -> stable slot
    sample_position_ids: tuple[int, ...]  # Absolute position per sampled row
    is_prefill: bool
    num_active: int
    padded_num_tokens: int
    padded_num_reqs: int
    padded_sample_rows: int
    valid_rows: tuple[bool, ...]  # [R], trims padding/non-final prefill
    cached_seq_len: int
    kv_segment_size: int

    # Prefill-only; None for decode.
    linear_idx: torch.Tensor | None

    # Per-group KV-write slot mappings ([P]/[B] int64 each, one per KV cache
    # group). Each group owns its block table, so writes must resolve slots
    # through their own group's rows. None means single-group legacy input
    # (fall back to ``slot_mapping`` for every group).
    slot_mappings: tuple[torch.Tensor, ...] | None = None
    # Per-group per-row KV position offsets for sliding-window groups on
    # decode ([B] int32); None entries for full-attention groups and prefill.
    swa_kv_pos_offsets: tuple[torch.Tensor | None, ...] | None = None
    # Speculative-decoding verify step only (None otherwise): [R] int32 real
    # drafts per row, and one [R, W] int32 zero-padded block-row tensor per
    # cache group. Recurrent groups have None because their transitions do not
    # use attention KV-write slots.
    spec_num_draft: torch.Tensor | None = None
    spec_block_rows_raw: tuple[torch.Tensor | None, ...] | None = None
    # Tokens per row of a verify step: K + 1, or 1 for a step without drafts
    # near max_model_len. Zero otherwise.
    spec_width: int = 0
    # Jump-forward decode step only (zero / None / empty otherwise): tokens per
    # row W = 1 + max_jump_forward_tokens, the [R, W - 1] int32 forced tokens
    # and the [R] int32 forced-token count of each row, and the host count of
    # each active row.
    jf_width: int = 0
    jump_forward_tokens: torch.Tensor | None = None
    jump_forward_num_tokens: torch.Tensor | None = None
    jump_forward_widths: tuple[int, ...] = ()
    # Per-group recurrent metadata that is ready for device upload.
    # Attention groups have None entries. Warmup and runtime use the same ABI.
    recurrent_metadata: tuple[dict[str, torch.Tensor] | None, ...] | None = None
    # Structured-output mask: [R, V] bool in output-row order, where V is the
    # vocabulary width of the local LM-head shard. None when the server does
    # not enable structured outputs.
    logit_mask: torch.Tensor | None = None
    # Structured-output mask of a GK decode step under LM-head data parallelism:
    # the host [lm_head_dp_size * R, V] bool send buffer of the mask exchange,
    # peer by peer (see v2/stateless_decode.py). None otherwise.
    logit_mask_send: np.ndarray | None = None
    # Prefill of a server with prompt embeddings enabled (None otherwise):
    # [P, H] prompt embeddings and the [P] bool mask, True at a position that
    # keeps its token embedding.
    inputs_embeds: torch.Tensor | None = None
    is_token_ids: torch.Tensor | None = None
    # Multimodal operands. None for a text model.
    # [3, P] / [3, B] int64 M-RoPE positions, for a model that uses M-RoPE.
    rotary_position_ids: torch.Tensor | None = None
    # Prefill only: the on-device encoder cache buffer and the [P] int32
    # cache slot of each token (num_blocks * block_size at a text token).
    encoder_embedding_buffer: torch.Tensor | None = None
    encoder_slot_mapping: torch.Tensor | None = None
    # Multi-LoRA: [P] / [B] int64 LoRA slot of each token. Slot 0 is the base
    # model. None when LoRA is not enabled.
    adapter_ids: torch.Tensor | None = None


def build_flat_positions(
    num_computed_tokens: np.ndarray, query_lens: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build flat token positions and request indices in scheduler order.

    Emit each row's positions from its computed-token count through the end of
    its current query. This covers single-token decode, prefix-cache offsets,
    and chunked prefill windows. Concatenate all rows in scheduler order.

    Args:
        num_computed_tokens: ``[num_reqs]`` computed counts in scheduler order.
        query_lens: ``[num_reqs]`` positive query lengths in scheduler order.

    Returns:
        Two ``[sum(query_lens)]`` int64 arrays containing positions and row
        indices.

    Raises:
        AssertionError: If input shapes differ or a query length is not
            positive.
    """
    num_computed_tokens = np.asarray(num_computed_tokens, dtype=np.int64)
    query_lens = np.asarray(query_lens, dtype=np.int64)
    assert num_computed_tokens.shape == query_lens.shape, (
        f"num_computed {num_computed_tokens.shape} != query_lens {query_lens.shape}"
    )
    assert (query_lens >= 1).all(), (
        f"query_lens must be >= 1, got {query_lens.tolist()}"
    )

    # per-token row index: [0]*q0 + [1]*q1 + ... ; positions = base[row] + within-row offset.
    req_indices = np.repeat(np.arange(query_lens.shape[0], dtype=np.int64), query_lens)
    # within-row offset 0..q-1 for each row, via arange minus the row's start in the flat layout.
    starts = np.cumsum(query_lens) - query_lens  # flat start index of each row
    within = np.arange(req_indices.shape[0], dtype=np.int64) - starts[req_indices]
    positions = num_computed_tokens[req_indices] + within
    return positions, req_indices


def build_prefill_linear_idx(
    idx_mapping_np: np.ndarray,
    num_computed_tokens: np.ndarray,
    query_lens: np.ndarray,
    max_model_len: int,
    padded_tokens: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the padded prefill gather indices and validity mask.

    Address each token as ``slot * max_model_len + position`` in the flattened
    stable-slot token store. Build indices on the host for fresh prefill,
    prefix-cache offsets, and chunked prefill windows.

    Give padded tokens the in-bounds index zero and a false validity flag.
    Keep the array shape fixed while allowing index values to vary by step.

    Args:
        idx_mapping_np: ``[num_reqs]`` stable slots in scheduler order.
        num_computed_tokens: ``[num_reqs]`` prefill window start positions.
        query_lens: ``[num_reqs]`` prefill window lengths.
        max_model_len: Token-buffer row width.
        padded_tokens: Fixed flat token capacity.

    Returns:
        An int64 ``[padded_tokens]`` gather index and a Boolean
        ``[padded_tokens]`` validity mask.

    Raises:
        AssertionError: If scored tokens exceed the padded capacity or a valid
            position exceeds the model length.
    """
    idx_mapping_np = np.asarray(idx_mapping_np, dtype=np.int64)
    positions, req_indices = build_flat_positions(num_computed_tokens, query_lens)
    total = positions.shape[0]
    assert total <= padded_tokens, (
        f"scored tokens {total} > padded_tokens {padded_tokens}"
    )
    assert total == 0 or positions.max() < max_model_len, (
        f"position >= max_model_len ({max_model_len})"
    )
    linear_idx = np.zeros(padded_tokens, dtype=np.int64)  # in-bounds padding (0)
    valid = np.zeros(padded_tokens, dtype=bool)
    linear_idx[:total] = idx_mapping_np[req_indices] * max_model_len + positions
    valid[:total] = True
    return linear_idx, valid


def gather_block_rows_raw(
    state: NeuronRequestState,
    group: int,
    idx_mapping_np: np.ndarray,
    padded_num_reqs: int,
) -> np.ndarray:
    """Gather one KV group's block rows into a zero-padded host array.

    Preserve scheduler row order and fill unused columns and rows with
    ``NULL_BLOCK_ID``. The slot-mapping helper reads only the valid prefix.
    Apply the kernel's ``-1`` sentinel separately.

    Args:
        state: State that owns the block table.
        group: KV-cache group index.
        idx_mapping_np: ``[num_active]`` stable slots in scheduler order.
        padded_num_reqs: Compiled batch width.

    Returns:
        A zero-padded int32 array with shape
        ``[padded_num_reqs, block_row_width]``.

    Raises:
        AssertionError: If active rows exceed the padded batch width.
    """
    table = state.block_table(group)  # [max_num_reqs, width] int32
    width = table.shape[1]
    out = np.zeros((padded_num_reqs, width), dtype=np.int32)
    num_active = idx_mapping_np.shape[0]
    assert num_active <= padded_num_reqs, (
        f"num_active {num_active} > padded_num_reqs {padded_num_reqs}"
    )
    # Copy only each source row's valid prefix so a shorter row cannot expose the slot's stale tail.
    for row in range(num_active):
        slot = int(idx_mapping_np[row])
        n = state.num_blocks(group, slot)
        if n:
            out[row, :n] = table[slot, :n]
    return out


def build_kernel_block_rows(
    state: NeuronRequestState,
    group: int,
    idx_mapping_np: np.ndarray,
    padded_num_reqs: int,
    *,
    width: int | None = None,
    output_device: torch.device | None = None,
) -> torch.Tensor:
    """Build batch-ordered attention-kernel block rows.

    Set every column at or beyond a row's valid block count to
    ``PAD_SLOT_ID`` so the kernel skips inactive slots. Preserve block ID zero
    inside valid prefixes. Fill all padded rows with the sentinel.

    A ``width`` narrower than the state table keeps only each row's first
    ``width`` blocks. The caller must size it to cover every position the step
    attends to; the dropped columns can then only hold positions past the
    current one. KV writes must not use these rows, because they address the
    full table.

    Args:
        state: State that owns the block table.
        group: KV-cache group index.
        idx_mapping_np: ``[num_active]`` stable slots in scheduler order.
        padded_num_reqs: Compiled batch width.
        width: Number of block columns to emit. Defaults to the state table
            width and is clipped to it.
        output_device: Device for the returned tensor. Defaults to
            ``state.device``.

    Returns:
        An int32 tensor on the selected device with shape
        ``[padded_num_reqs, width]``.

    Raises:
        AssertionError: If active rows exceed the padded batch width.
    """
    table = state.block_table(group)
    width = table.shape[1] if width is None else min(width, table.shape[1])
    out = np.full((padded_num_reqs, width), PAD_SLOT_ID, dtype=np.int32)
    num_active = idx_mapping_np.shape[0]
    assert num_active <= padded_num_reqs, (
        f"num_active {num_active} > padded_num_reqs {padded_num_reqs}"
    )
    for row in range(num_active):
        slot = int(idx_mapping_np[row])
        n = min(state.num_blocks(group, slot), width)
        if n:
            out[row, :n] = table[
                slot, :n
            ]  # valid prefix copied verbatim; a within-count column survives
            # the positional -1 mask (block 0 is upstream's reserved null block, never a real alloc)
    return torch.from_numpy(out).to(
        state.device if output_device is None else output_device
    )


def build_slot_mapping(
    block_rows_raw: np.ndarray,
    positions: np.ndarray,
    req_indices: np.ndarray,
    block_size: int,
    *,
    cp_world_size: int = 1,
    cp_rank: int = 0,
) -> np.ndarray:
    """Build a flat token-to-KV-slot mapping on the host.

    Consume zero-padded raw block rows and index only their valid regions. Do
    not apply the attention kernel's ``-1`` sentinel. With decode-context
    parallelism the KV cache is interleaved in runs of ``block_size`` tokens,
    the only granularity the Neuron DCP kernels and the KV connector read, and
    the tokens of the other ranks are written to the null block.

    Args:
        block_rows_raw: ``[num_reqs, width]`` batch-ordered int32 rows.
        positions: ``[num_tokens]`` absolute token positions.
        req_indices: ``[num_tokens]`` batch-row indices.
        block_size: Number of token slots in each KV block.
        cp_world_size: Decode-context-parallel degree.
        cp_rank: This rank's index in the decode-context-parallel group.

    Returns:
        An int64 ``[num_tokens]`` slot mapping.
    """
    slot_mapping = np.zeros(positions.shape[0], dtype=np.int64)
    compute_slot_mapping_cpu(
        np.ascontiguousarray(block_rows_raw),
        slot_mapping,
        np.asarray(positions, dtype=np.int64),
        np.asarray(req_indices, dtype=np.int64),
        block_size,
        cp_world_size=cp_world_size,
        cp_rank=cp_rank,
        cp_kv_cache_interleave_size=block_size,
    )
    return slot_mapping


# NKI attention kernel tile constraint: SBUF partition count. Trimmed
# sliding-window block counts must produce a context length divisible by this
# value, or the decode kernel's tiling rejects the shape. Same constant as the
# V1 runner's ``_compute_swa_num_blocks`` and ``bucket_utils``.
SWA_ATTENTION_PMAX = 128


def compute_swa_num_blocks(
    sliding_window: int,
    block_size: int,
    max_model_len: int,
    *,
    num_decode_rows: int,
    dcp_size: int = 1,
    fp8_packed: bool = False,
    num_spec_tokens: int = 0,
) -> int:
    """Number of KV blocks for a sliding-window decode group's block table.

    Single source of truth for the sliding-window block-table width: warmup
    (compile) and runtime must call this with the same arguments and agree,
    or the compiled graph shape and the runtime shape diverge.

    Sizing: the window needs ``sliding_window // block_size + 1`` blocks,
    padded up to the attention kernel's partition-tile divisibility, then
    raised to the LNC floor where it applies, then clipped to the
    request-state block-row width (``block_row_width``), because the block
    table is only allocated that wide. The row width is tile-aligned, so the
    clip keeps the width a ``P_MAX`` multiple. The clip binds when
    ``sliding_window >= max_model_len`` (small / smoke configs); in that regime
    trimming is a no-op and the full row width is the only storage-backed
    choice. Mirrors the V1 runner's ``_compute_swa_num_blocks``, except that
    V1 clips to the unaligned full-context block count.

    The LNC floor raises the width to ``2 * lnc * P_MAX`` tokens. It applies
    when the decode row bucket does not batch-shard across the logical cores
    (``num_decode_rows % lnc != 0``), for every KV dtype, the same as the V1
    runner: the attention kernel then shards s_prior across the cores, and
    the wider s_prior keeps the kernel's resized block length at 2. It also
    applies to every row bucket for the packed FP8 layout, and there the width
    is rounded up to a multiple of the floor: the kernel resizes the block
    length to ``gcd(block_size, s_prior / (lnc * P_MAX))``, and packed FP8
    needs 2 or more. A floor wider than the block rows is skipped, because the
    clipped width would not be a multiple of the sharded tile.

    With speculative decoding a row has ``K + 1`` tokens, which the attention
    kernel places in the last ``K + 1`` positions of the window, and the
    device count can be up to ``K`` below the host count. The rows start at
    the block of position ``host count - K - W + 1`` (see
    :func:`build_swa_kernel_block_rows`), so the table needs ``W + 2K +
    block_size - 1`` positions.

    Args:
        sliding_window: Window size in tokens for the group's layers.
        block_size: Number of token slots per KV block.
        max_model_len: Maximum model sequence length.
        num_decode_rows: Decode row bucket the width is built for.
        dcp_size: Decode-context-parallel degree (one on the V2 runner).
        fp8_packed: Whether the K cache uses the packed FP8 layout. The packed
            layout pairs two tokens per BF16-width slot, so the attention
            kernel's resized block length must stay >= 2 for every row bucket.
        num_spec_tokens: Draft tokens per row ``K``, or zero without
            speculative decoding.

    Returns:
        The trimmed block-table width for the sliding-window group.
    """
    if num_spec_tokens:
        min_blocks = -(
            -(sliding_window + 2 * num_spec_tokens + block_size - 1) // block_size
        )
    else:
        min_blocks = sliding_window // block_size + 1
    blocks_per_pmax = SWA_ATTENTION_PMAX // block_size
    num_swa_blocks = (
        (min_blocks + blocks_per_pmax - 1) // blocks_per_pmax * blocks_per_pmax
    )
    if dcp_size > 1:
        dcp_block_size = block_size * dcp_size
        full_ctx_blocks = (max_model_len + dcp_block_size - 1) // dcp_block_size
    else:
        # The request-state block rows are tile-aligned, so the clip keeps the
        # width a P_MAX multiple.
        full_ctx_blocks = block_row_width(max_model_len, block_size)
    lnc = get_logical_nc_config()
    # The decode mask kernel shards s_prior across the logical cores when the
    # batch does not batch-shard, which needs an s_prior that is a multiple of
    # lnc * P_MAX. With speculative decoding (K + 1 tokens per row) and few
    # query heads per row, a row bucket divisible by lnc can still be
    # s_prior-sharded: GPT-OSS-20B TP4 + EAGLE3 at 4 rows (8 x 8 x 1 < P_MAX,
    # s_prior 384 > lnc * P_MAX) failed NCC_INKI016 "Cannot resize cache blocks
    # for block KV". Apply the LNC floor there too.
    spec_shards_s_prior = num_spec_tokens > 0 and lnc > 1
    if fp8_packed or num_decode_rows % lnc != 0 or spec_shards_s_prior:
        min_viable_blocks = (2 * lnc * SWA_ATTENTION_PMAX) // block_size
        # A floor wider than the block rows cannot be stored, and clipping it
        # leaves an s_prior the kernel cannot shard. Keep the window width.
        if min_viable_blocks <= full_ctx_blocks:
            num_swa_blocks = max(num_swa_blocks, min_viable_blocks)
            if fp8_packed:
                multiples = -(-num_swa_blocks // min_viable_blocks)
                num_swa_blocks = multiples * min_viable_blocks
    return min(num_swa_blocks, full_ctx_blocks)


def build_swa_kernel_block_rows(
    state: NeuronRequestState,
    group: int,
    idx_mapping_np: np.ndarray,
    padded_num_reqs: int,
    num_computed_np: np.ndarray,
    num_swa_blocks: int,
    block_size: int,
    *,
    output_device: torch.device | None = None,
    window_start_np: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build window-trimmed kernel block rows for a sliding-window group.

    Copy, for each active row, the ``num_swa_blocks``-wide slice of its block
    table that covers the attention window ending at the current position:
    ``start_block = max(ctx_len // block_size - num_swa_blocks + 1, 0)``.
    With ``window_start_np`` the slice instead starts at the block of that
    position, but no later than the last ``num_swa_blocks`` blocks of the
    table. Also return the per-row KV position offset ``start_block *
    block_size``, which the model subtracts from position IDs so the causal
    mask is computed in the trimmed frame. The offset is always returned
    (zero when no row is trimmed) so the compiled graph signature does not
    depend on batch content.

    Set every column at or beyond a row's valid trimmed length to
    ``PAD_SLOT_ID``, preserve block ID zero inside valid prefixes, and fill
    padded rows with the sentinel — the same conventions as
    :func:`build_kernel_block_rows`. When ``num_swa_blocks`` is at least the
    state table width the loop degenerates to the untrimmed gather with zero
    offsets. Slot mappings for KV writes must NOT use these rows: writes
    address the full (untrimmed) table.

    Args:
        state: State that owns the block table.
        group: KV-cache group index.
        idx_mapping_np: ``[num_active]`` stable slots in scheduler order.
        padded_num_reqs: Compiled batch width.
        num_computed_np: ``[num_active]`` per-row context lengths (tokens
            already stored in KV), scheduler order.
        num_swa_blocks: Trimmed width from :func:`compute_swa_num_blocks`.
        block_size: Number of token slots per KV block.
        output_device: Device for the returned tensors. Defaults to
            ``state.device``.
        window_start_np: Optional ``[num_active]`` first position that each
            row must cover, for a speculative step.

    Returns:
        A pair of the int32 ``[padded_num_reqs, width]`` trimmed block rows
        and the int32 ``[padded_num_reqs]`` KV position offsets.
    """
    table = state.block_table(group)
    width = min(num_swa_blocks, table.shape[1])
    out = np.full((padded_num_reqs, width), PAD_SLOT_ID, dtype=np.int32)
    offsets = np.zeros(padded_num_reqs, dtype=np.int32)
    num_active = idx_mapping_np.shape[0]
    assert num_active <= padded_num_reqs, (
        f"num_active {num_active} > padded_num_reqs {padded_num_reqs}"
    )
    assert num_computed_np.shape[0] >= num_active, (
        f"num_computed has {num_computed_np.shape[0]} rows, need {num_active}"
    )
    for row in range(num_active):
        slot = int(idx_mapping_np[row])
        n = state.num_blocks(group, slot)
        if not n:
            continue
        if window_start_np is None:
            start_block = max(int(num_computed_np[row]) // block_size - width + 1, 0)
        else:
            start_block = min(
                int(window_start_np[row]) // block_size, table.shape[1] - width
            )
        valid = min(start_block + width, n) - start_block
        if valid > 0:
            out[row, :valid] = table[slot, start_block : start_block + valid]
        offsets[row] = start_block * block_size
    device = state.device if output_device is None else output_device
    return (
        torch.from_numpy(out).to(device),
        torch.from_numpy(offsets).to(device),
    )


def build_token_bitmask(
    packed_bitmask: np.ndarray,
    bitmask_req_ids: Sequence[str],
    row_req_ids: Sequence[str],
    num_rows: int,
    vocab_start: int,
    vocab_width: int,
) -> np.ndarray:
    """Put the packed grammar bitmask bits of a vocab shard at the output rows of a step.

    This is ``build_logit_mask`` without the unpack: the bits stay packed, 8 times
    smaller than a bool mask, and the sampler graph applies them
    (``vllm_neuron.functional.token_bitmask.apply_token_bitmask``). A row without a
    bitmask row allows every token.

    Args:
        packed_bitmask: ``[len(bitmask_req_ids), num_words]`` int32 bitmask.
            Bit ``t % 32`` of word ``t // 32`` allows token ``t``.
        bitmask_req_ids: Request ID of each bitmask row.
        row_req_ids: Request ID of each active output row, in row order.
        num_rows: Padded output-row count of the graph.
        vocab_start: First vocabulary ID of the shard.
        vocab_width: Vocabulary width of the shard.

    Returns:
        A contiguous uint8 ``[num_rows, ceil(vocab_width / 8)]`` array. Bit ``i`` of
        byte ``b`` allows token ``vocab_start + 8 * b + i``.

    Example:
        >>> packed = np.array([[0b10100]], dtype=np.int32)
        >>> build_token_bitmask(packed, ["a"], ["b", "a"], 3, 2, 8)[:, 0].tolist()
        [255, 5, 255]
    """
    rows, shard = _shard_bitmask_rows(
        packed_bitmask, bitmask_req_ids, row_req_ids, vocab_start, vocab_width
    )
    out = np.full((num_rows, -(-vocab_width // 8)), 255, dtype=np.uint8)
    out[rows] = shard
    return out


def _shard_bitmask_rows(
    packed_bitmask: np.ndarray,
    bitmask_req_ids: Sequence[str],
    row_req_ids: Sequence[str],
    vocab_start: int,
    vocab_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the output row of each bitmask row and its bytes for a vocab shard.

    Bit ``i`` of byte ``b`` allows token ``vocab_start + 8 * b + i``. See
    ``build_token_bitmask`` for the arguments.

    Example:
        >>> packed = np.array([[0b10100]], dtype=np.int32)
        >>> rows, shard = _shard_bitmask_rows(packed, ["a"], ["b", "a"], 2, 8)
        >>> rows.tolist(), shard.tolist()
        ([1], [[5]])
    """
    row_of = {req_id: row for row, req_id in enumerate(row_req_ids)}
    # Every bitmask request has a row. The scheduler takes the bitmask requests from
    # the scheduled requests of this step and leaves out non-final prefill chunks.
    rows = np.array([row_of[req_id] for req_id in bitmask_req_ids], dtype=np.int64)
    # A little-endian int32 word holds token bit k in byte k // 8, bit k % 8.
    data = np.ascontiguousarray(packed_bitmask, dtype="<i4").view(np.uint8)
    num_bytes = -(-vocab_width // 8)
    first, shift = divmod(vocab_start, 8)
    # A shard that starts inside a byte also reads the next byte.
    num_read = num_bytes + (shift > 0)
    source = data[:, first : first + num_read]
    if source.shape[1] < num_read:
        # Bytes past the end of the bitmask are zero and block their tokens.
        source = np.pad(source, ((0, 0), (0, num_read - source.shape[1])))
    if not shift:
        return rows, source
    return rows, (source[:, :num_bytes] >> shift) | (source[:, 1:] << (8 - shift))


def build_logit_mask(
    packed_bitmask: np.ndarray,
    bitmask_req_ids: Sequence[str],
    row_req_ids: Sequence[str],
    num_rows: int,
    vocab_start: int,
    vocab_width: int,
) -> np.ndarray:
    """Expand a packed grammar bitmask into a boolean mask in output-row order.

    The scheduler packs one int32 word for each 32 tokens. Bit ``t % 32`` of
    word ``t // 32`` allows token ``t``. Row ``i`` of ``packed_bitmask``
    belongs to request ``bitmask_req_ids[i]``. A row without a bitmask row
    allows every token. This applies to a request without structured output,
    a padded row, and a non-final prefill chunk.

    Unpack only the bits of the vocabulary shard
    ``[vocab_start, vocab_start + vocab_width)`` of the local LM head.

    Args:
        packed_bitmask: ``[len(bitmask_req_ids), num_words]`` int32 bitmask.
        bitmask_req_ids: Request ID of each bitmask row.
        row_req_ids: Request ID of each active output row, in row order.
        num_rows: Padded output-row count of the graph.
        vocab_start: First vocabulary ID of the local LM-head shard.
        vocab_width: Vocabulary width of the local LM-head shard.

    Returns:
        A contiguous ``[num_rows, vocab_width]`` bool mask. ``True`` allows a
        token.

    Example:
        >>> packed = np.array([[0b101]], dtype=np.int32)
        >>> build_logit_mask(packed, ["a"], ["b", "a"], 3, 0, 4).astype(int)
        array([[1, 1, 1, 1],
               [1, 0, 1, 0],
               [1, 1, 1, 1]])
    """
    rows, shard = _shard_bitmask_rows(
        packed_bitmask, bitmask_req_ids, row_req_ids, vocab_start, vocab_width
    )
    mask = np.ones((num_rows, vocab_width), dtype=bool)
    bits = np.unpackbits(shard, axis=1, count=vocab_width, bitorder="little")
    mask[rows] = bits.astype(bool)
    return mask


def build_lora_adapter_ids(
    row_slots: np.ndarray | None,
    req_indices: np.ndarray,
    padded_num_tokens: int,
    is_prefill: bool,
) -> np.ndarray:
    """Build the LoRA slot of each token of one step.

    A prefill step has one request. The prefill LoRA kernels apply the slot of
    the first token to all tokens, so every token, padding included, gets the
    slot of that request. A decode token gets the slot of its row. A padding
    decode token gets slot 0, the base model.

    A synthetic warmup input has no requests. Give it slots 0 and 1 in turn,
    so that the trace sees the same shape and dtype as a real step. Slot 1
    always exists, because the slot manager has at least one adapter slot.

    Args:
        row_slots: ``[num_active]`` LoRA slot of each active row. None marks a
            synthetic input.
        req_indices: ``[num_scored]`` active row of each scored token.
        padded_num_tokens: Token width of the graph.
        is_prefill: Whether the step is a prefill step.

    Returns:
        A ``[padded_num_tokens]`` int64 array.

    Example:
        >>> build_lora_adapter_ids(np.array([3, 0]), np.array([0, 1]), 4, False)
        array([3, 0, 0, 0])
    """
    if row_slots is None:
        return np.arange(padded_num_tokens, dtype=np.int64) % 2
    adapter_ids = np.zeros(padded_num_tokens, dtype=np.int64)
    if row_slots.shape[0] == 0:
        return adapter_ids
    if is_prefill:
        adapter_ids[:] = row_slots[0]
    else:
        adapter_ids[: req_indices.shape[0]] = row_slots[req_indices]
    return adapter_ids
