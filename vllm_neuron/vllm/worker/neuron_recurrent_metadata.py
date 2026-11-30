# SPDX-License-Identifier: Apache-2.0
"""Resolve recurrent cache metadata for the standalone Neuron runner.

Use host block rows and raw scheduled counts to select recurrent pages.
Keep page selection separate from token-to-KV slot mapping.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.model_executor.layers.mamba.checkpoint import (
    compute_mamba_prefill_checkpoints,
)

from vllm_neuron.model.kv_cache import (
    resolve_aligned_mamba_state_transition,
    resolve_fixed_mamba_state_transition,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import MambaSpec


def resolve_recurrent_metadata(
    *,
    block_rows: np.ndarray,
    spec: MambaSpec,
    num_computed_tokens: np.ndarray,
    num_scheduled_tokens: np.ndarray,
    num_active: int,
    is_prefill: bool,
    hash_block_size: int,
    cache_hit_alignment_tokens: int,
    validate_pages: bool,
    num_running_checkpoints: int = 1,
    drop_eagle_block: bool = False,
    speculative_width: int = 0,
) -> dict[str, torch.Tensor]:
    """Resolve host transition tensors for one recurrent cache group.

    Use raw scheduled counts to select the final state page. Padded token
    buckets do not advance the state. Suppress all padded-row writes.

    Args:
        block_rows: Zero-padded ``[rows, width]`` host block IDs.
        spec: Recurrent cache specification.
        num_computed_tokens: ``[rows]`` host progress before this step.
        num_scheduled_tokens: ``[rows]`` raw scheduled token counts.
        num_active: Number of real request rows.
        is_prefill: Whether this step uses a prefill graph.
        hash_block_size: Prefix-cache hash unit in tokens.
        cache_hit_alignment_tokens: Scheduler boundary used for cache hits.
        validate_pages: Whether missing active pages must raise an error.
        num_running_checkpoints: Number of running output checkpoints.
        drop_eagle_block: Whether speculative prefix caching drops the last hash block.
        speculative_width: Tokens per row of a speculative step, or 0. A
            speculative row must have a writable checkpoint for each of its
            scheduled tokens. A verify step checks only those checkpoints.

    Returns:
        Contiguous CPU tensors with the model's recurrent metadata keys.

    Example:
        >>> metadata = resolve_recurrent_metadata(
        ...     block_rows=rows, spec=spec, num_computed_tokens=computed,
        ...     num_scheduled_tokens=scheduled, num_active=1,
        ...     is_prefill=True, hash_block_size=spec.block_size,
        ...     cache_hit_alignment_tokens=spec.block_size,
        ...     validate_pages=True,
        ... )
    """
    if speculative_width > num_running_checkpoints:
        raise ValueError(
            f"A speculative width of {speculative_width} needs as many running "
            f"checkpoints, but got {num_running_checkpoints}."
        )
    computed = torch.from_numpy(
        np.ascontiguousarray(num_computed_tokens, dtype=np.int64)
    )
    scheduled = torch.from_numpy(
        np.ascontiguousarray(num_scheduled_tokens, dtype=np.int64)
    )
    # A real request can remain in the batch without receiving work in this
    # scheduler step. Keep its recurrent state untouched until it is scheduled.
    cold = (computed == 0) | (scheduled <= 0)
    checkpoint_columns = None
    checkpoint_offsets = None
    num_output_checkpoints = num_running_checkpoints
    if (
        is_prefill
        and spec.mamba_cache_mode == "align"
        and spec.num_prefill_checkpoint_blocks
    ):
        if spec.num_prefill_checkpoint_blocks != 1:
            raise NotImplementedError(
                "The recurrent metadata ABI supports one internal prefill "
                "checkpoint per request."
            )
        offsets, columns = compute_mamba_prefill_checkpoints(
            (computed + scheduled).tolist(),
            scheduled.tolist(),
            hash_block_size=hash_block_size,
            mamba_block_size=spec.block_size,
            checkpoint_alignment=spec.prefill_checkpoint_alignment,
            drop_eagle_block=drop_eagle_block,
            cache_hit_alignment_tokens=cache_hit_alignment_tokens,
        )
        checkpoint_columns = torch.tensor(columns, dtype=torch.int64).unsqueeze(1)
        checkpoint_offsets = torch.tensor(offsets, dtype=torch.int32)
        num_output_checkpoints += spec.num_prefill_checkpoint_blocks

    output_valid = (scheduled > 0).unsqueeze(1).expand(-1, num_output_checkpoints)
    block_table = torch.from_numpy(np.ascontiguousarray(block_rows, dtype=np.int32))
    # A speculative verify row has one checkpoint per scheduled token. Under
    # asynchronous scheduling these host counts are advisory, so the verify
    # graph selects the aligned pages again from the device counts.
    speculative_verify = bool(speculative_width) and not is_prefill
    if spec.mamba_cache_mode == "align":
        transition = resolve_aligned_mamba_state_transition(
            block_table,
            num_speculative_blocks=spec.num_speculative_blocks,
            state_cold=cold,
            num_output_checkpoints=num_output_checkpoints,
            output_checkpoint_valid=output_valid,
            num_computed_tokens=computed,
            num_scheduled_tokens=scheduled,
            block_size=spec.block_size,
            prefill_checkpoint_columns=checkpoint_columns,
            prefill_checkpoint_offsets=checkpoint_offsets,
            num_draft_tokens=(
                torch.clamp(scheduled - 1, min=0) if speculative_verify else None
            ),
        )
    else:
        transition = resolve_fixed_mamba_state_transition(
            block_table,
            num_speculative_blocks=spec.num_speculative_blocks,
            state_cold=cold,
            num_output_checkpoints=num_output_checkpoints,
            output_checkpoint_valid=output_valid,
        )
    # A speculative verify row reads its accepted page through the verify
    # graph, so only its write checkpoints are checked here.
    if validate_pages and not speculative_verify:
        missing_reads = ~cold[:num_active] & ~transition.read_state_valid[:num_active]
        if bool(missing_reads.any()):
            rows = torch.nonzero(missing_reads).reshape(-1).tolist()
            raise RuntimeError(
                f"Recurrent state has no valid checkpoint for warm request rows {rows}. "
                "Restore or allocate each request's read checkpoint before execution."
            )
        missing_writes = (scheduled[:num_active] > 0) & ~transition.write_valid_mask[
            :num_active, -1
        ]
        if bool(missing_writes.any()):
            rows = torch.nonzero(missing_writes).reshape(-1).tolist()
            raise RuntimeError(
                f"Recurrent state has no writable page for request rows {rows}. "
                "Allocate each scheduled write checkpoint before execution."
            )
    if validate_pages and speculative_width:
        expected = (
            torch.arange(speculative_width)[None, :]
            < torch.clamp(scheduled[:num_active], max=speculative_width)[:, None]
        )
        write_valid = transition.write_valid_mask[:num_active, :speculative_width]
        missing_checkpoints = expected & ~write_valid
        if bool(missing_checkpoints.any()):
            rows = torch.nonzero(missing_checkpoints.any(dim=1)).reshape(-1).tolist()
            raise RuntimeError(
                "Speculative recurrent state has no writable checkpoint for rows "
                f"{rows}. Allocate every scheduled checkpoint before execution."
            )
    metadata = transition.as_attention_metadata()
    metadata["recurrent_state_cold"] = ~transition.read_state_valid
    return {key: value.contiguous() for key, value in metadata.items()}


def upload_recurrent_metadata(
    host_metadata: dict[str, torch.Tensor],
    upload: Callable[[str, np.ndarray], torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Upload contiguous recurrent operands with one packed validity tensor.

    Keep read and write pages as distinct operands. Their values can match,
    but shared prefix pages remain immutable when the next page differs.

    Args:
        host_metadata: Recurrent metadata on the CPU.
        upload: Callback that uploads one named NumPy operand.

    Returns:
        Recurrent metadata on the callback's destination device.

    Example:
        >>> metadata = upload_recurrent_metadata(
        ...     host_metadata, lambda name, value: torch.from_numpy(value),
        ... )
    """
    cold = host_metadata["recurrent_state_cold"]
    read_valid = host_metadata["recurrent_state_read_valid"]
    write_valid = host_metadata["recurrent_state_write_valid_mask"]
    num_rows, num_outputs = write_valid.shape
    flags = upload(
        "recurrent_state_flags",
        torch.cat((cold, read_valid, write_valid.reshape(-1))).numpy(),
    )
    metadata = {
        key: upload(key, value.numpy())
        for key, value in host_metadata.items()
        if key
        not in (
            "recurrent_state_cold",
            "recurrent_state_read_valid",
            "recurrent_state_write_valid_mask",
        )
    }
    metadata["recurrent_state_cold"] = flags[:num_rows]
    metadata["recurrent_state_read_valid"] = flags[num_rows : 2 * num_rows]
    metadata["recurrent_state_write_valid_mask"] = flags[2 * num_rows :].view(
        num_rows, num_outputs
    )
    return metadata
