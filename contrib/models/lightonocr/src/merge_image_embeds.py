# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Scatter the vision encoder embeddings into hidden_states for LightOnOCR prefill.

LightOnOCR has no deepstack. The encoder-cache width equals the text hidden
size, so the merge uses the shared encoder scatter and drops the deepstack
return. The buffer and the slot mapping come from the model runner as the
``encoder_embedding_buffer`` and ``encoder_slot_mapping`` inputs.
"""

from __future__ import annotations

import torch

from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)


def merge_image_embeddings(
    hidden_states: torch.Tensor,
    image_embedding_buffer: torch.Tensor,
    image_slot_mapping: torch.Tensor,
    rank: torch.Tensor,
) -> torch.Tensor:
    """Replace the image placeholder rows of hidden_states with the encoder output.

    Args:
        hidden_states: ``[local_len, hidden_size]`` token embeddings of this
            sequence-parallel rank.
        image_embedding_buffer: ``[num_blocks, block_size, hidden_size]``
            on-device encoder cache.
        image_slot_mapping: ``[num_tokens]`` int32 flat cache row of each batch
            position, or a value of at least ``num_blocks * block_size`` for a
            text position.
        rank: Sequence-parallel rank as a tensor (``rank_in_group_tensor``), so
            that one graph serves every rank.

    Returns:
        hidden_states with the image embeddings in the placeholder rows.

    Raises:
        ValueError: If the cache width is not the text hidden size.

    Example:
        >>> hidden = torch.zeros(4, 8)
        >>> buffer = torch.ones(2, 4, 8)
        >>> slots = torch.tensor([8, 0, 1, 8], dtype=torch.int32)
        >>> merge_image_embeddings(hidden, buffer, slots, rank=torch.tensor(0))[1, 0]
        tensor(1.)
    """
    if image_embedding_buffer.shape[-1] != hidden_states.shape[-1]:
        raise ValueError(
            f"Image encoder cache width ({image_embedding_buffer.shape[-1]}) is "
            f"not equal to the text hidden size ({hidden_states.shape[-1]}). "
            "LightOnOCR has no deepstack, so the cache width must be the text "
            "hidden size."
        )
    merged, _deepstack = merge_multimodal_embeddings(
        hidden_states,
        image_embedding_buffer,
        image_slot_mapping,
        rank,
    )
    return merged
