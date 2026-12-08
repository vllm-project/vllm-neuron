# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Copy of ``merge_audio_embeddings`` from ``vllm_neuron/model/qwen3_asr/utils/merge_audio_embeds.py`` at v0.32.0.1.3.0."""

from __future__ import annotations

import torch

from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)


def merge_audio_embeddings(
    hidden_states: torch.Tensor,
    audio_embedding_buffer: torch.Tensor,
    audio_slot_mapping: torch.Tensor,
    rank: torch.Tensor,
) -> torch.Tensor:
    """Scatter the cached audio embeddings into the audio placeholder rows.

    This replaces the ``<|AUDIO|>`` rows of the token embeddings with the
    encoder outputs, in order. Audio has no deepstack (the encoder-cache width
    equals the text hidden size), so the shared encoder merge is used and its
    always-None deepstack return is dropped.

    Args:
        hidden_states: ``[local_len, hidden_size]`` token embeddings (the
            sequence-parallel shard of this rank).
        audio_embedding_buffer: ``[num_blocks, block_size, hidden_size]``
            on-device encoder cache.
        audio_slot_mapping: ``[num_tokens]`` int32 flat cache row for each
            batch position, or ``num_blocks * block_size`` for a text position.
        rank: The sequence-parallel rank tensor of this rank.

    Returns:
        ``hidden_states`` with the audio embeddings in the placeholder rows.
    """
    if audio_embedding_buffer.shape[-1] != hidden_states.shape[-1]:
        raise ValueError(
            f"The encoder cache width ({audio_embedding_buffer.shape[-1]}) is not "
            f"the text hidden size ({hidden_states.shape[-1]})."
        )
    merged, _deepstack = merge_multimodal_embeddings(
        hidden_states, audio_embedding_buffer, audio_slot_mapping, rank
    )
    return merged
