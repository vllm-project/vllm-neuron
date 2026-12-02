# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Helpers adapted from ``vllm_neuron/model/qwen3_asr`` at v0.32.0.1.3.0.

Exact GELU (``audio_encoder_bf16.gelu``), HF sub-config reading
(``config._get`` and ``config._from_hf_sub_config``) and the audio embedding
merge (``utils/merge_audio_embeds.merge_audio_embeddings``). A contrib model
does not import another model's package, so this folder keeps its own copy.
"""

from __future__ import annotations

from dataclasses import fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from vllm_neuron.model.config_utils import hoist_rope_parameters


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact (erf) GELU in plain torch ops, so that Dynamo traces it.

    Example:
        >>> float(gelu(torch.tensor(0.0)))
        0.0
    """
    return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))


def get_field(obj, key, default=None):
    """Read a field from an HF config that is a dict or a ``PretrainedConfig``.

    Example:
        >>> get_field({"a": 1}, "a")
        1
    """
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def from_hf_sub_config(cls, hf_sub_config, neuron_config=None):
    """Build the dataclass ``cls`` from an HF sub-config.

    The function keeps the keys that are fields of ``cls``, moves the
    ``rope_parameters`` of transformers 5 to the top level, reads the HF
    ``dtype`` key into ``torch_dtype`` and attaches ``neuron_config``.

    Args:
        cls: The target dataclass.
        hf_sub_config: A ``PretrainedConfig`` or a dict.
        neuron_config: The neuron config to attach, or None.

    Returns:
        An instance of ``cls``.
    """
    if isinstance(hf_sub_config, PretrainedConfig):
        config_dict = hf_sub_config.to_dict()
        if getattr(hf_sub_config, "torch_dtype", None) is not None:
            config_dict["torch_dtype"] = hf_sub_config.torch_dtype
    elif isinstance(hf_sub_config, dict):
        config_dict = hf_sub_config
    else:
        raise TypeError(f"Unsupported config type: {type(hf_sub_config)}")

    config_dict = hoist_rope_parameters(config_dict)
    field_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in config_dict.items() if k in field_names}

    # config.json names the dtype "dtype". A null dtype keeps the default.
    if (
        "torch_dtype" not in filtered
        and config_dict.get("dtype") is not None
        and "torch_dtype" in field_names
    ):
        filtered["torch_dtype"] = config_dict["dtype"]
    if "torch_dtype" in filtered and isinstance(filtered["torch_dtype"], str):
        filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
    if filtered.get("torch_dtype", 0) is None:
        filtered.pop("torch_dtype")

    if neuron_config is not None:
        filtered["neuron_config"] = neuron_config
    return cls(**filtered)


def merge_audio_embeddings(
    hidden_states: torch.Tensor,
    audio_embedding_buffer: torch.Tensor,
    audio_slot_mapping: torch.Tensor,
    rank: torch.Tensor,
) -> torch.Tensor:
    """Scatter the cached audio embeddings into the ``<sound>`` positions.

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
    merged, _ = merge_multimodal_embeddings(
        hidden_states, audio_embedding_buffer, audio_slot_mapping, rank
    )
    return merged
