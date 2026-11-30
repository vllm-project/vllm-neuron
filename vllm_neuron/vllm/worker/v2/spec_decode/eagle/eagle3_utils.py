# SPDX-License-Identifier: Apache-2.0
"""Choose the target layers whose hidden states feed an EAGLE3 draft model."""

from __future__ import annotations

from typing import Any

import torch


def resolve_aux_hidden_state_layers(
    draft_hf_config: Any, target_model: torch.nn.Module
) -> tuple[int, ...]:
    """Return the target layers whose input hidden states feed the draft model.

    Use the draft checkpoint's ``eagle_aux_hidden_state_layer_ids`` when it is
    present and not empty. Otherwise use the target model's default EAGLE3
    layers.

    Args:
        draft_hf_config: Draft model Hugging Face configuration.
        target_model: Loaded target model with
            ``get_eagle3_aux_hidden_state_layers``.

    Returns:
        The target layer indices.

    Example:
        >>> from types import SimpleNamespace
        >>> target = SimpleNamespace(
        ...     get_eagle3_aux_hidden_state_layers=lambda: (2, 15, 28),
        ... )
        >>> resolve_aux_hidden_state_layers(SimpleNamespace(), target)
        (2, 15, 28)
        >>> resolve_aux_hidden_state_layers(
        ...     SimpleNamespace(eagle_aux_hidden_state_layer_ids=[1, 5]), target
        ... )
        (1, 5)
    """
    layer_ids = getattr(draft_hf_config, "eagle_aux_hidden_state_layer_ids", None)
    if layer_ids:
        return tuple(int(i) for i in layer_ids)
    return tuple(target_model.get_eagle3_aux_hidden_state_layers())


def _draft_model_architecture(architecture: str, draft_hf_config: Any) -> str:
    """Select P-EAGLE when the draft config sets ptd_token_id."""
    base = architecture.removeprefix("Eagle3")
    if getattr(draft_hf_config, "ptd_token_id", None) is not None:
        return f"PEagle{base}"
    return f"Eagle3{base}"
