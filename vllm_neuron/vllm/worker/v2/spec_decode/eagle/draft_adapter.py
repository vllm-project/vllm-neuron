# SPDX-License-Identifier: Apache-2.0
"""EAGLE3 name of the hidden-state draft graph.

EAGLE3 and MTP share one draft graph, which lives in
:mod:`..hidden_state.draft_adapter`. This module keeps the EAGLE3 name for
existing imports.
"""

from __future__ import annotations

from ..hidden_state.draft_adapter import NeuronHiddenStateDraftAdapter

# The draft graph also serves MTP. Keep the old name for existing imports.
NeuronEagle3DraftAdapter = NeuronHiddenStateDraftAdapter

__all__ = ["NeuronEagle3DraftAdapter", "NeuronHiddenStateDraftAdapter"]
