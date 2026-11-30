# SPDX-License-Identifier: Apache-2.0
"""Draft models that read target hidden states, for the Neuron model runner V2.

EAGLE3 and MTP drafts read hidden states of the target step and share one
draft graph. EAGLE3 reads auxiliary target layers, and MTP reads the final
hidden states.

- :mod:`.speculator` builds and loads such a draft model and builds its draft
  graph. The EAGLE3 and MTP speculators extend it.
- :mod:`.draft_adapter` is the draft graph. It fills the draft KV cache and
  proposes the next step's drafts.
"""
