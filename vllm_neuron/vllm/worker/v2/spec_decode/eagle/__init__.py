# SPDX-License-Identifier: Apache-2.0
"""EAGLE3 speculative decoding for the Neuron model runner V2.

- :mod:`.speculator` chooses the auxiliary target layers and loads the draft
  model. The draft load and the draft graph are shared with MTP (see
  :mod:`..hidden_state`).
- :mod:`.draft_adapter` keeps the EAGLE3 name of the shared draft graph.
- :mod:`.eagle3_utils` chooses the target layers whose hidden states feed the
  draft model.
"""
