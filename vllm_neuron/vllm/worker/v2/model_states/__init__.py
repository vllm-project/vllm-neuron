# SPDX-License-Identifier: Apache-2.0
"""Per-request model input state for the Neuron model runner V2.

- :mod:`.prompt_embeds` keeps user-provided prompt embeddings and builds the
  embedding operands of a prefill graph.
"""
