# SPDX-License-Identifier: Apache-2.0
"""Multimodal support for the Neuron model runner V2.

The encoder writes its embeddings into the on-device encoder cache, and the
prefill graph merges them from the cache buffer. No embedding goes back to the
host. The model interface is the one the V1 runner uses:
``encoder_embedding_buffer``, ``encoder_slot_mapping``, and
``rotary_position_ids``.

The request lifecycle follows the upstream V2 GPU runner: the runner adds the
features of each new request, frees cache entries that the scheduler names in
``free_encoder_mm_hashes``, and removes a request when it finishes.

- :mod:`.encoder_cache` owns the on-device cache blocks and the multimodal
  features of each request.
- :mod:`.encoder_runner` runs the encoder and builds the encoder operands of a
  single-request prefill window.
- :mod:`.rope` keeps the M-RoPE table of each request and builds the M-RoPE
  positions of a step.
"""
