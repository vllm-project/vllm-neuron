# SPDX-License-Identifier: Apache-2.0
"""On-device encoder cache of the V2 Neuron model runner.

Own the encoder cache blocks on the device and the multimodal features of
each request. The encoder writes its embeddings into the cache buffer, and
the prefill graph reads them from it.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from vllm_neuron.metrics import (
    DEVICE_ENCODER_CACHE_ACTIVE_BLOCKS,
    DEVICE_ENCODER_CACHE_ACTIVE_REAL_TOKENS,
    DEVICE_ENCODER_CACHE_EVICTIONS,
    DEVICE_ENCODER_CACHE_FREE_BLOCKS,
    DEVICE_ENCODER_CACHE_HELD_BLOCKS,
)

logger = logging.getLogger(__name__)


class NeuronEncoderCache:
    """Own the on-device encoder cache blocks and the features of each request.

    Args:
        blocks: The on-device ``EncoderCacheBlocks``.

    Example:
        >>> cache = build_encoder_cache(vllm_config, enc_cfg, device)  # doctest: +SKIP
        >>> cache.add_request("r0", mm_features)  # doctest: +SKIP
    """

    def __init__(self, blocks: Any):
        self.blocks = blocks
        # req_id -> multimodal features, in prompt order.
        self.mm_features: dict[str, list] = {}

    def add_request(self, req_id: str, mm_features) -> None:
        """Record the features of a new or resumed request.

        Args:
            req_id: Scheduler request ID.
            mm_features: The ``MultiModalFeatureSpec`` list of the request.

        Example:
            >>> cache.add_request("r0", [])  # doctest: +SKIP
        """
        self.mm_features[req_id] = list(mm_features or [])

    def remove_request(self, req_id: str) -> None:
        """Forget the features of a finished request.

        Args:
            req_id: Scheduler request ID.

        Example:
            >>> cache.remove_request("r0")  # doctest: +SKIP
        """
        self.mm_features.pop(req_id, None)

    def free_encoder_cache(self, mm_hashes) -> None:
        """Free the cache blocks of the items that the scheduler evicted.

        Args:
            mm_hashes: The ``free_encoder_mm_hashes`` of the scheduler output.

        Example:
            >>> cache.free_encoder_cache(["h0"])  # doctest: +SKIP
        """
        if not mm_hashes:
            return
        evicted = 0
        for mm_hash in mm_hashes:
            evicted += self.blocks.free(mm_hash)
        if evicted:
            DEVICE_ENCODER_CACHE_EVICTIONS.inc(evicted)
            self.update_occupancy_gauges()

    def update_occupancy_gauges(self) -> None:
        """Publish the block occupancy of the cache."""
        blocks = self.blocks
        DEVICE_ENCODER_CACHE_ACTIVE_BLOCKS.set(blocks.num_active_blocks)
        DEVICE_ENCODER_CACHE_FREE_BLOCKS.set(blocks.num_free_blocks)
        DEVICE_ENCODER_CACHE_HELD_BLOCKS.set(blocks.num_held_blocks)
        DEVICE_ENCODER_CACHE_ACTIVE_REAL_TOKENS.set(blocks.num_active_real_tokens)


def build_encoder_cache(
    vllm_config: Any, encoder_neuron_config: Any, device: torch.device
) -> NeuronEncoderCache:
    """Build the on-device encoder cache from the scheduler encoder budget.

    Size the cache with ``create_encoder_cache_blocks``, the same function as
    ``NeuronModelRunner._init_encoder_cache``. The worker then always has blocks
    for the items that the scheduler keeps, plus one scratch block that absorbs
    encoder padding writes.

    Args:
        vllm_config: The vLLM configuration.
        encoder_neuron_config: The resolved ``EncoderNeuronConfig``.
        device: Device of the cache buffer.

    Returns:
        The encoder cache.

    Raises:
        ValueError: If a user-set ``encoder_cache_num_blocks`` is below the
            derived count.

    Example:
        >>> cache = build_encoder_cache(vllm_config, enc_cfg, device)  # doctest: +SKIP
    """
    from vllm.multimodal import MULTIMODAL_REGISTRY

    from vllm_neuron.vllm.worker.encoder_cache_blocks import (
        create_encoder_cache_blocks,
    )

    blocks = create_encoder_cache_blocks(
        vllm_config, encoder_neuron_config, MULTIMODAL_REGISTRY, device
    )
    return NeuronEncoderCache(blocks)
