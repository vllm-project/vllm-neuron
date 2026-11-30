# SPDX-License-Identifier: Apache-2.0
"""Encoder-cache (EC) transfer of the V2 Neuron model runner.

Forked from the EPD methods of ``NeuronModelRunner``. In an EPD deployment a
vision-encoder-only pool (VE) is the EC producer: it runs the encoder and
advertises where each item's embedding lives in its encoder cache. A
language-only pool (PD) is the EC consumer: before a prefill reads its
encoder operands, it pulls the embeddings over NIXL from the VE into its own
encoder cache.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch


class NeuronECConnector:
    """Worker-side EC transfer hooks for one EPD pool.

    Args:
        vllm_config: The vLLM configuration. It has an ``ec_transfer_config``.
        connector: The process-wide worker-role EC connector.

    Example:
        >>> ec = get_ec_connector(vllm_config)  # doctest: +SKIP
        >>> ec.is_consumer  # doctest: +SKIP
        True
    """

    def __init__(self, vllm_config: Any, connector: Any):
        ec_config = vllm_config.ec_transfer_config
        self.connector = connector
        self.engine_id = ec_config.engine_id
        self.is_producer = bool(ec_config.is_ec_producer)
        self.is_consumer = bool(ec_config.is_ec_consumer)

    def register(self, blocks: Any) -> None:
        """Register the encoder-cache buffer with NIXL.

        The producer also starts its handshake server. Call after warmup,
        when the buffer is a materialized device tensor with a stable address.

        Args:
            blocks: The ``EncoderCacheBlocks`` of this pool.
        """
        from vllm.distributed.parallel_state import get_tp_group

        tp_group = get_tp_group()
        tp_rank = tp_group.rank_in_group if tp_group else 0
        self.connector.register_and_serve(
            blocks.buffer, blocks.mm_hash_tags, tp_rank=tp_rank
        )

    def start_load(self, blocks: Any, scheduler_output: Any) -> None:
        """Issue the asynchronous NIXL reads of this step's remote items.

        Forked from ``NeuronModelRunner._run_ec_consumer_lifecycle``. Reserve
        a landing slot for each remote item in this pool's encoder cache,
        then start the reads into it. ``wait_for_load`` is the completion
        barrier, before the prefill reads any cache block. No-op on a
        producer and on a step without remote items.

        Args:
            blocks: The ``EncoderCacheBlocks`` of this pool.
            scheduler_output: The scheduler output of this step.
        """
        if not self.is_consumer:
            return
        ec_meta = getattr(scheduler_output, "ec_connector_metadata", None)
        load = getattr(ec_meta, "load", None)
        if not load:
            return
        # Record the landing blocks as local_block_ids, so the read maps the
        # VE's remote_block_ids to this pool's blocks.
        for mm_hash, locator in load.items():
            local_ids = blocks.allocate(
                mm_hash,
                blocks.dense_tokens_per_block(locator["num_tokens"], blocks.block_size),
            )
            locator["local_block_ids"] = list(local_ids)
        # The worker reads the load list from the metadata= argument. Binding
        # the metadata mirrors the upstream EC hooks.
        self.connector.bind_connector_metadata(ec_meta)
        try:
            self.connector.start_load_caches(blocks, metadata=ec_meta)
        finally:
            self.connector.clear_connector_metadata()

    def wait_for_load(self) -> set[str]:
        """Block until this step's reads land. Return the failed items.

        Returns:
            The ``mm_hash`` of every item whose read failed.
        """
        if not self.is_consumer:
            return set()
        return self.connector.wait_for_load()

    def attach_locator(
        self,
        output: Any,
        scheduler_output: Any,
        blocks: Any,
        mm_features_by_req: dict[str, list],
    ) -> None:
        """Attach the locator of each resident item to a producer output.

        Forked from ``NeuronModelRunner._attach_ec_locator``. Iterate every
        scheduled request's features, not only the scheduled encoder inputs,
        so a cache hit also gets a locator. A ``prompt_embeds`` item is not a
        vision-tower output and is not advertised.

        Args:
            output: The token-less ``ModelRunnerOutput`` of this step.
            scheduler_output: The scheduler output of this step.
            blocks: The ``EncoderCacheBlocks`` of this pool.
            mm_features_by_req: Multimodal features by request ID.
        """
        from vllm.v1.outputs import ECConnectorOutput

        from vllm_neuron.vllm.ec_connector.neuron_nixl_ec_connector import (
            NeuronECWorkerMetadata,
        )

        scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
        if not scheduled:
            return
        host, port = None, None
        if hasattr(self.connector, "side_channel_address"):
            host, port = self.connector.side_channel_address
        embed_locator: dict[str, dict] = {}
        for req_id in scheduled:
            for feature in mm_features_by_req.get(req_id) or []:
                if feature.modality == "prompt_embeds":
                    continue
                mm_hash = feature.identifier
                block_ids = blocks.get_block_ids(mm_hash)
                if block_ids is None:
                    continue
                assert blocks.scratch_block_id not in block_ids, (
                    f"scratch block leaked into locator for {mm_hash}"
                )
                embed_locator[mm_hash] = {
                    "engine_id": self.engine_id,
                    "host": host,
                    "port": port,
                    "remote_block_ids": list(block_ids),
                    "num_tokens": blocks.get_num_tokens(mm_hash),
                }
        if embed_locator:
            output.ec_connector_output = ECConnectorOutput(
                ec_connector_worker_meta=NeuronECWorkerMetadata(
                    embed_locator=embed_locator
                ),
            )


def get_ec_connector(vllm_config: Any) -> NeuronECConnector | None:
    """Build the EC hooks of an EPD pool, or ``None`` without EC transfer.

    Forked from ``NeuronModelRunner._init_ec_connector``.

    Args:
        vllm_config: The vLLM configuration.

    Returns:
        The EC hooks, or ``None`` when no EC transfer is configured.

    Raises:
        RuntimeError: If the process-wide connector has a different role.
    """
    ec_config = getattr(vllm_config, "ec_transfer_config", None)
    if ec_config is None:
        return None
    from vllm.distributed.ec_transfer import (
        ensure_ec_transfer_initialized,
        get_ec_transfer,
        has_ec_transfer,
    )

    ensure_ec_transfer_initialized(vllm_config)
    if not has_ec_transfer():
        return None
    connector = get_ec_transfer()
    if connector.is_consumer != bool(ec_config.is_ec_consumer) or (
        connector.is_producer != bool(ec_config.is_ec_producer)
    ):
        raise RuntimeError(
            "EC connector role mismatch: process global is "
            f"(consumer={connector.is_consumer}, producer={connector.is_producer}) "
            f"but this pool is (consumer={ec_config.is_ec_consumer}, "
            f"producer={ec_config.is_ec_producer}). One EC role per process."
        )
    return NeuronECConnector(vllm_config, connector)


def reinstate_is_embed(hf_config: Any, prompt_token_ids, mm_features) -> None:
    """Re-derive the placeholder ``is_embed`` mask that the EPD wire drops.

    Forked from ``NeuronModelRunner._reinstate_mm_is_embed``. The disagg wire
    carries only ``(offset, length)``, so ``mm_position.is_embed`` arrives
    ``None`` on a language-only pool. A sparse modality (Qwen3-VL video)
    needs the mask, so that the prefill gather skips the interleaved
    timestamp and marker tokens.

    Args:
        hf_config: The HF model configuration.
        prompt_token_ids: The prompt token IDs of the request.
        mm_features: The request's multimodal features. Updated in place.
    """
    if prompt_token_ids is None or not mm_features:
        return
    from vllm_neuron.utils.mm_utils import get_placeholder_is_embed

    for feature in mm_features:
        pos = feature.mm_position
        if pos.is_embed is not None:
            continue
        span = prompt_token_ids[pos.offset : pos.offset + pos.length]
        mask = get_placeholder_is_embed(hf_config, feature.modality, span)
        if mask is not None:
            feature.mm_position = replace(
                pos, is_embed=torch.tensor(mask, dtype=torch.bool)
            )
