# SPDX-License-Identifier: Apache-2.0
"""
NeuronDecodeBenchConnector — DecodeBenchConnector adapted for Neuron devices.

A KV connector is vLLM's plug-in point for "this request's KV cache comes from
somewhere external" — in real disaggregated inference (DI) that source is the
prefill node shipping KV to the decode node. This connector abuses that
interface to *pretend a prefill already happened*, so decode can be benchmarked
in isolation (no prefill compute, no prefill server, no prefill/decode
contamination in the numbers).

Despite the "DecodeBench" name, the load-bearing behavior is skipping prefill,
not filling KV. What each piece does, and why it is needed:

1. Scheduler reports the whole prompt as already-present external KV
   (get_num_new_matched_tokens returns (all_uncomputed_tokens, is_async=True)).
   → vLLM skips prefill and sends the request straight to the decode loop.
     Without it, every request runs a real prefill and the "decode" benchmark
     measures prefill+decode mixed together (and needs a prefill NEFF/server).

2. is_async=True (upstream returns False) makes the first scheduled step a
   clean 1-token decode rather than a 1-token "prefill".
   → With kv_role=kv_consumer there is no prefill warmup, so no prefill NEFF
     was compiled; a 1-token prefill step would dispatch a graph that does not
     exist and fail. (This also pairs with the scheduler-side last-token
     reclassify in vllm/core/scheduler.py.)

3. The worker's HMA (hybrid KV cache manager) group-to-layers mapping comes
   from kv_cache_config.
   → GPT-OSS splits KV into multiple groups (e.g. full-attention vs
     sliding-window) with different block layouts. Upstream builds the
     per-group mapping itself since vLLM 0.30 (#54647); before that this
     plugin overrode register_kv_caches to do it.

4. Worker tracks "filled" requests and reports them finished (start_fill_kv /
   get_finished) to satisfy the connector handshake.
   → Without the "transfer complete" signal the engine waits forever for KV
     that never arrives and requests hang instead of decoding.

5. _fill_blocks is a NO-OP. Upstream writes dummy values into the "received"
   KV blocks; on Neuron host-side KV writes fail with nrt_tensor_read (see
   _fill_blocks), so we skip it.
   → Decode runs against uninitialized KV, producing garbage logits — which is
     irrelevant here: the fixed-shape decode NEFF does the same compute
     regardless of KV contents, so throughput is unaffected and correctness is
     not checked. fill_mean/fill_std are therefore inert (only the overridden
     upstream _fill_blocks reads them).

Usage:
    vllm serve <model> --kv-transfer-config '{
        "kv_connector": "NeuronDecodeBenchConnector",
        "kv_connector_module_path":
            "vllm_neuron.vllm.kv_connector.neuron_decode_bench_connector",
        "kv_role": "kv_consumer"
    }'
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

# SupportsHMA and the DecodeBenchConnector* base classes come from the pinned
# vllm (requirements/core.txt). Re-verify these private vllm.* paths and the
# base constructor/update_state_after_alloc contracts on any vLLM version bump.
from vllm.distributed.kv_transfer.kv_connector.v1 import SupportsHMA
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector,
    DecodeBenchConnectorMetadata,
    DecodeBenchConnectorScheduler,
    DecodeBenchConnectorWorker,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


class NeuronDecodeBenchConnectorScheduler(DecodeBenchConnectorScheduler):
    """Scheduler that reports all tokens as async-external.

    This makes the first scheduled step a pure decode (1 output token) rather
    than a 1-token "prefill" that triggers a missing prefill NEFF when
    kv_role=kv_consumer (no prefill warmup).
    """

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        req_id = request.request_id

        if req_id in self._filled_requests:
            return 0, False

        num_uncomputed_tokens = request.num_tokens - num_computed_tokens
        if num_uncomputed_tokens == 0:
            return 0, False

        logger.debug(
            "NeuronDecodeBenchConnector[SCHED]: get_num_new_matched_tokens "
            "req=%s num_tokens=%d num_computed=%d returning (%d, True)",
            req_id,
            request.num_tokens,
            num_computed_tokens,
            num_uncomputed_tokens,
        )
        return num_uncomputed_tokens, True

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        """Record the request as filled, without upstream's N-1 block-range math.

        vLLM 0.30 (#54878) derives the external block range from
        ``request.num_tokens - 1`` because its scheduler reports N-1 tokens. This
        scheduler reports all N (see get_num_new_matched_tokens), so upstream's
        local-computed count becomes ``num_computed - 1`` and its range assert
        fires on every cold request (``-1 // block_size == -1``). _fill_blocks is
        a no-op on Neuron, so only the bookkeeping matters: the worker must still
        see the request in reqs_to_fill to report it finished, or the async
        request never runs.
        """
        if num_external_tokens == 0:
            return
        req_id = request.request_id
        self._pending_fills[req_id] = (
            tuple(list(group) for group in blocks.get_block_ids()),
            num_external_tokens,
        )
        self._filled_requests.add(req_id)


class NeuronDecodeBenchConnectorWorker(DecodeBenchConnectorWorker):
    """Worker side: tracks which requests are "filled". The HMA group-to-layers
    mapping is upstream's since vLLM 0.30 (#54647). The actual KV fill is a
    no-op on Neuron (see _fill_blocks)."""

    def __init__(self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"):
        super().__init__(vllm_config, kv_cache_config)
        self._filled_req_ids: set[str] = set()

    def start_fill_kv(self, metadata: DecodeBenchConnectorMetadata):
        """Fill KV and track which requests are done."""
        logger.debug(
            "NeuronDecodeBenchConnector[WORKER]: start_fill_kv reqs=%s",
            list(metadata.reqs_to_fill.keys()) if metadata.reqs_to_fill else [],
        )
        for req_id, (block_ids_per_group, num_tokens) in metadata.reqs_to_fill.items():
            logger.debug(
                "  req=%s num_tokens=%d groups=%d block_counts=%s",
                req_id,
                num_tokens,
                len(block_ids_per_group),
                [len(b) for b in block_ids_per_group],
            )
        super().start_fill_kv(metadata)
        self._filled_req_ids.update(metadata.reqs_to_fill.keys())
        logger.debug(
            "NeuronDecodeBenchConnector[WORKER]: fill complete, reporting %d done",
            len(self._filled_req_ids),
        )

    def get_finished(self) -> tuple[set[str], set[str]]:
        """Report all filled requests as finished receiving."""
        done = self._filled_req_ids.copy()
        self._filled_req_ids.clear()
        if done:
            logger.debug(
                "NeuronDecodeBenchConnector[WORKER]: get_finished returning %d recving done",
                len(done),
            )
        return set(), done

    def _fill_blocks(self, group_idx: int, block_ids: list[int], num_tokens: int):
        """No-op: we do not fill the KV cache, decode runs against whatever the
        default block allocation contains.

        Filling from host-side Python was attempted but fails with nrt_tensor_read
        errors: on Neuron the KV cache lives in device storage that the NEFF's DMA
        reads, and host-side PyTorch writes don't land in that region. (KV is
        normally written on-device from inside a compiled NEFF, e.g. the model's
        index_put_ during real prefill.)

        This is acceptable here because the benchmark measures decode *throughput*,
        which is set by the fixed-shape decode NEFF, not by KV contents. The
        resulting logits are garbage, but correctness is not checked.

        Note: ``fill_mean``/``fill_std`` from the kv_connector_extra_config are
        therefore inert — they are only read by the upstream _fill_blocks we
        override here.

        A possible alternative (not yet tried) is to fill KV on-device via a
        synthetic prefill, like sharding.py:prefill_fill_kv.
        """
        pass


class NeuronDecodeBenchConnector(DecodeBenchConnector, SupportsHMA):
    """DecodeBenchConnector adapted for Neuron: skips prefill via the scheduler,
    no-op KV fill, async scheduling, and HMA support."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: "KVConnectorRole",
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)

        from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole

        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = NeuronDecodeBenchConnectorScheduler(
                vllm_config, kv_cache_config
            )
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = NeuronDecodeBenchConnectorWorker(
                vllm_config, kv_cache_config
            )

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Report filled requests as finished receiving."""
        if self.connector_worker is not None:
            return self.connector_worker.get_finished()
        return None, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        return False, None
