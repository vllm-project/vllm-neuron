# SPDX-License-Identifier: Apache-2.0
"""Encoder execution of the V2 Neuron model runner.

Run the encoder for the scheduled items that are not cached yet, and build the
encoder operands of a single-request prefill window: the cache buffer and the
cache slot that each batch position reads.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any

import torch

from vllm_neuron.metrics import (
    DEVICE_ENCODER_CACHE_MISSES,
    DEVICE_ENCODER_CACHE_QUERIES,
)

from .encoder_cache import NeuronEncoderCache


def build_encoder_neuron_config(vllm_config: Any) -> Any | None:
    """Build the encoder Neuron configuration of a multimodal model.

    Read ``additional_config["encoder_neuron_config"]``, resolve its tensor
    and data parallel degrees for the world size, and set the EPD
    construction role. Return ``None`` when the configuration has no encoder
    section, for example a text-only run of a multimodal model.

    Args:
        vllm_config: The vLLM configuration.

    Returns:
        The resolved ``EncoderNeuronConfig``, or ``None``.

    Example:
        >>> cfg = build_encoder_neuron_config(vllm_config)  # doctest: +SKIP
        >>> cfg.mm_encoder_only  # doctest: +SKIP
        False
    """
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        return None
    encoder_config_dict = additional.get("encoder_neuron_config")
    if encoder_config_dict is None:
        return None
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    encoder_neuron_config = EncoderNeuronConfig.from_dict(encoder_config_dict)
    encoder_neuron_config.resolve_tp_dp(vllm_config.parallel_config.world_size)
    encoder_neuron_config.set_construction_role(
        getattr(vllm_config.model_config, "multimodal_config", None), additional
    )
    from vllm_neuron.utils.mm_utils import set_pixel_norm

    set_pixel_norm(encoder_neuron_config, vllm_config.model_config)
    return encoder_neuron_config


class NeuronEncoderRunner:
    """Run the encoder and build the encoder operands of prefill steps.

    Args:
        model: The loaded model. It implements ``embed_multimodal``.
        encoder_cache: The on-device encoder cache.
        enable_timing: Record the encoder time of each request.
        ec_connector: The EC transfer hooks of an EPD pool, or ``None``. A
            consumer's prefill waits for its NIXL reads before it reads the
            cache.

    Example:
        >>> runner = NeuronEncoderRunner(model, cache)  # doctest: +SKIP
        >>> runner.execute_mm_encoder(scheduler_output)  # doctest: +SKIP
    """

    def __init__(
        self,
        model: Any,
        encoder_cache: NeuronEncoderCache,
        enable_timing: bool = False,
        ec_connector: Any = None,
    ):
        self.model = model
        self.encoder_cache = encoder_cache
        self.enable_timing = enable_timing
        self.ec_connector = ec_connector
        self._encoder_timing: dict[str, Any] = {}
        self._encoder_timing_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Encoder execution.
    # ------------------------------------------------------------------
    @contextmanager
    def _timed_encoder_call(self, req_ids: list[str]):
        if not self.enable_timing:
            yield
            return
        from vllm.v1.worker.utils import EncoderTimingStats

        start = time.perf_counter()
        try:
            yield
        finally:
            group = set(req_ids)
            per_request = (time.perf_counter() - start) / max(len(group), 1)
            with self._encoder_timing_lock:
                for req_id in group:
                    stats = self._encoder_timing.setdefault(
                        req_id, EncoderTimingStats()
                    )
                    stats.encoder_forward_secs += per_request
                    stats.num_encoder_calls += 1

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        """Return the per-request encoder timing, then clear it.

        Returns:
            A mapping from request ID to its timing dictionary.

        Example:
            >>> runner.get_encoder_timing_stats()  # doctest: +SKIP
            {'req-0': {'encoder_forward_secs': 0.21, 'num_encoder_calls': 1}}
        """
        with self._encoder_timing_lock:
            stats = {r: s.to_dict() for r, s in self._encoder_timing.items()}
            self._encoder_timing.clear()
            return stats

    @torch.no_grad()
    def execute_mm_encoder(self, scheduler_output: Any) -> None:
        """Encode the scheduled items that are not in the cache yet.

        Forked from ``NeuronModelRunner._execute_mm_encoder``. The model
        allocates the cache blocks of each item and the encoder graph writes
        the embeddings into the cache buffer on the device. The grad mode must
        match the mode of the encoder warmup.

        Args:
            scheduler_output: The scheduler output of this step.

        Example:
            >>> runner.execute_mm_encoder(scheduler_output)  # doctest: +SKIP
        """
        scheduled = getattr(scheduler_output, "scheduled_encoder_inputs", None)
        if not scheduled:
            return
        from vllm.multimodal.utils import group_and_batch_mm_kwargs

        blocks = self.encoder_cache.blocks
        items: list[tuple[str, str, Any, str]] = []
        for req_id, input_ids in scheduled.items():
            features = self.encoder_cache.mm_features[req_id]
            for mm_input_id in input_ids:
                feature = features[mm_input_id]
                if feature.data is None:
                    continue
                items.append(
                    (feature.identifier, feature.modality, feature.data, req_id)
                )
        if not items:
            return

        # A prompt_embeds item is already in the embedding space. Store it in
        # the cache directly. The prefill gather reads it like an encoder item.
        encoder_items = []
        for mm_hash, modality, data, req_id in items:
            if modality == "prompt_embeds":
                blocks.put(mm_hash, data["embedding"].data)
            else:
                encoder_items.append((mm_hash, modality, data, req_id))
        if not encoder_items:
            return

        DEVICE_ENCODER_CACHE_QUERIES.inc(len(encoder_items))
        uncached = [i for i in encoder_items if not blocks.contains(i[0])]
        if not uncached:
            return
        DEVICE_ENCODER_CACHE_MISSES.inc(len(uncached))

        uncached_kwargs = [(modality, data) for _, modality, data, _ in uncached]
        cursor = 0
        for _modality, num_items, kwargs_batch in group_and_batch_mm_kwargs(
            uncached_kwargs
        ):
            batch = uncached[cursor : cursor + num_items]
            cursor += num_items
            batch_hashes = [mm_hash for mm_hash, _, _, _ in batch]
            with self._timed_encoder_call([req_id for _, _, _, req_id in batch]):
                self.model.embed_multimodal(
                    encoder_cache=blocks,
                    mm_hashes=batch_hashes,
                    **kwargs_batch,
                )
            for mm_hash in batch_hashes:
                blocks.mark_written(mm_hash)
        self.encoder_cache.update_occupancy_gauges()

    # ------------------------------------------------------------------
    # Prefill operands.
    # ------------------------------------------------------------------
    def synthetic_prefill_operands(
        self, num_tokens: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build encoder operands that read nothing, for warmup and tracing.

        Every slot is ``num_blocks * block_size``, the text-position value
        that the merge skips. On a ``meta`` device, build a buffer with the
        shape and dtype of the real buffer, because the trace pool requires
        every input on ``meta``.

        Args:
            num_tokens: Token width of the prefill graph.
            device: Device of the synthetic step operands.

        Returns:
            The encoder buffer and the ``[num_tokens]`` int32 slot mapping.

        Example:
            >>> buf, slots = runner.synthetic_prefill_operands(1024, device)  # doctest: +SKIP
        """
        blocks = self.encoder_cache.blocks
        if torch.device(device).type == "meta":
            buffer = torch.empty(
                blocks.buffer.shape, dtype=blocks.buffer.dtype, device=device
            )
            index_device = device
        else:
            buffer = blocks.buffer
            index_device = blocks.buffer.device
        slot_mapping = torch.full(
            (num_tokens,),
            blocks.num_blocks * blocks.block_size,
            dtype=torch.int32,
            device=index_device,
        )
        return buffer, slot_mapping

    def prefill_operands(
        self,
        req_id: str | None,
        num_computed: int,
        num_scheduled: int,
        num_tokens: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the encoder operands of one single-request prefill step.

        Forked from ``NeuronModelRunner._gather_mm_embeddings`` for the V2
        single-request prefill. Find the cached items that overlap the
        scheduled window ``[num_computed, num_computed + num_scheduled)`` and
        map each batch position to the flat cache row it reads, like the KV
        cache ``slot_mapping``. A text position holds ``num_blocks *
        block_size``, which the merge skips. A video item has a sparse
        ``is_embed`` mask: its cached rows go to the masked positions only.

        Raise when a scheduled item that overlaps the window is not in the
        cache, or holds a wrong token count. A video item whose part in the
        window holds only marker tokens needs no cache rows, so the check skips
        it, as the upstream runner does. The model must never run with
        unfilled placeholder tokens. On an EC consumer, first wait for this
        step's NIXL reads, and report a missing or invalid item as a failed
        read.

        Args:
            req_id: Request ID of the prefill row, or ``None`` for a
                synthetic row.
            num_computed: Computed-token count at the window start.
            num_scheduled: Scheduled token count of the window.
            num_tokens: Token width of the prefill graph.
            device: Device of the step operands.

        Returns:
            The encoder buffer and the ``[num_tokens]`` int32 slot mapping.

        Raises:
            ECLoadFailure: If a read of an EC consumer failed, or left an
                item missing or invalid.
            EncoderCacheReadError: If a scheduled item is missing or invalid.

        Example:
            >>> buf, slots = runner.prefill_operands("r0", 0, 512, 1024, dev)  # doctest: +SKIP
        """
        from vllm_neuron.vllm.worker.neuron_ec_connector_model_runner_mixin import (
            ECLoadFailure,
            EncoderCacheReadError,
        )
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            encoder_cache_item_rows,
        )

        cache = self.encoder_cache.blocks
        features = (
            self.encoder_cache.mm_features.get(req_id, []) if req_id is not None else []
        )
        if not features:
            return self.synthetic_prefill_operands(num_tokens, device)

        # A request without features has no remote items, so only a request
        # with features waits for the reads.
        ec = self.ec_connector
        if ec is not None and ec.is_consumer:
            failed = ec.wait_for_load()
            if failed:
                raise ECLoadFailure(failed)

        block_size = cache.block_size
        # Per-item (rows, positions) chunks, concatenated after the loop.
        row_chunks: list[torch.Tensor] = []
        position_chunks: list[torch.Tensor] = []
        missed: list[tuple[str, str]] = []
        expected_embed_positions = 0
        window_end = num_computed + num_scheduled

        for feature in features:
            mm_start = feature.mm_position.offset
            mm_length = feature.mm_position.length
            mm_end = mm_start + mm_length
            if mm_end <= num_computed or mm_start >= window_end:
                continue

            overlap_start = max(mm_start, num_computed)
            overlap_end = min(mm_end, window_end)
            tensor_start = overlap_start - mm_start
            tensor_end = overlap_end - mm_start
            batch_start = overlap_start - num_computed

            is_embed = feature.mm_position.is_embed
            embeds_start = embeds_end = 0
            if is_embed is not None:
                # Video: marker and timestamp tokens interleave the embedding
                # runs, so the cached rows map to scattered batch positions.
                embeds_start, embeds_end = (
                    feature.mm_position.get_embeds_indices_in_range(
                        tensor_start, tensor_end
                    )
                )
                embeds_start, embeds_end = int(embeds_start), int(embeds_end)
                if embeds_start == embeds_end:
                    # Only marker tokens are in this window. The scheduler
                    # does not encode the item for such a window, so the item
                    # can be absent from the cache.
                    continue

            mm_hash = feature.identifier
            item_block_ids = cache.get_block_ids(mm_hash)
            tokens_per_block = cache.get_tokens_per_block(mm_hash)
            if item_block_ids is None or tokens_per_block is None:
                missed.append(
                    (
                        mm_hash,
                        f"not-resident (mm_start={mm_start}, mm_length={mm_length}, "
                        f"num_computed={num_computed}, num_scheduled={num_scheduled})",
                    )
                )
                continue
            expected_item_tokens = (
                int(is_embed.sum()) if is_embed is not None else mm_length
            )
            num_tokens_err = cache.check_num_tokens(mm_hash, expected_item_tokens)
            if num_tokens_err is not None:
                missed.append((mm_hash, num_tokens_err))
                continue

            seq_pos = None
            if is_embed is not None:
                window_mask = is_embed[tensor_start:tensor_end]
                seq_pos = torch.arange(
                    batch_start, batch_start + (overlap_end - overlap_start)
                )[window_mask]
                expected_embed_positions += int(seq_pos.shape[0])
            else:
                expected_embed_positions += overlap_end - overlap_start

            # Row k of item_rows holds the item's k-th cached embedding. Slice
            # the rows this window needs: for a video the in-window is_embed
            # rows (mapped to seq_pos), for an image the contiguous overlap.
            item_rows = encoder_cache_item_rows(
                item_block_ids, tokens_per_block, block_size
            )
            if seq_pos is not None:
                row_chunks.append(item_rows[embeds_start:embeds_end])
                position_chunks.append(seq_pos)
            else:
                row_chunks.append(item_rows[tensor_start:tensor_end])
                position_chunks.append(
                    torch.arange(batch_start, batch_start + (tensor_end - tensor_start))
                )

        rows = (
            torch.cat(row_chunks) if row_chunks else torch.empty(0, dtype=torch.int64)
        )
        gathered_positions = (
            torch.cat(position_chunks)
            if position_chunks
            else torch.empty(0, dtype=torch.int64)
        )
        # Every scheduled embedding position must get a cache row.
        filled = int(rows.numel())
        if filled != expected_embed_positions or gathered_positions.numel() != filled:
            missed.append(
                (
                    "<post-gather>",
                    f"unfilled scheduled multimodal tokens: wrote {filled} rows "
                    f"({gathered_positions.numel()} positions) != expected "
                    f"{expected_embed_positions}",
                )
            )
        if missed:
            # On an EC consumer a missing item is a failed transfer. The
            # synthetic post-gather entry is an internal inconsistency that a
            # retry cannot fix, so it stays an EncoderCacheReadError.
            real_hashes = {h for h, _ in missed if not h.startswith("<")}
            if ec is not None and ec.is_consumer and real_hashes:
                raise ECLoadFailure(real_hashes)
            raise EncoderCacheReadError(
                missed,
                f"req_id={req_id}, num_tokens={num_tokens}; cache state: "
                f"active_blocks={cache.num_active_blocks}, "
                f"free_blocks={cache.num_free_blocks}, "
                f"held_blocks={cache.num_held_blocks}",
            )

        # int32 matches the NKI indirect-DMA address pattern, so the graph has
        # no on-device cast.
        slot_mapping = torch.full(
            (num_tokens,), cache.num_blocks * block_size, dtype=torch.int32
        )
        slot_mapping[gathered_positions] = rows.to(torch.int32)
        return cache.buffer, slot_mapping.to(cache.buffer.device)
