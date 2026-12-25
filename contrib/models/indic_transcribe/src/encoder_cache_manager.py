# SPDX-License-Identifier: Apache-2.0
"""Scheduler encoder-cache manager that charges whole device blocks per item.

vLLM's ``EncoderCacheManager`` budgets the encoder cache in exact embeddings,
while the Neuron device cache (``EncoderCacheBlocks``) stores every item in
whole blocks of ``encoder_attention_block_size`` rows. The platform sizes the
scheduler budget as ``block_size * (num_blocks - 1)`` rows (one block is
scratch). With exact-embedding charges the device runs out of blocks before the
scheduler ever needs to evict, and the engine stops with "Encoder cache full".

This manager charges ``ceil(n / block_size) * block_size`` rows for an item of
``n`` embeddings. Then the rows charged never exceed the budget, so the blocks
in use never exceed ``num_blocks - 1``, and the scheduler evicts (and tells the
worker to free) exactly when the device needs the space. The embedding counts
the scheduler compares (``num_embeds_by_hash``) stay exact.

Enable with ``ec_manager_config={"encoder_cache_manager_cls":
"indic_transcribe_neuron.encoder_cache_manager.BlockEncoderCacheManager"}``
(``--ec-manager-config`` on ``vllm serve``).
"""

from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

DEFAULT_BLOCK_SIZE = 32


def _item_count(limit) -> int:
    """The item count of one ``limit_mm_per_prompt`` entry (an int, a dict or an object)."""
    if isinstance(limit, dict):
        return limit.get("count", 1)
    return getattr(limit, "count", limit)


def _round_up(n: int, block: int) -> int:
    return -(-n // block) * block


class BlockEncoderCacheManager(EncoderCacheManager):
    """``EncoderCacheManager`` whose slot counts are device rows in whole blocks.

    Args:
        cache_size: Budget in rows (the platform sets ``block_size * (blocks - 1)``).
        block_size: Rows per device block.
        max_items_per_request: Upper bound of encoder items per request, used to
            bound the rounding of items already scheduled for the same request.
    """

    @classmethod
    def create_manager(
        cls, *, cache_size: int, vllm_config
    ) -> "BlockEncoderCacheManager":
        enc = (vllm_config.additional_config or {}).get("encoder_neuron_config") or {}
        block = int(enc.get("encoder_attention_block_size") or DEFAULT_BLOCK_SIZE)
        limits = (
            vllm_config.model_config.multimodal_config.limit_per_prompt
            if (vllm_config.model_config.multimodal_config is not None)
            else {}
        )
        items = sum(int(_item_count(v)) for v in limits.values()) or 1
        return cls(cache_size=cache_size, block_size=block, max_items_per_request=items)

    def __init__(
        self,
        cache_size: int,
        block_size: int = DEFAULT_BLOCK_SIZE,
        max_items_per_request: int = 1,
    ):
        super().__init__(cache_size=cache_size)
        self.block_size = block_size
        self.max_items_per_request = max_items_per_request
        # mm_hash -> rows charged (whole blocks), for every hash in ``num_embeds_by_hash``.
        self.rows_by_hash: dict[str, int] = {}

    def rows(self, num_embeds: int) -> int:
        return _round_up(num_embeds, self.block_size)

    def reset(self) -> None:
        super().reset()
        self.rows_by_hash.clear()

    def can_allocate(
        self,
        request,
        input_id: int,
        encoder_compute_budget: int,
        num_embeds_to_schedule: int,
    ) -> bool:
        num_embeds = request.get_num_encoder_embeds(input_id)
        if num_embeds > encoder_compute_budget:
            return False
        # Items already scheduled for this request are given in exact embeddings;
        # each may round up by at most block_size - 1 rows.
        pending = num_embeds_to_schedule
        if pending:
            pending += (self.block_size - 1) * min(pending, self.max_items_per_request)
        need = self.rows(num_embeds) + pending
        if need <= self.num_free_slots:
            return True
        if need > self.num_freeable_slots:
            return False
        # Evict unreferenced entries, oldest first. The worker frees their blocks
        # when it receives the scheduler output (free_encoder_mm_hashes).
        while need > self.num_free_slots:
            mm_hash, rows = self.freeable.popitem(last=False)
            del self.cached[mm_hash]
            del self.num_embeds_by_hash[mm_hash]
            del self.rows_by_hash[mm_hash]
            self.freed.append(mm_hash)
            self.num_free_slots += rows
        return True

    def allocate(self, request, input_id: int) -> None:
        mm_hash = request.mm_features[input_id].identifier
        num_embeds = request.get_num_encoder_embeds(input_id)
        rows = self.rows_by_hash.setdefault(mm_hash, self.rows(num_embeds))
        assert self.num_free_slots >= rows and self.num_freeable_slots >= rows, (
            f"encoder cache: {rows} rows needed, {self.num_free_slots} free, "
            f"{self.num_freeable_slots} freeable"
        )
        super().allocate(request, input_id)
        # The base class charged the exact count; charge the rest of the blocks.
        self.num_free_slots -= rows - num_embeds
        self.num_freeable_slots -= rows - num_embeds

    def free_encoder_input(self, request, input_id: int) -> None:
        mm_hash = request.mm_features[input_id].identifier
        was_freeable = mm_hash in self.freeable
        super().free_encoder_input(request, input_id)
        if not was_freeable and mm_hash in self.freeable:
            # The base class made the entry freeable at its exact count.
            rows = self.rows_by_hash[mm_hash]
            self.num_freeable_slots += rows - self.freeable[mm_hash]
            self.freeable[mm_hash] = rows
