# SPDX-License-Identifier: Apache-2.0
"""Same-host shared-memory transport for the EPD preproc-pool->VE pixel payload.

A preproc-pool worker writes each ``MultiModalKwargsItem`` into a shared-memory object
store and returns a JSON descriptor (placed in the HTTP body); the VE reads the bytes
back from shm. Built on vLLM's ``SingleWriterShmObjectStorage`` -- the same primitive
vLLM uses for its API-server->worker mm-tensor cache.

One store per pool worker (sole writer of its segment); a VE attaches whichever segment a
descriptor names. Pool workers and VE must be co-located. ``put_item`` degrades to a
base64 blob for any item shm can't take, which the VE decodes normally.

Each shm descriptor must reach exactly one reader. The store frees its ring in FIFO
order, and it frees a slot only when the slot has as many reads as writer references.
One slot that nobody reads stops all frees after it. When the ring is full, each later
item then falls back to base64 until the Router restarts. A reader is the engine that
decodes the request, or the Router itself: ``consume_descriptors`` reads and drops the
items that no engine will read (a failed or cancelled request, or a duplicate item
that the Router does not send).
"""

from __future__ import annotations

import itertools
import json
import logging
import threading
from typing import TYPE_CHECKING, Any

from vllm.distributed.device_communicators.shm_object_storage import (
    MsgpackSerde,
    SingleWriterShmObjectStorage,
    SingleWriterShmRingBuffer,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vllm.multimodal.inputs import MultiModalKwargsItem


class _CpuMsgpackSerde(MsgpackSerde):
    """MsgpackSerde whose decoders produce plain CPU-owned tensors (no pin: the VE API
    server has no device to pin to, and we want tensors that outlive the shm slot)."""

    def __init__(self):
        import torch
        from vllm.multimodal.inputs import MultiModalKwargsItem
        from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

        self.encoder = MsgpackEncoder()
        self.tensor_decoder = MsgpackDecoder(torch.Tensor, share_mem=False)
        self.mm_decoder = MsgpackDecoder(MultiModalKwargsItem, share_mem=False)
        self.tensor_decoder.pin_tensors = False
        self.mm_decoder.pin_tensors = False
        self._mm_kwargs_item_cls = MultiModalKwargsItem


# A kwargs_data["image"] string with this prefix is a shm handle, not a base64 blob.
_TAG = "EPDSHM1:"
# Cap a single object below the ring size to leave room for metadata/msgpack framing.
_MAX_OBJECT_FRACTION = 0.5

# Makes each store key unique in this process, so each put_item takes its own slot.
_PUT_SEQ = itertools.count()

# Router side: the reader store of each segment, attached one time (consume_descriptors).
_consumer_stores: dict[str, SingleWriterShmObjectStorage] = {}
_consumer_lock = threading.Lock()


def make_writer_store(name: str, buffer_bytes: int) -> SingleWriterShmObjectStorage:
    """Create a shm object store as the WRITER (pool-worker side); ``name`` must be unique
    per worker, ``buffer_bytes`` must hold the worker's max in-flight pixel payload."""
    ring = SingleWriterShmRingBuffer(
        data_buffer_size=buffer_bytes, name=name, create=True
    )
    return SingleWriterShmObjectStorage(
        max_object_size=int(buffer_bytes * _MAX_OBJECT_FRACTION),
        n_readers=1,
        ring_buffer=ring,
        serde_class=_CpuMsgpackSerde,
        reader_lock=None,
    )


def make_reader_store(
    name: str, buffer_bytes: int, max_object_size: int
) -> SingleWriterShmObjectStorage:
    """Attach an existing shm object store as a READER (VE side) by ``name`` alone; the
    three sizing args arrive in the descriptor the writer emitted."""
    ring = SingleWriterShmRingBuffer(
        data_buffer_size=buffer_bytes, name=name, create=False
    )
    return SingleWriterShmObjectStorage(
        max_object_size=max_object_size,
        n_readers=1,
        ring_buffer=ring,
        serde_class=_CpuMsgpackSerde,
        reader_lock=threading.Lock(),
    )


def put_item(
    store: SingleWriterShmObjectStorage,
    mm_hash: str,
    item: "MultiModalKwargsItem",
) -> str:
    """Write one media item to the store; return its wire descriptor (tagged JSON).

    Each call writes a new slot with one writer reference, also for a repeated
    ``mm_hash``. A shared slot would need one read for each reference. Then an extra
    read from a failure path (that cannot tell if the engine read the item) could
    free the slot before its other user reads it. Falls back to a base64 blob
    when the store can't take the item -- ring full (``MemoryError`` after the store's
    free+retry) or item > ``max_object_size`` (``ValueError``); the VE decode path handles
    the untagged string via base64.
    """
    key = f"{mm_hash}#{next(_PUT_SEQ)}"
    try:
        address, monotonic_id = store.put(key, item)
        # A reader verifies this HMAC over (key, address, monotonic_id) before it
        # dereferences the handle.
        signature = store.get_signature(key)
    except (MemoryError, ValueError) as exc:
        from vllm_neuron.vllm.disaggregated_encoder.mm_serde_compat import (
            import_mm_serde,
        )

        mm_serde = import_mm_serde()

        logger.warning(
            "EPD shm degraded to base64 for mm_hash=%s (%s: %s) -- raise "
            "VLLM_NEURON_EPD_SHM_BUFFER_BYTES to maintain shared memory performance",
            mm_hash,
            type(exc).__name__,
            exc,
        )
        return mm_serde.encode_mm_kwargs_item(item)
    desc = {
        "name": store.ring_buffer.shared_memory.name,
        "buffer_bytes": store.ring_buffer.data_buffer_size,
        "max_object_size": store.max_object_size,
        "address": address,
        "monotonic_id": monotonic_id,
        "key": key,
        "signature": signature,
    }
    return _TAG + json.dumps(desc, separators=(",", ":"))


def is_shm_descriptor(s: str) -> bool:
    """True if a kwargs_data string is a shm descriptor (vs. a base64 blob)."""
    return isinstance(s, str) and s.startswith(_TAG)


def parse_descriptor(s: str) -> dict[str, Any]:
    """Parse a tagged descriptor string into its fields."""
    return json.loads(s[len(_TAG) :])


def _consumer_store(desc: dict[str, Any]) -> SingleWriterShmObjectStorage:
    """Attach (one time) the reader store of the segment that desc names."""
    name = desc["name"]
    store = _consumer_stores.get(name)
    if store is None:
        with _consumer_lock:
            store = _consumer_stores.get(name)
            if store is None:
                store = make_reader_store(
                    name, desc["buffer_bytes"], desc["max_object_size"]
                )
                _consumer_stores[name] = store
    return store


class StaleSlotError(Exception):
    """The slot of a descriptor holds another item now.

    This is the one expected failure of a drop read: after a failed VE POST the
    VE can have read the item already, and the writer can then free the slot and
    use it again.
    """


def _count_read(store: SingleWriterShmObjectStorage, desc: dict[str, Any]) -> None:
    """Count one read of the slot that desc names, without a deserialize.

    store.get() deserializes the item (MBs of pixels) before it counts the read.
    If an engine read the slot too, the writer can free and use the slot again
    in that time, and the count then goes to the next item of the slot. This
    function does the same checks and count as get() in microseconds, so that
    window is very small.
    """
    address, monotonic_id = desc["address"], desc["monotonic_id"]
    store.verify_signature(desc["key"], address, monotonic_id, desc["signature"])
    with store.ring_buffer.access_buf(address) as (data_view, (slot_id, _)):
        if slot_id != monotonic_id:
            raise StaleSlotError(
                f"shm slot {address} holds item {slot_id}, not {monotonic_id}"
            )
        with _consumer_lock:
            store.increment_reader_flag(data_view[: store.flag_bytes])


def consume_descriptors(descriptors: "Iterable[str | None]") -> int:
    """Count one read of each shm item that no engine will read. Never raises.

    The read lets the writer free the slot. A base64 blob or None needs
    nothing. A stale descriptor (its slot is free and in use again) fails the
    slot check, so it changes nothing, and it is logged at debug level. Every
    other failure (a bad signature, a store error) can leave the ring stuck, so
    it is logged as a warning. An extra read of a slot that an engine read too
    only adds to its read count.

    Returns:
        The number of items that this call read.
    """
    consumed = 0
    for descriptor in descriptors:
        if not is_shm_descriptor(descriptor):
            continue
        try:
            desc = parse_descriptor(descriptor)
            _count_read(_consumer_store(desc), desc)
            consumed += 1
        except StaleSlotError as exc:  # an engine read the item already
            logger.debug("EPD shm: the Router did not read a staged item: %s", exc)
        except Exception:  # noqa: BLE001 - never raise, but do not hide it
            logger.warning(
                "EPD shm: the Router could not count the read of a staged item, "
                "so the ring can stop freeing",
                exc_info=True,
            )
    return consumed
