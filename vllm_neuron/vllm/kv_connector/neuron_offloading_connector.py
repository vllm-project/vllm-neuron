# SPDX-License-Identifier: Apache-2.0
"""CPU KV offloading on Neuron (llm-d tiered-prefix-cache path).

Upstream's ``OffloadingConnector`` cannot be used as-is on Neuron:

1. ``OffloadingConnectorWorker.register_kv_caches`` canonicalizes each layer
   into ONE ``(num_blocks, page_size_bytes)`` region and asserts
   ``cache.shape[0] % num_blocks == 0``. Neuron registers the full
   ``(2, num_blocks, num_kv_heads, block_size, head_size)`` tensor, so
   ``shape[0] == 2`` and the assert fails. Same root cause the NIXL path
   already solves by registering two regions per layer (K slab, V slab).
2. ``CPUOffloadingSpec.get_worker`` rejects any non CUDA-alike / XPU platform,
   and its worker uses CUDA streams, ``ops.swap_blocks_batch`` and
   ``cudaHostRegister``, none of which exist on Neuron.

The user-facing configuration stays identical to llm-d's guide
(``kv_connector: OffloadingConnector``); ``platform.py`` redirects to the
Neuron subclasses here, exactly as ``NixlConnector`` is redirected.

Transfers are synchronous ``Tensor.copy_`` calls on the worker main thread.
Measured bandwidth depends only on bytes per call (~0.6 GiB/s at one 8 KiB
block, ~12.5 GiB/s at 4 MiB), so runs of blocks that are contiguous on the
device are copied in one call through a staging buffer rather than one call per
block.

Ordering against in-flight executions, and why the runner is involved:

* Every output tensor of one graph execution, the sampled tokens and the KV it
  writes alike, carries the same completion future. A device->host ``copy_``
  of KV waits on that future, so a store never reads KV the graph has not
  finished writing. A host->device ``copy_`` does NOT wait (it is synchronous
  once issued), so a load must first wait for any execution that may still
  write the destination blocks.
* libtorchneuron supports only ONE waiter per in-flight execution: each waiter
  registers its own eventfd with the runtime and the runtime keeps only the
  last registration, so the earlier waiter blocks in ``read()`` forever. With
  async scheduling the executor's output thread is already waiting on the
  in-flight step's sampled tokens, so an eager copy on the main thread that
  waits on the same execution deadlocks one of the two threads.
* Therefore, on any step that will copy, the runner's registered drain first
  reads the in-flight step's async output back on the main thread (through the
  output's own lock, so the output thread then reuses the result instead of
  waiting). After that no execution is in flight when the copies start. Loads
  started after this step's graph was submitted (MRv2 starts async loads in
  ``post_forward``) additionally wait for that graph via ``_await_kv_writers``;
  the output thread is not waiting on it yet at that point, so it is the only
  waiter.

When libtorchneuron supports multiple waiters per execution, the drain can go
and the copies can move to a dedicated transfer thread.

The async copy mode (``"xfer_mode": "async"`` in ``kv_connector_extra_config``)
instead moves blocks with libtorch-neuronx-lite's ``async_tensor_transfer_*`` ops
(no ``Await``, no drain). The code calls this implementation nrta. A job is held until every graph
submitted before it was queued is known complete (``READBACK_GATE``): the runner
counts each step's graph submission, and reading back an async output proves
every graph submitted before that output was created has finished. Waiting
only for the newest async output is not enough: an output is created after its
graph is submitted, and a load queued in between would land while that graph
runs, which may still write the destination blocks.

A load may still land while graphs submitted after it was queued run. That is
safe because those graphs do not reference the load's blocks (the request is
waiting for them) and every KV write a graph makes touches only the slots it
writes; the segmented-prefill write in ``qkv_proj`` and the explicit packed-FP8
prefill K write both write in place. A graph that copied a whole KV layer out
and wrote it back would overwrite such a load with the old content. Packed-FP8
decode buckets that fall back to the un-swizzled kernel still do that for the K
layer, so a load that lands while such a graph runs is lost.
Stores only read blocks.

nrta mode therefore needs async scheduling (every counted graph gets an async
output) and no speculative decoding (the draft graph is not counted).

A job is one transfer: one copy per KV cache group, each moving that group's
(device, host) block pairs for every region of the group. The library merges
blocks that are consecutive on both the device and the host side into one DMA,
in the order it is given. vLLM frees a request's blocks in reverse, so the pairs
are sorted by device block first (the copy does not depend on their order);
otherwise almost no run merges and a GPT-OSS-120B block costs 36 DMAs of 4 KiB.

Sorted by device block, the host blocks are often not consecutive (a request's
device blocks come out of the free queue descending while fresh host blocks
ascend), and the library would move such a run block by block. A device run of
at least ``_NRTA_STAGE_MIN_BLOCKS`` blocks whose host blocks are not consecutive
goes through a host staging buffer instead: its own copy whose host side is the
staging rows, so it is one DMA per region. A load gathers into the rows before
its submit; a store scatters out of them once finish reports it landed.

Submits and completion polls run on each worker's own transfer thread.
Readbacks, which arrive on the executor's output thread, only wake it, so a
large store does not delay the step's output. The ops never ``Await`` an
execution; their only runtime wait, on a full DMA queue, registers an eventfd
on the transfer's own newest sequence, and one
submitting thread per worker keeps it the only waiter.

The library has no worker thread: it issues DMAs and observes their completion
only inside transfer op calls, and each call advances at most a small fixed
budget (256 steps or 1 ms). So while any job is in flight the transfer thread
stays inside ``finish`` on its oldest transfer, for up to
``_NRTA_FINISH_WAIT_MS`` per pass, instead of sleeping between nonblocking
checks; the call releases the GIL while it waits.

The library DMAs into host memory after the submit call returns and does not
lock the pages, so they are page-locked (``mlock``): a fixed staging arena at
startup, and the host tier once warmup is done (``populate_host_tier``). The
startup check covers ``RLIMIT_MEMLOCK`` for both.

Failures: a job that fails once every DMA it issued has ended, or before it
issued any, is reported failed. A failed load is a late cache miss. Under
``kv_load_failure_policy=recompute``, vLLM computes the tokens instead (see
``NeuronOffloadingConnectorWorker.get_finished`` for how it is reported). The
request's next lookup takes no host hit, so a load that keeps failing is not
retried (``NeuronOffloadingConnector._failed_load_requests``). A
failed store's host blocks are dropped, and a running request stores them again.
Both are counted (``vllm:kv_offload_load_failures``,
``vllm:kv_offload_store_failures``). A transfer whose completion can no longer be
observed may still write its blocks: for a load those are device blocks, which
the scheduler then never hands out again; for a store they are host blocks, so
the worker raises instead of reporting it. A flush ``wait`` gives up on jobs that
make no progress for ``async_flush_timeout_s`` (see
``NeuronCPUOffloadingWorker.wait``), and a job not finished
``async_load_timeout_s`` or ``async_store_timeout_s`` after it was queued is given
up without blocking a step (``_nrta_sweep_deadlines``).

``"verify": true`` in ``kv_connector_extra_config`` is a debug check of both
copy paths: once a job
has landed, every block it copied is read back from HBM with ``Tensor.cpu`` and
compared, byte for byte, with its host block. A store's host block must equal
its HBM source, and a load's HBM block must equal its host source. In sync mode
the check follows the copy. In nrta mode a landed job is held, and the runner's
thread checks it at its next copy hook, after draining the in-flight output (on
every step, so every rank makes the same drain decision), or inside ``wait``.
A job is reported finished only after its check, so its device blocks stay
allocated and its host blocks stay pinned until then.

``"verify_host_hash": true`` is a lighter debug check that reads host memory only.
When a store completes, the worker records a CRC-32 of each host row that the
store wrote. When a load completes, the worker compares each host row that the
load read with that record. So a host block that changes between its store and a
later load is counted. The check reads no device block and drains nothing, so in
nrta mode the copies keep the order and timing of production. It does not show a
copy that moved the wrong device block: ``verify`` shows that.
"""

import contextlib
import ctypes
import dataclasses
import errno
import fcntl
import functools
import json
import mmap
import os
import resource
import socket
import stat
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import AttentionSpec, UniformTypeKVCacheSpecs
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingCounterMetadata,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec


logger = init_logger(__name__)

DEFAULT_STAGING_BUFFER_BYTES = 8 << 20
DEFAULT_HOST_MEMORY_SAFETY_FRACTION = 0.8

try:  # libtorch_neuronx_lite is the eager Neuron runtime shim
    from libtorch_neuronx_lite import _neuron_synchronize as _NEURON_SYNCHRONIZE
except ImportError:  # keep the module importable off-device (CPU unit tests)
    _NEURON_SYNCHRONIZE = None

# The copy modes a worker runs. The async mode is implemented with
# libtorch-neuronx-lite's async_tensor_transfer_* ops (nrta in the code). The name
# says what the mode does, so another implementation can replace nrta under it.
_XFER_MODES = ("sync", "async")
_NRTA_OPS = (
    "async_tensor_transfer_offload",
    "async_tensor_transfer_prefetch",
    "async_tensor_transfer_finish",
    "async_tensor_transfer_status",
)
# Index of the transfer's DMA count in async_tensor_transfer_status's result.
_NRTA_STATUS_TOTAL_DMAS = 4
# The token async_tensor_transfer_finish raises with when the runtime can no longer
# report whether the transfer's DMAs have completed; any other error from finish
# means every DMA it accepted has completed.
_NRTA_UNOBSERVABLE = "TRANSFER_UNOBSERVABLE"
# Device runs at least this long whose host blocks are not consecutive are staged;
# for a shorter run the host copy costs more than the DMAs it saves.
_NRTA_STAGE_MIN_BLOCKS = 4
# Page-locked host arena per worker for staged runs. A job whose staged rows do not
# fit in the free part moves those runs without staging (one DMA per run).
DEFAULT_NRTA_STAGING_BYTES = 512 << 20
_STAGING_ALIGN_BYTES = 4096
# A flush wait() that sees no job finish for this long gives up on the rest: an
# unsubmitted job is dropped, a submitted one is drained (see wait). A flush blocks
# the step of every rank, and a healthy one waits for one readback plus a few MiB.
DEFAULT_NRTA_FLUSH_TIMEOUT_S = 10.0
# A job not finished this long after it was queued is given up without blocking a
# step (see _nrta_sweep_deadlines): a load is computed instead, a store dropped.
# These bound the jobs no flush waits on: every load, and stores of live blocks.
DEFAULT_NRTA_LOAD_TIMEOUT_S = 30.0
DEFAULT_NRTA_STORE_TIMEOUT_S = 60.0
# How long a submitted transfer that was given up gets to drain.
_NRTA_DRAIN_TIMEOUT_MS = 5000
# How long wait() then gives the transfer thread to retire those jobs.
_NRTA_EXPIRE_GRACE_S = 30.0
_NRTA_POLL_S = 0.0005
# Longest a transfer-thread pass waits in finish on its oldest in-flight
# transfer. The library makes progress only during the call, so this bounds how
# late the thread notices a new job or an opened gate, not the copy speed.
_NRTA_FINISH_WAIT_MS = 2
# The transfer thread re-checks the queue this often when it has no DMA in
# flight and nobody woke it; every enqueue and readback wakes it anyway.
_NRTA_IDLE_WAIT_S = 1.0
_NRTA_JOIN_TIMEOUT_S = 5.0
_STALL_WARNING_S = 30.0
# Byte check (``verify``) counters: blocks checked, and blocks with a byte
# that differs, per direction.
_VERIFY_COUNTS = ("store_blocks", "store_differ", "load_blocks", "load_differ")
# Store totals are logged at most this often; every load and mismatch logs them.
_VERIFY_LOG_S = 60.0
# Mismatching (region, device block, host block) entries logged per job.
_VERIFY_LOG_ENTRIES = 8
# Host block check (``verify_host_hash``) counters: host blocks that a store
# hashed, host blocks that a load checked, and the checked blocks whose hash
# differs or that have no hash.
_HOST_HASH_COUNTS = ("stored", "checked", "differ", "missing")
# Executors that, with a KV connector, have every rank reply to execute_model (and
# so read its async output back on its own output thread).
_NRTA_EXECUTORS = ("mp", "ray", "external_launcher")
# Counters of failed transfers, one per job however many ranks fail it (see
# NeuronCPUOffloadingSpec.build_metric_definitions).
LOAD_FAILURES_METRIC = "vllm:kv_offload_load_failures"
STORE_FAILURES_METRIC = "vllm:kv_offload_store_failures"


@dataclass
class NeuronOffloadingWorkerMetadata(OffloadingWorkerMetadata):
    """``OffloadingWorkerMetadata`` that also names the jobs a rank failed.

    A store counts as failed once any rank fails it: its host blocks may hold a
    partial copy, so the scheduler drops them instead of marking them stored.
    ``failed_loads`` feeds the failure counter. ``quarantined_blocks`` are the
    device blocks of loads whose DMAs may still be running: the scheduler never
    hands them out again (``NeuronOffloadingConnector._quarantine``).
    """

    failed_stores: set[int] = field(default_factory=set)
    failed_loads: set[int] = field(default_factory=set)
    quarantined_blocks: set[int] = field(default_factory=set)

    def aggregate(self, other):
        merged = super().aggregate(other)
        return NeuronOffloadingWorkerMetadata(
            completed_jobs=merged.completed_jobs,
            transfer_stats=merged.transfer_stats,
            failed_stores=self.failed_stores | getattr(other, "failed_stores", set()),
            failed_loads=self.failed_loads | getattr(other, "failed_loads", set()),
            quarantined_blocks=self.quarantined_blocks
            | getattr(other, "quarantined_blocks", set()),
        )


def _requested_xfer_mode(extra_config: dict | None = None) -> str:
    """The copy mode asked for: ``auto`` (the default), ``sync`` or ``async``.

    It is ``xfer_mode`` in ``kv_connector_extra_config``. The platform writes the
    mode it resolved there (``resolve_xfer_mode``), so every process copies the
    same way.
    """
    value = (extra_config or {}).get("xfer_mode", "auto")
    mode = str(value).strip().lower()
    if mode not in ("auto", *_XFER_MODES):
        raise ValueError(
            f"kv_connector_extra_config.xfer_mode={value!r} is not one of auto, "
            f"{', '.join(_XFER_MODES)}"
        )
    return mode


def _config_flag(extra_config: dict | None, name: str) -> bool:
    """A boolean option of ``kv_connector_extra_config``; False when it is not set.

    Example:
        >>> _config_flag({"verify": "true"}, "verify")
        True
    """
    value = (extra_config or {}).get(name)
    if value is None or isinstance(value, bool):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("", "0", "false", "no", "off"):
        return False
    raise ValueError(
        f"kv_connector_extra_config.{name}={value!r} is not a boolean; use true or false"
    )


def _xfer_mode(extra_config: dict | None = None) -> str:
    """The copy mode a worker runs: ``sync`` or ``async``.

    ``auto`` left unresolved (the platform did not see the configuration) is
    ``sync``, which runs everywhere.
    """
    mode = _requested_xfer_mode(extra_config)
    return "sync" if mode == "auto" else mode


def _missing_nrta_ops() -> list[str]:
    """The ``torch.ops.neuron`` transfer ops of the async mode that are not registered."""
    try:
        import libtorch_neuronx_lite  # noqa: F401  (registers torch.ops.neuron)
    except ImportError:
        pass
    ops = torch.ops.neuron
    return [name for name in _NRTA_OPS if not hasattr(ops, name)]


def resolve_xfer_mode(vllm_config, extra_config: dict) -> tuple[str, str]:
    """Pick the copy mode of one offloading connector, and say why.

    An explicit ``sync`` or ``async`` is kept. ``auto``, the default, picks
    ``async`` when every condition of its readback gate holds,
    and ``sync`` otherwise: async scheduling, no speculative decoding, one
    pipeline stage, an executor on which every rank reads its outputs back, the
    libtorch-neuronx-lite transfer ops, and a lock limit that covers what a rank
    page-locks (its share of ``cpu_bytes_to_use``).

    Example:
        >>> resolve_xfer_mode(vllm_config, {"xfer_mode": "sync"})  # doctest: +SKIP
        ('sync', 'requested')
    """
    requested = _requested_xfer_mode(extra_config)
    if extra_config.get("spec_name") == "NeuronTieringOffloadingSpec":
        if requested == "async":
            raise ValueError(
                "xfer_mode=async does not support secondary tiers "
                "(TieringOffloadingSpec): the host tier is then a strided shared "
                "region, which the async copy mode does not support. Set xfer_mode "
                "to auto or sync in kv_connector_extra_config"
            )
        parallel_config = getattr(vllm_config, "parallel_config", None)
        nnodes = getattr(parallel_config, "nnodes_within_dp", 1) or 1
        if nnodes > 1:
            raise ValueError(
                "CPU KV offloading with secondary tiers (TieringOffloadingSpec) runs "
                f"on one node only; got nnodes_within_dp={nnodes}. Its host tier is a "
                "file in the node's /dev/shm"
            )
        pp_size = getattr(parallel_config, "pipeline_parallel_size", 1) or 1
        if pp_size > 1:
            raise ValueError(
                "CPU KV offloading with secondary tiers (TieringOffloadingSpec) does "
                f"not support pipeline parallelism; got pipeline_parallel_size={pp_size}"
            )
        return "sync", "secondary tiers copy in sync mode only"
    if requested != "auto":
        return requested, "requested"
    reasons = []
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if not getattr(scheduler_config, "async_scheduling", False):
        reasons.append("async scheduling is off")
    if getattr(vllm_config, "speculative_config", None) is not None:
        reasons.append("speculative decoding is on")
    parallel_config = getattr(vllm_config, "parallel_config", None)
    pp_size = getattr(parallel_config, "pipeline_parallel_size", 1) or 1
    tp_size = getattr(parallel_config, "tensor_parallel_size", 1) or 1
    if pp_size > 1:
        reasons.append(f"pipeline_parallel_size={pp_size}")
    backend = getattr(parallel_config, "distributed_executor_backend", None)
    world_size = getattr(parallel_config, "world_size", tp_size * pp_size) or 1
    if world_size > 1 and backend is not None and backend not in _NRTA_EXECUTORS:
        reasons.append(f"distributed_executor_backend={backend!r}")
    missing = _missing_nrta_ops()
    if missing:
        reasons.append(f"this libtorch-neuronx-lite lacks {', '.join(missing)}")
    budget = extra_config.get("cpu_bytes_to_use")
    if budget:
        staging = int(
            extra_config.get("async_staging_bytes", DEFAULT_NRTA_STAGING_BYTES)
        )
        shortfall = _memlock_shortfall(int(budget) // (tp_size * pp_size) + staging)
        if shortfall:
            reasons.append(shortfall)
    if reasons:
        return "sync", "; ".join(reasons)
    return "async", "every condition of the async readback gate holds"


class _ReadbackGate:
    """Per-process order between runner graph submissions, async-output
    readbacks, and nrta DMA.

    Runners call ``note_graph_submit`` right before a step's forward,
    ``note_created`` when they build that step's async output, and
    ``note_readback`` once an output is materialized. The device runs graphs in
    submission order, so a readback proves complete every graph submitted
    before that output was created: ``done_graph`` is the newest such graph
    count, ``done_prefix`` the newest output seq read back.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._created = -1
        self.done_prefix = -1
        self._graphs = -1
        self.done_graph = -1
        # (output seq, graphs submitted when it was created), oldest first;
        # popped on readback, so it holds only outputs not yet read back.
        self._seq_graphs: deque[tuple[int, int]] = deque()
        self._listeners: list[Callable[[], None]] = []

    def note_graph_submit(self) -> int:
        with self._lock:
            self._graphs += 1
            return self._graphs

    def graphs(self) -> int:
        with self._lock:
            return self._graphs

    def note_created(self) -> int:
        with self._lock:
            self._created += 1
            self._seq_graphs.append((self._created, self._graphs))
            return self._created

    def current(self) -> int:
        with self._lock:
            return self._created

    def note_readback(self, seq: int | None) -> None:
        if seq is None:
            return
        with self._lock:
            self.done_prefix = max(self.done_prefix, seq)
            # Outputs up to seq are complete too (device order), whether or not
            # their own readback has been reported yet.
            while self._seq_graphs and self._seq_graphs[0][0] <= seq:
                _, graph = self._seq_graphs.popleft()
                self.done_graph = max(self.done_graph, graph)
            listeners = list(self._listeners)
        for listener in listeners:
            listener()

    def add_listener(self, listener: Callable[[], None]) -> None:
        with self._lock:
            self._listeners.append(listener)

    def remove_listener(self, listener: Callable[[], None]) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)


READBACK_GATE = _ReadbackGate()


@dataclass
class _NrtaJob:
    job_id: int
    to_host: bool
    # (group index, device block ids, host block ids), groups with blocks only
    groups: list[tuple[int, list[int], list[int]]]
    # Newest async output seq and graph count when the job was queued; the job
    # is held until both are covered by a readback (see _ReadbackGate).
    gate: int
    gate_graph: int
    num_blocks: int
    num_bytes: int
    enqueued: float
    # Filled by the transfer thread's _nrta_prepare: the submit op's flat
    # argument lists (host tensors, device tensors, tensor counts, device block
    # ids, host block ids, block counts): per KV cache group one copy for its
    # direct pairs and one for its staged runs; the staged rows a store scatters
    # once landed (host region, host block index, staging rows); the buffer.
    prepared: bool = False
    args: tuple[list, list, list[int], list[int], list[int], list[int]] | None = None
    scatters: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = field(
        default_factory=list
    )
    staging: torch.Tensor | None = None
    staged_bytes: int = 0
    dma_ops: int = 0
    prepare_ms: float = 0.0
    # The submitted transfer, until finish has reported it.
    transfer: int | None = None
    failed: bool = False
    # Handed to _nrta_expire by a flush or a deadline.
    expired: bool = False
    # A load whose DMAs may still write its device blocks (see _nrta_quarantine).
    quarantined: bool = False
    submit_start: float = 0.0
    submit_end: float = 0.0
    submit_thread: str = ""


class _StagingPool:
    """A fixed host arena for runs whose host blocks are not consecutive.

    Used by one transfer thread only. The arena is allocated and page-locked once,
    so staging never grows past it and a DMA never lands on a page the kernel has
    reclaimed. ``acquire`` hands out a first-fit range, or None when no free range
    is large enough. A range goes back once its job's DMAs have all completed; a
    range of a transfer whose completion cannot be observed is never reused.
    """

    def __init__(self, num_bytes: int, lock: bool = True) -> None:
        self._arena = torch.zeros(num_bytes, dtype=torch.int8)
        if lock:
            _mlock(self._arena, "the async staging arena")
        # (offset, size) of each free range, by offset; offset -> size in use.
        self._free: list[tuple[int, int]] = [(0, num_bytes)] if num_bytes else []
        self._used: dict[int, int] = {}

    @property
    def num_bytes(self) -> int:
        return self._arena.numel()

    def acquire(self, num_bytes: int) -> torch.Tensor | None:
        size = -(-num_bytes // _STAGING_ALIGN_BYTES) * _STAGING_ALIGN_BYTES
        for index, (offset, free) in enumerate(self._free):
            if free < size:
                continue
            if free == size:
                del self._free[index]
            else:
                self._free[index] = (offset + size, free - size)
            self._used[offset] = size
            return self._arena[offset : offset + size]
        return None

    def release(self, buffer: torch.Tensor) -> None:
        offset = buffer.storage_offset()
        size = self._used.pop(offset)
        index = 0
        while index < len(self._free) and self._free[index][0] < offset:
            index += 1
        self._free.insert(index, (offset, size))
        # Coalesce with the following range, then with the preceding one.
        if index + 1 < len(self._free):
            start, length = self._free[index]
            next_start, next_length = self._free[index + 1]
            if start + length == next_start:
                self._free[index : index + 2] = [(start, length + next_length)]
        if index > 0:
            prev_start, prev_length = self._free[index - 1]
            start, length = self._free[index]
            if prev_start + prev_length == start:
                self._free[index - 1 : index + 1] = [(prev_start, prev_length + length)]


@functools.cache
def _libc() -> ctypes.CDLL:
    try:
        return ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        return ctypes.CDLL(None, use_errno=True)


def _empty_unfilled(shape: tuple[int, int]) -> torch.Tensor:
    """An int8 host tensor in 4 KiB pages that are not written until something writes them.

    Every worker runs with deterministic algorithms on. vllm_neuron/accuracy/logit_validation.py turns them on at
    import, through the model runner's import of vllm_neuron.accuracy. torch.empty then fills its memory
    (torch.utils.deterministic.fill_uninitialized_memory), which would make the whole tier resident at the worker
    init, before the compile. An anonymous mapping is allocated without that fill and without changing the
    process-wide flag that other threads read; ``_populate`` or ``_mlock`` commits it later. MADV_NOHUGEPAGE keeps it in 4 KiB
    pages: with THP defrag=madvise, a huge-page fault can stall on direct compaction. numpy.empty, for one, marks
    large arrays MADV_HUGEPAGE. The tensor keeps the mapping alive; freeing it unmaps the pages.

    Example:
        >>> _empty_unfilled((num_cpu_blocks, page))  # one host region
    """
    num_bytes = shape[0] * shape[1]
    if num_bytes == 0:
        return torch.empty(shape, dtype=torch.int8, device="cpu")
    region = mmap.mmap(-1, num_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    no_huge_pages = getattr(mmap, "MADV_NOHUGEPAGE", None)  # Linux only
    if no_huge_pages is not None:
        try:
            region.madvise(no_huge_pages)
        except OSError:
            pass  # a kernel without THP has no huge pages to opt out of
    return torch.frombuffer(region, dtype=torch.int8).view(shape)


# madvise advice (Linux 5.14+): fault every page of the range in, writable, without writing it.
_MADV_POPULATE_WRITE = 23


def _populate(tensor: torch.Tensor) -> None:
    """Make every page of an ``_empty_unfilled`` tensor resident now.

    ``madvise(MADV_POPULATE_WRITE)`` faults the range in as a write would, and leaves its bytes as they are. A
    populate past the cgroup limit gets the process OOM-killed rather than an error, so the caller checks the
    host's available memory first. On a kernel without the advice (EINVAL), one byte of every page is written
    instead. So pass only a tensor that nothing has stored into yet. Faults of one process do not run faster from
    more threads, so this is one call.
    """
    num_bytes = tensor.numel() * tensor.element_size()
    if num_bytes == 0:
        return
    if (
        _libc().madvise(
            ctypes.c_void_p(tensor.data_ptr()),
            ctypes.c_size_t(num_bytes),
            ctypes.c_int(_MADV_POPULATE_WRITE),
        )
        == 0
    ):
        return
    error = ctypes.get_errno()
    if error != errno.EINVAL:
        raise OSError(
            error,
            f"madvise(MADV_POPULATE_WRITE) of {num_bytes / (1 << 30):.2f} GiB of the "
            f"CPU offloading host tier failed: {os.strerror(error)}",
        )
    tensor.view(-1)[:: mmap.PAGESIZE].zero_()


def _mlock(tensor: torch.Tensor, what: str) -> None:
    """Lock ``tensor``'s pages in RAM, or raise.

    nrta DMAs read and write host memory after the submit call returns, and the
    library does not lock the pages itself. Without the lock the kernel may reclaim
    or swap a page under an in-flight DMA.
    """
    num_bytes = tensor.numel() * tensor.element_size()
    if num_bytes == 0:
        return
    libc = _libc()
    if libc.mlock(ctypes.c_void_p(tensor.data_ptr()), ctypes.c_size_t(num_bytes)):
        error = ctypes.get_errno()
        raise RuntimeError(
            f"mlock of {num_bytes / (1 << 30):.2f} GiB for {what} failed: "
            f"{os.strerror(error)}. The async copy mode locks its host memory; raise "
            "RLIMIT_MEMLOCK (ulimit -l unlimited) or grant CAP_IPC_LOCK"
        )


_CAP_IPC_LOCK = 14


def _has_cap_ipc_lock() -> bool:
    """Whether this process may lock memory past RLIMIT_MEMLOCK."""
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("CapEff:"):
                    return bool(int(line.split()[1], 16) >> _CAP_IPC_LOCK & 1)
    except (OSError, ValueError, IndexError):
        pass
    return False


def _memlock_shortfall(num_bytes: int) -> str | None:
    """Why this process cannot lock ``num_bytes`` more bytes, or None if it can."""
    soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft == resource.RLIM_INFINITY or soft >= num_bytes or _has_cap_ipc_lock():
        return None
    return (
        f"RLIMIT_MEMLOCK is {soft / (1 << 20):.1f} MiB, below the "
        f"{num_bytes / (1 << 30):.2f} GiB each rank locks"
    )


def _device_synchronize() -> None:
    """Drain the Neuron device queue after a load.

    Belt and braces for load visibility: host->device ``copy_`` is synchronous
    for DMA-sized writes, but small writes take a CPU-store path whose
    visibility guarantee is not documented. Only called once the loads'
    ``_await_kv_writers`` has returned, so no execution is in flight and this
    cannot become a second waiter on one.
    """
    if _NEURON_SYNCHRONIZE is not None:
        _NEURON_SYNCHRONIZE()


def contiguous_runs(block_ids: Sequence[int]) -> list[tuple[int, int]]:
    """Merge ascending-by-one ``block_ids`` into ``(start_index, length)`` runs.

    Indexes into the caller's id list, so the matching host ids stay aligned.
    Each run is a basic slice on the device tensor: no gather/index_select, so
    nothing on this path can trace a new graph.

    Example:
        >>> contiguous_runs([4, 5, 6, 9, 2, 3])
        [(0, 3), (3, 1), (4, 2)]
    """
    runs: list[tuple[int, int]] = []
    total = len(block_ids)
    index = 0
    while index < total:
        length = 1
        while (
            index + length < total
            and int(block_ids[index + length]) == int(block_ids[index]) + length
        ):
            length += 1
        runs.append((index, length))
        index += length
    return runs


def kv_connectors(connector: KVConnectorBase_V1) -> list[KVConnectorBase_V1]:
    """Return ``connector`` itself, or each child of a MultiConnector.

    A DI prefill node runs this connector next to NIXL under vLLM's
    MultiConnector, which forwards only the base connector API to its children.

    Example:
        >>> from vllm.distributed.kv_transfer import get_kv_transfer_group
        >>> kv_connectors(get_kv_transfer_group())  # doctest: +SKIP
        [<NeuronNixlConnector ...>, <NeuronOffloadingConnector ...>]
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    if isinstance(connector, MultiConnector):
        return list(connector._connectors)
    return [connector]


def register_async_output_drain(
    connector: KVConnectorBase_V1, drain: Callable[[], None]
) -> None:
    """Give the runner's drain to each connector in ``connector`` that takes one.

    Example:
        >>> from vllm.distributed.kv_transfer import get_kv_transfer_group
        >>> register_async_output_drain(  # doctest: +SKIP
        ...     get_kv_transfer_group(), runner._drain_async_output_before_kv_copy
        ... )
    """
    for child in kv_connectors(connector):
        register = getattr(child, "set_async_output_drain", None)
        if register is not None:
            register(drain)


def populate_host_tiers(connector: KVConnectorBase_V1) -> None:
    """Commit the host tier of each connector in ``connector`` that has one.

    Every rank calls this once its warmup is done (``NeuronWorker.compile_or_warm_up_model``);
    see ``NeuronCPUOffloadingSpec.populate_host_tier``.

    Example:
        >>> from vllm.distributed.kv_transfer import get_kv_transfer_group
        >>> populate_host_tiers(get_kv_transfer_group())  # doctest: +SKIP
    """
    for child in kv_connectors(connector):
        populate = getattr(child, "populate_host_tier", None)
        if populate is not None:
            populate()


# cgroup v2, then v1: the memory limit, the memory in use, the memory.stat file
# and its key for the inactive page cache.
_CGROUP_MEMORY_FILES = (
    (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory.stat",
        "inactive_file",
    ),
    (
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        "/sys/fs/cgroup/memory/memory.stat",
        "total_inactive_file",
    ),
)
_MEMINFO = "/proc/meminfo"


def _memory_stat(path: str, key: str) -> int:
    """One field of a cgroup ``memory.stat`` file, or 0 if it cannot be read."""
    try:
        with open(path) as handle:
            for line in handle:
                name, _, value = line.partition(" ")
                if name == key:
                    return int(value)
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_available_bytes() -> int | None:
    """Host memory still available to this container, or None if unreadable.

    The cgroup's usage includes the page cache charged to it, for example the
    checkpoint and NEFF files. The kernel reclaims the inactive part of that
    cache before it OOM-kills, so it is not counted as used. kubelet's working
    set is computed the same way.
    """
    limit: int | None = None
    for limit_path, usage_path, stat_path, inactive_key in _CGROUP_MEMORY_FILES:
        try:
            with open(limit_path) as handle:
                raw = handle.read().strip()
            if raw == "max":
                continue
            with open(usage_path) as handle:
                used = int(handle.read().strip())
            used = max(0, used - _memory_stat(stat_path, inactive_key))
            limit = max(0, int(raw) - used)
            break
        except (OSError, ValueError):
            continue

    meminfo: int | None = None
    try:
        with open(_MEMINFO) as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    meminfo = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        meminfo = None

    candidates = [value for value in (limit, meminfo) if value is not None]
    return min(candidates) if candidates else None


def _gather_host_memory(
    entry: tuple[str, int | None, int],
) -> list[tuple[str, int | None, int]]:
    """Every rank's (host, available host memory, host buffer bytes).

    No rank returns before every rank has called this, so each rank's reading
    precedes every rank's allocation. All ranks get the same list.
    """
    return _all_gather(entry)


def _all_gather(entry: tuple) -> list:
    """Every rank's ``entry``, over the world group; only ``entry`` without one."""
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return [entry]
    from vllm.distributed.parallel_state import get_world_group

    group = get_world_group()
    entries: list = [None] * group.world_size
    torch.distributed.all_gather_object(entries, entry, group=group.cpu_group)
    return entries


def _short_host(entries: list, fraction: float) -> tuple[str, int, int, int] | None:
    """The host whose ranks overrun ``fraction`` of its available memory the most.

    ``entries`` holds one (host, available, bytes the rank takes, ...) per rank, as
    ``_gather_host_memory`` returns them. Returns (host, bytes its ranks take, its
    rank count, its lowest available reading), or None when every host that has a
    reading has room.
    """
    # host -> (bytes its ranks take, rank count, lowest available reading)
    hosts: dict[str, tuple[int, int, int | None]] = {}
    for host, available, num_bytes, *_ in entries:
        need, ranks, lowest = hosts.get(host, (0, 0, None))
        if available is not None:
            lowest = available if lowest is None else min(lowest, available)
        hosts[host] = (need + num_bytes, ranks + 1, lowest)
    worst = None
    for host, (need, ranks, available) in sorted(hosts.items()):
        if available is None or need <= available * fraction:
            continue
        scale = available * fraction / need
        if worst is None or scale < worst[0]:
            worst = (scale, host, need, ranks, available)
    return None if worst is None else worst[1:]


# Host memory that ranks of any server on this host check and then commit
# (_reserve_host_memory). One file for each reservation, and a lock file.
_LEDGER_DIR = "/dev/shm/vllm_neuron_cpu_offload"
# A reservation of a process that this host cannot see (another PID namespace) is
# dropped this long after it was made. A rank commits at about 4-5 GiB/s, so in
# this time it commits several TiB, more than any tier it holds.
_RESERVATION_LEASE_S = 1800.0


def _process_start(pid: int | str) -> int | None:
    """The start time of a process in clock ticks, or None if it is not running."""
    try:
        with open(f"/proc/{pid}/stat") as handle:
            # The command name in parentheses can hold spaces; fields follow it.
            fields = handle.read().rsplit(")", 1)[1].split()
        return int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def _pid_namespace() -> int | None:
    try:
        return os.stat("/proc/self/ns/pid").st_ino
    except OSError:
        return None


def _ledger_dir() -> str | None:
    """The reservation directory, or None when this host cannot hold one."""
    try:
        os.makedirs(_LEDGER_DIR, mode=0o700, exist_ok=True)
        info = os.lstat(_LEDGER_DIR)
    except OSError as error:
        logger.debug("CPU offloading: no host memory reservations: %s", error)
        return None
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        logger.warning(
            "CPU offloading: %s is not a directory of this user, so servers on this "
            "host do not see each other's host memory reservations",
            _LEDGER_DIR,
        )
        return None
    return _LEDGER_DIR


def _reservation_is_live(entry: dict, now: float) -> bool:
    """Whether a reservation's process can still commit its memory."""
    if now - float(entry["time"]) > _RESERVATION_LEASE_S:
        return False
    if entry.get("pidns") is not None and entry["pidns"] == _pid_namespace():
        return _process_start(int(entry["pid"])) == entry["start"]
    return True


def _pending_reservations(ledger: str, own: str) -> int:
    """Bytes that live reservations of other processes hold; removes stale ones."""
    pending = 0
    now = time.time()
    for name in os.listdir(ledger):
        path = os.path.join(ledger, name)
        if not name.endswith(".json") or path == own:
            continue
        try:
            with open(path) as handle:
                entry = json.load(handle)
            live = _reservation_is_live(entry, now)
            num_bytes = int(entry["bytes"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if live:
            pending += num_bytes
        else:
            with contextlib.suppress(OSError):
                os.unlink(path)
    return pending


@contextlib.contextmanager
def _reserve_host_memory(num_bytes: int, fraction: float):
    """Reserve ``num_bytes`` of this host's memory while the caller commits them.

    Each server checks the available host memory and then commits its tier. Two
    servers that start together could both pass the check and then OOM the host.
    So under a short host lock, this function reads the available memory. It
    subtracts the reservations of other processes that have not finished their
    commit, and it records its own reservation. The caller commits the memory
    inside the ``with`` block, and the reservation is removed after it, when the
    committed memory is no longer available. No lock is held while the memory is
    committed.

    The reservations live in ``_LEDGER_DIR`` under ``/dev/shm``. Servers see each
    other when they share it, in one container or pod, as the ranks of one host
    do. A reservation of a process that is gone is dropped.

    Example:
        >>> with _reserve_host_memory(tier_bytes, 0.8):  # doctest: +SKIP
        ...     tier.populate()
    """
    ledger = _ledger_dir() if num_bytes > 0 and fraction > 0 else None
    if ledger is None:
        yield
        return
    # A rank in another container that shares /dev/shm can have the same PID, so
    # the name also holds the PID namespace.
    own = os.path.join(ledger, f"{_pid_namespace()}-{os.getpid()}.json")
    lock_fd = os.open(os.path.join(ledger, "lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        available = _cgroup_available_bytes()
        pending = _pending_reservations(ledger, own)
        if available is not None and num_bytes > (available - pending) * fraction:
            raise ValueError(
                f"the CPU offloading host tier of this rank needs "
                f"{num_bytes / (1 << 30):.2f} GiB, but only "
                f"{available / (1 << 30):.2f} GiB of host memory is available. "
                f"Other servers that are starting reserve "
                f"{pending / (1 << 30):.2f} GiB of it. Lower cpu_bytes_to_use, or "
                "start the servers one after another"
            )
        entry = {
            "bytes": int(num_bytes),
            "pid": os.getpid(),
            "start": _process_start("self"),
            "pidns": _pid_namespace(),
            "time": time.time(),
        }
        with open(own, "w") as handle:
            json.dump(entry, handle)
    finally:
        os.close(lock_fd)  # releases the lock
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.unlink(own)


class NeuronCPUOffloadingWorker(OffloadingWorker):
    """Host<->device block copies via ``Tensor.copy_``.

    Completion is immediate by construction: the transfer finishes inside
    ``submit_*``, so ``get_finished`` reports the job on the next poll and
    ``wait`` is a no-op. This blocks the engine step for the copy's duration.
    The caller must guarantee that no other thread of this process is waiting
    on an in-flight execution while ``submit_*`` runs (see the module
    docstring); ``NeuronOffloadingConnectorWorker`` does that through the
    runner's drain. In nrta mode jobs are queued behind ``READBACK_GATE`` and
    submitted and reaped by the worker's transfer thread instead.
    """

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        num_cpu_blocks: int,
        staging_buffer_bytes: int = DEFAULT_STAGING_BUFFER_BYTES,
        nrta_staging_bytes: int | None = None,
        nrta_flush_timeout_s: float | None = None,
        nrta_load_timeout_s: float | None = None,
        nrta_store_timeout_s: float | None = None,
        xfer_mode: str = "sync",
        verify: bool = False,
        verify_host_hash: bool = False,
        host_region: Callable[[], SharedOffloadRegion] | None = None,
    ):
        if nrta_staging_bytes is None:
            nrta_staging_bytes = DEFAULT_NRTA_STAGING_BYTES
        if nrta_flush_timeout_s is None:
            nrta_flush_timeout_s = DEFAULT_NRTA_FLUSH_TIMEOUT_S
        if nrta_load_timeout_s is None:
            nrta_load_timeout_s = DEFAULT_NRTA_LOAD_TIMEOUT_S
        if nrta_store_timeout_s is None:
            nrta_store_timeout_s = DEFAULT_NRTA_STORE_TIMEOUT_S
        # The spec passes the mode that the platform resolved.
        self.xfer_mode = xfer_mode
        if self.xfer_mode not in _XFER_MODES:
            raise ValueError(
                f"xfer_mode={self.xfer_mode!r} is not one of {_XFER_MODES}"
            )
        # Loads reported failed whose device blocks a DMA may still write (see
        # _nrta_quarantine); read by the connector worker with pop_quarantined.
        self._quarantined: set[int] = set()
        self._refs_per_group = kv_caches.group_data_refs
        self._device_tensors: list[torch.Tensor] = []
        self._host_tensors: list[torch.Tensor] = []
        # Maps the shared region the host tier lives in, in populate_host_tier;
        # None for a private tier.
        self._host_region = host_region
        self._region: SharedOffloadRegion | None = None
        self._pages: list[int] = []
        host_bytes = 0
        max_page = 0
        for kv_cache_tensor in kv_caches.tensors:
            page = kv_cache_tensor.page_size_bytes
            device_tensor = kv_cache_tensor.tensor
            if device_tensor.dtype != torch.int8 or device_tensor.ndim != 2:
                raise ValueError(
                    "Neuron CPU offloading expects int8 (num_blocks, page) "
                    f"regions; got {device_tensor.dtype} with shape "
                    f"{tuple(device_tensor.shape)}"
                )
            if device_tensor.shape[1] != page:
                raise ValueError(
                    f"region page size {page} does not match tensor shape "
                    f"{tuple(device_tensor.shape)}"
                )
            self._device_tensors.append(device_tensor)
            self._pages.append(page)
            # Not resident until populate_host_tier, after warmup: the compile's
            # host memory peak then comes before the tier. The manager loads only
            # a block whose store completed, so the unfilled pages are never read.
            if host_region is None:
                self._host_tensors.append(_empty_unfilled((num_cpu_blocks, page)))
            host_bytes += num_cpu_blocks * page
            max_page = max(max_page, page)

        # Sync mode: one staging buffer serves both directions: a run of
        # device-contiguous blocks is moved in a single call, then
        # scattered/gathered host-side. nrta stages through its own arena.
        staging_bytes = max(staging_buffer_bytes, max_page)
        self._staging = (
            None
            if self.xfer_mode == "async"
            else torch.zeros(staging_bytes, dtype=torch.int8, device="cpu")
        )
        self._staging_bytes = staging_bytes
        self.host_bytes = host_bytes
        self._finished: list[TransferResult] = []

        # One byte of each distinct device storage. Reading it back to the host
        # waits on the newest execution that wrote that storage (see
        # _await_kv_writers). Regions of one layer (its K and V slabs) share a
        # storage, so this is one view per layer, not per region.
        self._fence_views: list[torch.Tensor] = []
        seen_storages: set[int] = set()
        for device_tensor in self._device_tensors:
            storage_ptr = device_tensor.untyped_storage().data_ptr()
            if storage_ptr in seen_storages:
                continue
            seen_storages.add(storage_ptr)
            self._fence_views.append(device_tensor[0, 0:1])

        self.verify = verify
        # Distinct regions of each KV cache group; aliased regions once.
        self._group_regions = [
            sorted({ref.tensor_idx for ref in refs}) for refs in self._refs_per_group
        ]
        self.verify_counts = dict.fromkeys(_VERIFY_COUNTS, 0)
        self._verify_logged = 0.0
        # Tags the totals lines: workers log without a rank prefix.
        self._verify_device = (
            str(self._device_tensors[0].device) if self._device_tensors else "n/a"
        )
        # nrta jobs that landed and wait for verify_landed:
        # (job id, to_host, groups as in _NrtaJob, result).
        self._landed: list[tuple[int, bool, list, TransferResult]] = []

        self.verify_host_hash = verify_host_hash
        # The CRC-32 of each (region, host block) row that a completed store
        # wrote. The transfer thread and a flush wait() both complete jobs, so a
        # lock guards the record.
        self._host_hashes: dict[tuple[int, int], int] = {}
        self._host_hash_lock = threading.Lock()
        self.host_hash_counts = dict.fromkeys(_HOST_HASH_COUNTS, 0)
        self._host_hash_logged = 0.0
        # numpy views of the host regions (no copy), for zlib.crc32.
        self._host_arrays = (
            [host_tensor.numpy() for host_tensor in self._host_tensors]
            if verify_host_hash
            else []
        )

        if self.xfer_mode == "async":
            self._init_nrta(
                nrta_staging_bytes,
                nrta_flush_timeout_s,
                nrta_load_timeout_s,
                nrta_store_timeout_s,
            )

        logger.info(
            "Neuron CPU offloading worker: %d regions, %d cpu blocks, "
            "%.2f GiB host buffers%s, %.1f MiB staging, device=%s, "
            "transfer mode: %s, verify: %s, verify_host_hash: %s",
            len(self._device_tensors),
            num_cpu_blocks,
            host_bytes / (1 << 30),
            " (page-locked after warmup)" if self.xfer_mode == "async" else "",
            (nrta_staging_bytes if self.xfer_mode == "async" else staging_bytes)
            / (1 << 20),
            self._device_tensors[0].device if self._device_tensors else "n/a",
            self.xfer_mode,
            self.verify,
            self.verify_host_hash,
        )

    def populate_host_tier(self) -> None:
        """Make the host tier resident; call before the first store.

        Sync mode populates it (``_populate``). nrta DMAs need locked pages, and
        ``mlock`` faults every page in, so nrta mode locks it (``_mlock``). A tier
        in a shared region is this rank's slots of it, which the region populates
        as it maps them.
        """
        if self._host_region is not None:
            if self._region is None:
                self._region = self._host_region()
                self._host_tensors = [
                    self._region.create_next_worker_view(page) for page in self._pages
                ]
            return
        for host_tensor in self._host_tensors:
            if self.xfer_mode == "async":
                _mlock(host_tensor, "the CPU offloading host tier")
            else:
                _populate(host_tensor)

    def _init_nrta(
        self,
        staging_bytes: int,
        flush_timeout_s: float,
        load_timeout_s: float,
        store_timeout_s: float,
    ) -> None:
        ops = torch.ops.neuron
        missing = [name for name in _NRTA_OPS if not hasattr(ops, name)]
        if missing:
            raise RuntimeError(
                "The async copy mode needs the torch.ops.neuron ops "
                f"{', '.join(missing)}, which this libtorch-neuronx-lite does not "
                "provide. Upgrade it, or set xfer_mode to auto or sync in "
                "kv_connector_extra_config"
            )
        # to_host -> submit op
        self._nrta_submit_ops = {
            True: ops.async_tensor_transfer_offload,
            False: ops.async_tensor_transfer_prefetch,
        }
        self._nrta_finish_op = ops.async_tensor_transfer_finish
        self._nrta_status_op = ops.async_tensor_transfer_status
        # Per KV cache group: (host region, device region, page bytes), one
        # entry per distinct region.
        self._nrta_regions: list[list[tuple[torch.Tensor, torch.Tensor, int]]] = []
        for refs in self._refs_per_group:
            seen: set[int] = set()
            regions: list[tuple[torch.Tensor, torch.Tensor, int]] = []
            for ref in refs:
                if ref.tensor_idx in seen:
                    continue
                seen.add(ref.tensor_idx)
                device_tensor = self._device_tensors[ref.tensor_idx]
                if device_tensor.stride() != (ref.page_size_bytes, 1):
                    raise ValueError(
                        "the async copy mode needs contiguous (num_blocks, page) regions; got "
                        f"strides {device_tensor.stride()} for a "
                        f"{ref.page_size_bytes} B page"
                    )
                regions.append(
                    (
                        self._host_tensors[ref.tensor_idx],
                        device_tensor,
                        ref.page_size_bytes,
                    )
                )
            self._nrta_regions.append(regions)
        self._lock = threading.Lock()
        self._pending: deque[_NrtaJob] = deque()
        # Touched by the transfer thread only.
        self._inflight: list[_NrtaJob] = []
        self._staging_pool = _StagingPool(staging_bytes)
        self._outstanding: set[int] = set()
        # Jobs a flush wait() or a deadline gave up on, for the transfer thread to
        # retire.
        self._expire: set[int] = set()
        self._flush_timeout_s = flush_timeout_s
        # to_host -> seconds after its enqueue that a job is given up.
        self._job_timeout_s = {False: load_timeout_s, True: store_timeout_s}
        # Set once a transfer's completion cannot be confirmed. Its blocks may still
        # be written, so neither reporting it done nor failed is safe: every later
        # call on the main thread raises this.
        self._fatal: str | None = None
        # The transfer thread waits on _wake; _passed counts its passes so a
        # caller can wait for one that started after its own wake-up.
        wake_lock = threading.Lock()
        self._wake = threading.Condition(wake_lock)
        self._passed = threading.Condition(wake_lock)
        self._kicked = False
        self._stopping = False
        self._passes_started = 0
        self._passes_done = 0
        self._gate = READBACK_GATE
        self._gate.add_listener(self._nrta_kick)
        self._thread = threading.Thread(
            target=self._nrta_loop, name="nrta-xfer", daemon=True
        )
        self._thread.start()

    def _await_kv_writers(self) -> None:
        """Wait until no execution that may write the KV storages is in flight.

        A device->host read of any element of a storage makes libtorchneuron
        wait on that storage's newest execution; every graph writes all layers'
        KV, so this is at most one real wait plus a few 1-byte reads that find
        the execution already complete. The caller must be the only thread
        waiting on that execution (see the module docstring).
        """
        for view in self._fence_views:
            view.cpu()

    def _plan(self, device_ids, host_ids, page: int) -> list[tuple]:
        """Split a transfer into device copy calls.

        Each entry is (device_start, count, host_start, host_index): a basic
        slice of ``count`` device-contiguous blocks, plus either the first host
        block when the host side is contiguous too (no staging copy) or the host
        block index tensor for a staged scatter/gather. Computed once per
        transfer and page size, then reused for every region.
        """
        blocks_per_call = max(1, self._staging_bytes // page)
        plan: list[tuple] = []
        for run_start, run_length in contiguous_runs(device_ids):
            for offset in range(0, run_length, blocks_per_call):
                count = min(blocks_per_call, run_length - offset)
                first = run_start + offset
                hosts = [int(block) for block in host_ids[first : first + count]]
                host_start = hosts[0]
                if hosts == list(range(host_start, host_start + count)):
                    plan.append((int(device_ids[first]), count, host_start, None))
                else:
                    index = torch.tensor(hosts, dtype=torch.long)
                    plan.append((int(device_ids[first]), count, None, index))
        return plan

    def _copy_region(
        self,
        device_tensor: torch.Tensor,
        host_tensor: torch.Tensor,
        page: int,
        plan: list[tuple],
        to_host: bool,
    ) -> int:
        """Execute ``plan`` on one region; returns bytes moved."""
        num_bytes = 0
        for device_start, count, host_start, host_index in plan:
            device_view = device_tensor[device_start : device_start + count]
            if host_index is None:
                host_view = host_tensor[host_start : host_start + count]
                # Rows of a shared region are strided; device copies use
                # contiguous host memory, so those runs go through staging.
                if not host_view.is_contiguous():
                    host_index = torch.arange(host_start, host_start + count)
            if host_index is None:
                if to_host:
                    host_view.copy_(device_view)
                else:
                    device_view.copy_(host_view)
            else:
                staging = self._staging[: count * page].view(count, page)
                if to_host:
                    staging.copy_(device_view)
                    host_tensor.index_put_((host_index,), staging)
                else:
                    torch.index_select(host_tensor, 0, host_index, out=staging)
                    device_view.copy_(staging)
            num_bytes += count * page
        return num_bytes

    def _check_transfer(self, gpu_spec: GPULoadStoreSpec, host_block_ids) -> None:
        device_block_ids = gpu_spec.block_ids
        if len(device_block_ids) != len(host_block_ids):
            raise ValueError(
                "blocks_per_chunk == 1 must give a 1:1 block correspondence; got "
                f"{len(device_block_ids)} device vs {len(host_block_ids)} host blocks"
            )
        group_sizes = gpu_spec.group_sizes
        if len(group_sizes) != len(self._refs_per_group):
            raise ValueError(
                f"transfer covers {len(group_sizes)} KV cache groups but "
                f"{len(self._refs_per_group)} were registered"
            )

    def _verify_job(
        self, job_id: int, to_host: bool, groups: list[tuple[int, list, list]]
    ) -> None:
        """Compare a landed job's blocks in HBM with its host blocks.

        ``groups`` holds (group index, device block ids, host block ids). The
        caller guarantees that no other thread waits on an execution while the
        device reads run (see the module docstring).
        """
        num_blocks = 0
        differ: set[tuple[int, int]] = set()  # (group index, device block)
        entries: list[tuple[int, int, int]] = []
        for group_index, device_ids, host_ids in groups:
            regions = self._group_regions[group_index]
            if len(device_ids) == 0 or not regions:
                continue
            pairs = sorted(
                zip((int(b) for b in device_ids), (int(b) for b in host_ids))
            )
            sorted_dev = [device for device, _ in pairs]
            sorted_host = [host for _, host in pairs]
            num_blocks += len(pairs)
            runs = contiguous_runs(sorted_dev)
            for tensor_idx in regions:
                device_tensor = self._device_tensors[tensor_idx]
                host_tensor = self._host_tensors[tensor_idx]
                for start, length in runs:
                    first = sorted_dev[start]
                    hosts = sorted_host[start : start + length]
                    device_rows = device_tensor[first : first + length].cpu()
                    host_rows = host_tensor.index_select(
                        0, torch.tensor(hosts, dtype=torch.long)
                    )
                    rows = (device_rows != host_rows).any(dim=1).nonzero().flatten()
                    for offset in rows.tolist():
                        differ.add((group_index, first + offset))
                        entries.append((tensor_idx, first + offset, hosts[offset]))

        kind = "store" if to_host else "load"
        counts = self.verify_counts
        counts[f"{kind}_blocks"] += num_blocks
        counts[f"{kind}_differ"] += len(differ)
        if differ:
            logger.warning(
                "offload verify mismatch: device=%s %s job=%d, %d of %d blocks "
                "differ; first (region, device block, host block): %s",
                self._verify_device,
                kind,
                job_id,
                len(differ),
                num_blocks,
                entries[:_VERIFY_LOG_ENTRIES],
            )
        now = time.monotonic()
        if differ or not to_host or now - self._verify_logged >= _VERIFY_LOG_S:
            self._verify_logged = now
            logger.info(
                "offload verify: device=%s totals stores=%d blocks (%d differ) "
                "loads=%d blocks (%d differ)",
                self._verify_device,
                counts["store_blocks"],
                counts["store_differ"],
                counts["load_blocks"],
                counts["load_differ"],
            )

    def verify_landed(self) -> None:
        """Check the nrta jobs that have landed, then report them finished.

        Reads device blocks; the caller guarantees that no other thread waits
        on an execution meanwhile (see the module docstring).
        """
        if self.xfer_mode != "async":
            return
        with self._lock:
            landed, self._landed = self._landed, []
        for job_id, to_host, groups, _ in landed:
            self._verify_job(job_id, to_host, groups)
        if landed:
            with self._lock:
                self._finished.extend(result for *_, result in landed)

    def _host_hash_job(
        self, job_id: int, to_host: bool, groups: list[tuple[int, list, list]]
    ) -> None:
        """Hash the host blocks of a completed store, or check those of a load.

        ``groups`` holds (group index, device block ids, host block ids). A store
        records the CRC-32 of each host row that it wrote. A load compares each
        host row that it read with that record. Only host memory is read, so any
        thread can call this.
        """
        num_blocks = 0
        differ: list[int] = []
        missing: list[int] = []
        with self._host_hash_lock:
            for group_index, _, host_ids in groups:
                regions = self._group_regions[group_index]
                if not regions:
                    continue
                for host in (int(block) for block in host_ids):
                    num_blocks += 1
                    block_differs = block_missing = False
                    for tensor_idx in regions:
                        value = zlib.crc32(self._host_arrays[tensor_idx][host])
                        key = (tensor_idx, host)
                        if to_host:
                            self._host_hashes[key] = value
                        elif key not in self._host_hashes:
                            block_missing = True
                        elif self._host_hashes[key] != value:
                            block_differs = True
                    if block_differs:
                        differ.append(host)
                    elif block_missing:
                        missing.append(host)
            counts = self.host_hash_counts
            if to_host:
                counts["stored"] += num_blocks
            else:
                counts["checked"] += num_blocks
                counts["differ"] += len(differ)
                counts["missing"] += len(missing)
            totals = dict(counts)
        if differ or missing:
            logger.warning(
                "offload host hash mismatch: device=%s load job=%d, of %d host "
                "blocks %d differ from their store and %d have no store; first "
                "host blocks: %s",
                self._verify_device,
                job_id,
                num_blocks,
                len(differ),
                len(missing),
                (differ + missing)[:_VERIFY_LOG_ENTRIES],
            )
        now = time.monotonic()
        if (
            differ
            or missing
            or not to_host
            or now - self._host_hash_logged >= _VERIFY_LOG_S
        ):
            self._host_hash_logged = now
            logger.info(
                "offload host hash: device=%s totals stored=%d blocks "
                "checked=%d blocks (%d differ, %d missing)",
                self._verify_device,
                totals["stored"],
                totals["checked"],
                totals["differ"],
                totals["missing"],
            )

    def _transfer(
        self,
        job_id: int,
        gpu_spec: GPULoadStoreSpec,
        host_block_ids,
        to_host: bool,
    ) -> bool:
        self._check_transfer(gpu_spec, host_block_ids)
        device_block_ids = gpu_spec.block_ids
        group_sizes = gpu_spec.group_sizes

        start = time.monotonic()
        # A store needs no fence: the device->host copy_ waits on the KV
        # storage's pending execution by itself. A load's host->device copy_
        # does not, so wait for whatever may still write these blocks first.
        if not to_host:
            self._await_kv_writers()
        num_bytes = 0
        device_calls = 0
        group_offset = 0
        for group_index, group_size in enumerate(group_sizes):
            if group_size == 0:
                continue
            group_end = group_offset + group_size
            group_device_ids = device_block_ids[group_offset:group_end]
            group_host_ids = host_block_ids[group_offset:group_end]
            plans: dict[int, list[tuple]] = {}
            for ref in self._refs_per_group[group_index]:
                page = ref.page_size_bytes
                plan = plans.get(page)
                if plan is None:
                    plan = plans[page] = self._plan(
                        group_device_ids, group_host_ids, page
                    )
                num_bytes += self._copy_region(
                    self._device_tensors[ref.tensor_idx],
                    self._host_tensors[ref.tensor_idx],
                    page,
                    plan,
                    to_host,
                )
                device_calls += len(plan)
            group_offset = group_end
        if not to_host:
            _device_synchronize()
        elapsed = time.monotonic() - start
        if self.verify or self.verify_host_hash:
            groups = []
            offset = 0
            for group_index, group_size in enumerate(group_sizes):
                groups.append(
                    (
                        group_index,
                        device_block_ids[offset : offset + group_size],
                        host_block_ids[offset : offset + group_size],
                    )
                )
                offset += group_size
            if self.verify:
                self._verify_job(job_id, to_host, groups)
            if self.verify_host_hash:
                self._host_hash_job(job_id, to_host, groups)

        logger.debug(
            "offload %s job=%d blocks=%d device_calls=%d %.2f MiB in %.1f ms",
            "store" if to_host else "load",
            job_id,
            len(device_block_ids),
            device_calls,
            num_bytes / (1 << 20),
            elapsed * 1e3,
        )
        self._finished.append(
            TransferResult(
                job_id=job_id,
                success=True,
                transfer_size=num_bytes,
                transfer_time=elapsed,
            )
        )
        return True

    def _nrta_enqueue(
        self,
        job_id: int,
        gpu_spec: GPULoadStoreSpec,
        host_block_ids,
        to_host: bool,
    ) -> bool:
        self._raise_if_fatal()
        self._check_transfer(gpu_spec, host_block_ids)
        device_ids = [int(block) for block in gpu_spec.block_ids]
        host_ids = [int(block) for block in host_block_ids]
        groups: list[tuple[int, list[int], list[int]]] = []
        num_bytes = 0
        offset = 0
        for group_index, group_size in enumerate(gpu_spec.group_sizes):
            end = offset + group_size
            regions = self._nrta_regions[group_index]
            if group_size and regions:
                groups.append(
                    (group_index, device_ids[offset:end], host_ids[offset:end])
                )
                num_bytes += group_size * sum(page for _, _, page in regions)
            offset = end
        job = _NrtaJob(
            job_id=job_id,
            to_host=to_host,
            groups=groups,
            gate=self._gate.current(),
            gate_graph=self._gate.graphs(),
            num_blocks=len(device_ids),
            num_bytes=num_bytes,
            enqueued=time.monotonic(),
        )
        with self._lock:
            self._pending.append(job)
            self._outstanding.add(job_id)
        self._nrta_kick()
        return True

    def _gate_open(self, job: _NrtaJob) -> bool:
        # Jobs are queued in order and both gate values only grow, so checking
        # the head of the queue is enough.
        gate = self._gate
        return job.gate <= gate.done_prefix and job.gate_graph <= gate.done_graph

    def _raise_if_fatal(self) -> None:
        if self._fatal is not None:
            raise RuntimeError(self._fatal)

    def _set_fatal(self, job: _NrtaJob, reason: str) -> None:
        message = (
            f"CPU offloading async {'store' if job.to_host else 'load'} job "
            f"{job.job_id}: {reason}. "
            "Its blocks may still be written, so the job is neither done nor failed "
            "and the worker stops"
        )
        logger.error(message)
        with self._lock:
            if self._fatal is None:
                self._fatal = message

    def _nrta_quarantine(self, job: _NrtaJob, reason: str) -> None:
        """Report a load whose DMAs may still be running as failed, quarantined.

        Such a DMA writes only the load's device blocks; its host blocks are only
        read. The connector worker reports the request as a failed receive and
        names the device blocks, which the scheduler then never hands out again
        (``NeuronOffloadingConnector._quarantine``), so the request is computed in
        other blocks.
        The staging range a DMA may still read stays taken. A store in this state
        stops the worker instead (``_set_fatal``): its DMAs write host blocks.
        """
        assert not job.to_host
        job.transfer = None
        job.staging = None
        job.scatters.clear()
        job.failed = True
        job.quarantined = True
        logger.error(
            "CPU offloading async load job %d: %s. Its device blocks may still be written: they are "
            "quarantined, and the request is computed in other blocks",
            job.job_id,
            reason,
        )

    def pop_quarantined(self, job_id: int) -> bool:
        """Whether reported job ``job_id`` was a quarantined load; forgets it."""
        if self.xfer_mode != "async":
            return False
        with self._lock:
            if job_id not in self._quarantined:
                return False
            self._quarantined.discard(job_id)
            return True

    # ── transfer thread ──────────────────────────────────────────────────────

    def _nrta_kick(self) -> None:
        """Wake the transfer thread (gate listener; safe from any thread)."""
        with self._wake:
            self._kicked = True
            self._wake.notify_all()

    def _nrta_loop(self) -> None:
        # With jobs in flight a pass waits in finish (see _nrta_reap), which
        # paces the loop; idle, the thread sleeps until an enqueue or a
        # readback wakes it.
        while True:
            with self._wake:
                if not self._kicked and not self._stopping and not self._inflight:
                    self._wake.wait(_NRTA_IDLE_WAIT_S)
                self._kicked = False
                if self._stopping:
                    return
                self._passes_started += 1
                pass_id = self._passes_started
            try:
                self._nrta_pass()
            except Exception:
                logger.exception("CPU offloading async transfer thread pass failed")
            with self._passed:
                self._passes_done = pass_id
                self._passed.notify_all()

    def _nrta_pass(self) -> None:
        self._nrta_sweep_deadlines()
        self._nrta_expire()
        with self._lock:
            unprepared = [job for job in self._pending if not job.prepared]
        for job in unprepared:
            self._nrta_prepare(job)
        self._nrta_submit_ready()
        self._nrta_reap()

    def _nrta_prepare(self, job: _NrtaJob) -> None:
        """Build the job's submit arguments; gather a load's staged host blocks.

        Runs ahead of the gate: the arguments only describe memory, and a load's
        host blocks hold their final bytes once the job is queued.
        """
        job.prepared = True
        prepare_start = time.monotonic()
        try:
            hosts: list[torch.Tensor] = []
            devs: list[torch.Tensor] = []
            tensor_counts: list[int] = []
            device_ids: list[int] = []
            host_ids: list[int] = []
            block_counts: list[int] = []

            def add_copy(copy_hosts, copy_devs, copy_dev_ids, copy_host_ids):
                hosts.extend(copy_hosts)
                devs.extend(copy_devs)
                tensor_counts.append(len(copy_devs))
                device_ids.extend(copy_dev_ids)
                host_ids.extend(copy_host_ids)
                block_counts.append(len(copy_dev_ids))

            # Per group: (regions, sorted device ids, sorted host ids, direct pairs,
            # staged pairs).
            planned: list[tuple[list, list[int], list[int], tuple, tuple]] = []
            for group_index, group_device_ids, group_host_ids in job.groups:
                regions = self._nrta_regions[group_index]
                # The library merges pairs consecutive on both sides, in the
                # order given; sorted by device block, a request's blocks freed
                # in reverse still form runs.
                pairs = sorted(zip(group_device_ids, group_host_ids))
                sorted_dev = [device for device, _ in pairs]
                sorted_host = [host for _, host in pairs]
                direct_dev: list[int] = []
                direct_host: list[int] = []
                staged_dev: list[int] = []
                staged_host: list[int] = []
                for start, length in contiguous_runs(sorted_dev):
                    dev_part = sorted_dev[start : start + length]
                    host_part = sorted_host[start : start + length]
                    first = host_part[0]
                    if length >= _NRTA_STAGE_MIN_BLOCKS and host_part != list(
                        range(first, first + length)
                    ):
                        staged_dev += dev_part
                        staged_host += host_part
                    else:
                        direct_dev += dev_part
                        direct_host += host_part
                planned.append(
                    (
                        regions,
                        sorted_dev,
                        sorted_host,
                        (direct_dev, direct_host),
                        (staged_dev, staged_host),
                    )
                )
            staged_bytes = sum(
                len(staged[0]) * sum(page for _, _, page in regions)
                for regions, _, _, _, staged in planned
            )
            staging = None
            if staged_bytes:
                staging = self._staging_pool.acquire(staged_bytes)
                if staging is None:
                    logger.debug(
                        "CPU offloading async job %d: %d staged bytes do not fit the free staging "
                        "arena; moving those runs without staging",
                        job.job_id,
                        staged_bytes,
                    )
            staged_groups: list[tuple[list, list[int], list[int]]] = []
            for regions, sorted_dev, sorted_host, direct, staged in planned:
                if staging is None:
                    direct, staged = (sorted_dev, sorted_host), ([], [])
                if direct[0]:
                    add_copy(
                        [host for host, _, _ in regions],
                        [dev for _, dev, _ in regions],
                        direct[0],
                        direct[1],
                    )
                if staged[0]:
                    staged_groups.append((regions, staged[0], staged[1]))
            if staging is not None:
                job.staging = staging
                job.staged_bytes = staged_bytes
                offset = 0
                for regions, staged_dev, staged_host in staged_groups:
                    count = len(staged_dev)
                    host_index = torch.tensor(staged_host, dtype=torch.long)
                    rows_per_region = []
                    for host, _, page in regions:
                        rows = staging[offset : offset + count * page].view(count, page)
                        offset += count * page
                        if job.to_host:
                            job.scatters.append((host, host_index, rows))
                        else:
                            torch.index_select(host, 0, host_index, out=rows)
                        rows_per_region.append(rows)
                    # Staging rows 0..count-1 follow the sorted device run order,
                    # so each device run is one DMA per region.
                    add_copy(
                        rows_per_region,
                        [dev for _, dev, _ in regions],
                        staged_dev,
                        list(range(count)),
                    )
            job.args = (hosts, devs, tensor_counts, device_ids, host_ids, block_counts)
        except Exception:
            logger.exception(
                "CPU offloading async %s prepare failed for job %d",
                "store" if job.to_host else "load",
                job.job_id,
            )
            job.failed = True
            job.args = None
            job.scatters.clear()
        job.prepare_ms = (time.monotonic() - prepare_start) * 1e3

    def _nrta_submit_ready(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    return
                head = self._pending[0]
                if not head.prepared:
                    return  # queued after this pass started; next pass
                if not head.failed and not self._gate_open(head):
                    return
                job = self._pending.popleft()
            job.submit_thread = threading.current_thread().name
            job.submit_start = time.monotonic()
            if not job.failed:
                assert job.args is not None
                try:
                    # Raises only on bad arguments, before any DMA is issued; a
                    # runtime error is recorded on the transfer and raised by
                    # finish.
                    job.transfer = int(self._nrta_submit_ops[job.to_host](*job.args))
                except Exception:
                    logger.exception(
                        "CPU offloading async %s submit failed for job %d",
                        "store" if job.to_host else "load",
                        job.job_id,
                    )
                    job.failed = True
            job.args = None
            job.submit_end = time.monotonic()
            # In flight before anything else can raise, so the job is always
            # reaped (or expired) and never left outstanding.
            self._inflight.append(job)
            if job.transfer is not None:
                try:
                    job.dma_ops = int(
                        self._nrta_status_op(job.transfer)[_NRTA_STATUS_TOTAL_DMAS]
                    )
                except Exception:
                    logger.exception(
                        "CPU offloading async status query failed for job %d",
                        job.job_id,
                    )

    def _nrta_reap(self) -> None:
        still_inflight: list[_NrtaJob] = []
        wait_ms = _NRTA_FINISH_WAIT_MS
        for job in self._inflight:
            if job.transfer is not None:
                try:
                    # Waits up to wait_ms on the oldest transfer (the library
                    # issues and completes DMAs of every transfer meanwhile),
                    # then checks the rest once. False leaves the transfer
                    # valid; otherwise it is removed and raises if any DMA
                    # failed or completion can no longer be observed.
                    done = bool(self._nrta_finish_op(job.transfer, wait_ms))
                except Exception as error:
                    wait_ms = 0
                    if not self._nrta_finish_failed(job, error):
                        continue
                    done = True
                wait_ms = 0
                if not done:
                    still_inflight.append(job)
                    continue
                job.transfer = None
            self._nrta_retire(job)
        self._inflight = still_inflight

    def _nrta_finish_failed(self, job: _NrtaJob, error: Exception) -> bool:
        """Handle ``finish`` raising for ``job``; returns whether the job is retired.

        An unobservable transfer may still be writing, so it is never reported and
        its staging range is never reused. Any other error comes after every DMA the
        transfer accepted has completed: the job failed and nothing touches its
        memory any more.
        """
        job.transfer = None
        if _NRTA_UNOBSERVABLE in str(error):
            reason = f"transfer completion cannot be observed ({error})"
            if not job.to_host:
                self._nrta_quarantine(job, reason)
                return True
            job.staging = None
            job.scatters.clear()
            self._set_fatal(job, reason)
            return False
        logger.exception("CPU offloading async transfer failed for job %d", job.job_id)
        job.failed = True
        return True

    def _nrta_retire(self, job: _NrtaJob) -> None:
        """Scatter a landed store, free the job's staging and report it.

        Only for a job no DMA can touch any more: never submitted, or every DMA it
        accepted has completed.
        """
        if job.scatters and not job.failed:
            try:
                for host, host_index, rows in job.scatters:
                    host.index_copy_(0, host_index, rows)
            except Exception:
                logger.exception(
                    "CPU offloading async store scatter failed for job %d", job.job_id
                )
                job.failed = True
        if job.staging is not None:
            self._staging_pool.release(job.staging)
        job.staging = None
        job.scatters.clear()
        self._nrta_finish(job)

    def _nrta_sweep_deadlines(self) -> None:
        """Give up on jobs past their deadline, without blocking a step.

        A flush bounds only the stores whose device blocks are about to be reused.
        A load, or a store no flush waits on, would otherwise wait for good on a
        gate that never opens or a DMA that never completes, and hold its request
        (a load) or the lookups of its keys (a store). A job older than its
        deadline is handed to ``_nrta_expire``, as one a flush gave up on.
        """
        now = time.monotonic()
        overdue: list[_NrtaJob] = []
        with self._lock:
            # An in-flight job without a transfer has landed or failed: this pass's
            # reap retires it.
            live = [job for job in self._inflight if job.transfer is not None]
            for job in (*self._pending, *live):
                if job.expired:
                    continue
                if now - job.enqueued >= self._job_timeout_s[job.to_host]:
                    job.expired = True
                    overdue.append(job)
                    self._expire.add(job.job_id)
        for job in overdue:
            logger.error(
                "CPU offloading async %s job %d not finished %.0f s after it was queued; given up",
                "store" if job.to_host else "load",
                job.job_id,
                self._job_timeout_s[job.to_host],
            )

    def _nrta_expire(self) -> None:
        """Retire the jobs a flush ``wait`` or a deadline gave up on.

        A job not yet submitted issued no DMA, so it is reported failed at once. A
        submitted one gets ``_NRTA_DRAIN_TIMEOUT_MS`` to complete: it is then
        reported as its DMAs ended, or, if they still have not completed, a load is
        quarantined (``_nrta_quarantine``) and a store stops the worker
        (``_set_fatal``).
        """
        with self._lock:
            if not self._expire:
                return
            expire, self._expire = self._expire, set()
            unsubmitted = [job for job in self._pending if job.job_id in expire]
            for job in unsubmitted:
                self._pending.remove(job)
        for job in unsubmitted:
            logger.error(
                "CPU offloading async %s job %d given up before its submit "
                "(readback gate %d/%d, graphs %d/%d); reported failed",
                "store" if job.to_host else "load",
                job.job_id,
                job.gate,
                self._gate.done_prefix,
                job.gate_graph,
                self._gate.done_graph,
            )
            job.failed = True
            job.args = None
            job.submit_start = job.submit_end = time.monotonic()
            self._nrta_retire(job)
        still_inflight: list[_NrtaJob] = []
        for job in self._inflight:
            if job.job_id not in expire or job.transfer is None:
                still_inflight.append(job)
                continue
            try:
                done = bool(self._nrta_finish_op(job.transfer, _NRTA_DRAIN_TIMEOUT_MS))
            except Exception as error:
                if self._nrta_finish_failed(job, error):
                    self._nrta_retire(job)
                continue
            if not done:
                # Released from the table only by finish or cancel; leave it there.
                reason = (
                    f"transfer still in flight {_NRTA_DRAIN_TIMEOUT_MS} ms after it "
                    "was given up"
                )
                if not job.to_host:
                    self._nrta_quarantine(job, reason)
                    self._nrta_retire(job)
                    continue
                job.transfer = None
                job.staging = None
                job.scatters.clear()
                self._set_fatal(job, reason)
                continue
            job.transfer = None
            # Landed: the next reap scatters and reports it.
            still_inflight.append(job)
        self._inflight = still_inflight

    def _nrta_finish(self, job: _NrtaJob) -> None:
        reaped = time.monotonic()
        logger.debug(
            "offload %s job=%d blocks=%d dma_ops=%d %.2f MiB staged=%d B "
            "gate_wait=%.2f ms submit=%.2f ms thread=%s submit->reap=%.2f ms "
            "prepare=%.2f ms ok=%s",
            "store" if job.to_host else "load",
            job.job_id,
            job.num_blocks,
            job.dma_ops,
            job.num_bytes / (1 << 20),
            job.staged_bytes,
            (job.submit_start - job.enqueued) * 1e3,
            (job.submit_end - job.submit_start) * 1e3,
            job.submit_thread,
            (reaped - job.submit_end) * 1e3,
            job.prepare_ms,
            not job.failed,
        )
        result = TransferResult(
            job_id=job.job_id,
            success=not job.failed,
            transfer_size=job.num_bytes,
            transfer_time=reaped - job.submit_start,
        )
        if self.verify_host_hash and result.success:
            # A store's staged rows are scattered (_nrta_retire) before this.
            self._host_hash_job(job.job_id, job.to_host, job.groups)
        with self._lock:
            if job.quarantined:
                self._quarantined.add(job.job_id)
            if self.verify and result.success:
                self._landed.append((job.job_id, job.to_host, job.groups, result))
            else:
                self._finished.append(result)
            self._outstanding.discard(job.job_id)

    def submit_store(
        self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool:
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)
        if self.xfer_mode == "async":
            return self._nrta_enqueue(job_id, src_spec, dst_spec.block_ids, True)
        return self._transfer(job_id, src_spec, dst_spec.block_ids, to_host=True)

    def submit_load(
        self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec
    ) -> bool:
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        if self.xfer_mode == "async":
            return self._nrta_enqueue(job_id, dst_spec, src_spec.block_ids, False)
        return self._transfer(job_id, dst_spec, src_spec.block_ids, to_host=False)

    def get_finished(self) -> list[TransferResult]:
        if self.xfer_mode == "async":
            self._raise_if_fatal()
            with self._lock:
                finished, self._finished = self._finished, []
            return finished
        finished, self._finished = self._finished, []
        return finished

    def wait(self, job_ids: set[int]) -> None:
        """Wait for a flush: the jobs whose device blocks are about to be reused.

        Each time ``_flush_timeout_s`` passes with none of them finishing, the rest
        are given up: a job not yet submitted is reported failed, a submitted one is
        drained first (see ``_nrta_expire``). A failed load is recomputed, a failed
        store is dropped from the host tier. Raises if the transfer thread is gone,
        or a given-up job cannot be retired.
        """
        if self.xfer_mode != "async":
            # Transfers complete inside submit_*; nothing is ever outstanding.
            return
        self._raise_if_fatal()
        self._nrta_kick()
        now = time.monotonic()
        warn_at = now + _STALL_WARNING_S
        give_up_at = now + self._flush_timeout_s
        given_up_at: float | None = None
        last_count = None
        while True:
            with self._lock:
                waiting = self._outstanding.intersection(job_ids)
                num_pending = len(self._pending)
            if not waiting:
                if self.verify:
                    # The caller reuses the flushed blocks next.
                    self.verify_landed()
                return
            self._raise_if_fatal()
            if not self._thread.is_alive():
                raise RuntimeError(
                    f"CPU offloading async jobs {sorted(waiting)} cannot finish: the "
                    "transfer thread is not running"
                )
            now = time.monotonic()
            if last_count is not None and len(waiting) < last_count:
                warn_at = now + _STALL_WARNING_S
                give_up_at = now + self._flush_timeout_s
            if given_up_at is None and now >= give_up_at:
                logger.error(
                    "CPU offloading async flush: no job finished for %.0f s, giving up on "
                    "jobs %s (pending=%d inflight=%d readback done=%d created=%d "
                    "graphs done=%d submitted=%d)",
                    self._flush_timeout_s,
                    sorted(waiting),
                    num_pending,
                    len(self._inflight),
                    self._gate.done_prefix,
                    self._gate.current(),
                    self._gate.done_graph,
                    self._gate.graphs(),
                )
                with self._lock:
                    self._expire |= waiting
                self._nrta_kick()
                given_up_at = now
            elif given_up_at is not None and now >= given_up_at + _NRTA_EXPIRE_GRACE_S:
                raise RuntimeError(
                    f"CPU offloading async flush: jobs {sorted(waiting)} were given up "
                    f"{_NRTA_EXPIRE_GRACE_S:.0f} s ago and have still not finished"
                )
            elif now >= warn_at:
                logger.warning(
                    "CPU offloading async wait stalled for %.0f s: jobs %s, pending=%d "
                    "inflight=%d readback done=%d created=%d graphs done=%d "
                    "submitted=%d transfer thread alive=%s",
                    _STALL_WARNING_S,
                    sorted(waiting),
                    num_pending,
                    len(self._inflight),
                    self._gate.done_prefix,
                    self._gate.current(),
                    self._gate.done_graph,
                    self._gate.graphs(),
                    self._thread.is_alive(),
                )
                warn_at = now + _STALL_WARNING_S
            last_count = len(waiting)
            time.sleep(_NRTA_POLL_S)

    def shutdown(self) -> None:
        if self._region is not None:
            # The views pin the region's buffer; drop them so it can unmap.
            self._host_tensors = []
            self._region.cleanup()
            self._region = None
        if self.xfer_mode != "async":
            return
        self._gate.remove_listener(self._nrta_kick)
        with self._wake:
            self._stopping = True
            self._wake.notify_all()
        self._thread.join(_NRTA_JOIN_TIMEOUT_S)


class NeuronCPUOffloadingSpec(CPUOffloadingSpec):
    """``CPUOffloadingSpec`` without the CUDA/XPU gate or the mmap region.

    ``cpu_bytes_to_use`` is all the host memory the connector takes on the ranks of
    one engine: the host tier plus each rank's staging memory, which comes off the
    tier. The scheduler and every worker build this spec from the same config, so
    they agree on ``num_chunks``.
    """

    def __init__(self, config):
        super().__init__(config)
        staging_bytes = self._staging_bytes_per_rank() * max(
            1, self.config.parallel.world_size
        )
        budget = int(self.extra_config.get("cpu_bytes_to_use") or 0)
        if budget and staging_bytes >= budget:
            raise ValueError(
                f"cpu_bytes_to_use ({budget / (1 << 30):.2f} GiB) does not cover the "
                f"{staging_bytes / (1 << 30):.2f} GiB of staging memory its "
                f"{self.config.parallel.world_size} ranks take in {self.xfer_mode} "
                "mode; raise cpu_bytes_to_use"
            )
        if budget and self.kv_bytes_per_chunk > 0:
            self.num_chunks = (budget - staging_bytes) // self.kv_bytes_per_chunk

    @property
    def xfer_mode(self) -> str:
        """``sync`` or ``async``, as the platform resolved it (``resolve_xfer_mode``)."""
        return _xfer_mode(self.extra_config)

    def _staging_bytes_per_rank(self) -> int:
        """The staging memory each rank allocates next to its host tier."""
        if self.xfer_mode == "async":
            return self._nrta_staging_bytes()
        return self._staging_buffer_bytes()

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            if self.blocks_per_chunk != 1:
                raise ValueError(
                    "Neuron CPU offloading supports blocks_per_chunk == 1 only; got "
                    f"{self.blocks_per_chunk}. Set tokens_per_hash == block_size."
                )
            if self.config.canonical_layout:
                raise ValueError(
                    "Neuron CPU offloading does not derive canonical page "
                    "mappings; remove canonical_layout from "
                    "kv_connector_extra_config."
                )
            self._validate_host_memory(kv_caches)
            self._warn_if_not_larger_than_hbm(kv_caches)
            # The async worker locks its staging arena in its init, so this
            # rank's reservation covers the init. Both modes commit the tier in
            # populate_host_tier.
            reserved = self._nrta_staging_bytes() if self.xfer_mode == "async" else 0
            with _reserve_host_memory(reserved, self._safety_fraction()):
                self._worker = NeuronCPUOffloadingWorker(
                    kv_caches=kv_caches,
                    num_cpu_blocks=self.num_chunks,
                    staging_buffer_bytes=self._staging_buffer_bytes(),
                    nrta_staging_bytes=self._nrta_staging_bytes(),
                    nrta_flush_timeout_s=float(
                        self.extra_config.get(
                            "async_flush_timeout_s", DEFAULT_NRTA_FLUSH_TIMEOUT_S
                        )
                    ),
                    nrta_load_timeout_s=float(
                        self.extra_config.get(
                            "async_load_timeout_s", DEFAULT_NRTA_LOAD_TIMEOUT_S
                        )
                    ),
                    nrta_store_timeout_s=float(
                        self.extra_config.get(
                            "async_store_timeout_s", DEFAULT_NRTA_STORE_TIMEOUT_S
                        )
                    ),
                    xfer_mode=self.xfer_mode,
                    verify=_config_flag(self.extra_config, "verify"),
                    verify_host_hash=_config_flag(
                        self.extra_config, "verify_host_hash"
                    ),
                    host_region=self._host_region(),
                )
        return self._worker

    def _host_region(self) -> Callable[[], SharedOffloadRegion] | None:
        """What maps the shared region the host tier lives in; None for a private tier."""
        return None

    def _safety_fraction(self) -> float:
        return float(
            self.extra_config.get(
                "host_memory_safety_fraction", DEFAULT_HOST_MEMORY_SAFETY_FRACTION
            )
        )

    @classmethod
    def build_metric_definitions(cls, extra_config):
        """Upstream's CPU offloading metrics plus the failed-transfer counters."""
        definitions = super().build_metric_definitions(extra_config)
        definitions[LOAD_FAILURES_METRIC] = OffloadingCounterMetadata(
            documentation=(
                "Number of CPU KV offloading loads that failed; the tokens they "
                "would have loaded are computed instead."
            ),
        )
        definitions[STORE_FAILURES_METRIC] = OffloadingCounterMetadata(
            documentation=(
                "Number of CPU KV offloading stores that failed; their blocks are "
                "dropped from the host tier."
            ),
        )
        return definitions

    def _staging_buffer_bytes(self) -> int:
        return int(
            self.extra_config.get("staging_buffer_bytes", DEFAULT_STAGING_BUFFER_BYTES)
        )

    def _nrta_staging_bytes(self) -> int:
        return int(
            self.extra_config.get("async_staging_bytes", DEFAULT_NRTA_STAGING_BYTES)
        )

    def _warn_if_not_larger_than_hbm(self, kv_caches: CanonicalKVCaches) -> None:
        """Warn when the host tier cannot hold more than the HBM prefix cache.

        Every full block is written through to the host tier and a lookup refreshes
        both tiers, so they keep about the same LRU order and a host tier no larger
        than HBM holds about a subset of it: almost no hit comes from the host.
        """
        if not kv_caches.tensors:
            return
        device_blocks = kv_caches.tensors[0].tensor.shape[0]
        if self.num_chunks > device_blocks:
            return
        groups = getattr(self.config, "groups", None) or ()
        tokens_per_block = groups[0].tokens_per_block if groups else None

        def size(blocks: int) -> str:
            if tokens_per_block is None:
                return f"{blocks} blocks"
            return f"{blocks * tokens_per_block / 1e6:.1f}M tokens"

        logger.warning(
            "CPU offloading host tier holds %s, no more than the HBM prefix cache "
            "(%s); host hits will be rare. Raise cpu_bytes_to_use above the HBM "
            "pool for the host tier to add hits",
            size(self.num_chunks),
            size(device_blocks),
        )

    def _validate_host_memory(self, kv_caches: CanonicalKVCaches) -> None:
        """Refuse a ``cpu_bytes_to_use`` a host cannot back.

        ``cpu_bytes_to_use`` is the budget across the ranks of one engine:
        upstream divides it by ``world_size`` when sizing ``num_chunks``, then
        every rank allocates ``num_chunks`` pages of its own shard. Each
        data-parallel engine takes its own budget; the platform checks the engines
        of a host together before they start
        (``NeuronPlatform._check_offloading_host_memory_across_dp``).
        ``_empty_unfilled`` allocates the pages without a fill, because every
        worker runs with deterministic algorithms on and a plain torch.empty then
        writes every page. ``populate_host_tier`` commits them once warmup is
        done: it populates them in sync mode and page-locks them in nrta mode. A
        budget that the host cannot back then OOM-kills the container. So this
        early check counts the whole tier of a rank (``per_rank_bytes``) in both
        modes, with ``host_memory_safety_fraction`` > 0. ``populate_host_tier``
        checks again before it commits.

        Each host must hold the shards of the ranks it runs. Every rank reads
        its host's available memory before any rank allocates, and every rank
        checks the same per-host table, so all ranks reach the same decision.
        Other servers on the host are counted when each rank commits its memory
        (``_reserve_host_memory``).

        A rank also allocates its staging memory, which comes out of
        ``cpu_bytes_to_use`` (see ``__init__``): the sync staging buffer in sync
        mode, the page-locked nrta arena in nrta mode, so every rank's lock limit is
        checked here too.
        """
        fraction = float(
            self.extra_config.get(
                "host_memory_safety_fraction", DEFAULT_HOST_MEMORY_SAFETY_FRACTION
            )
        )
        self._check_ranks_agree(fraction)
        nrta = self.xfer_mode == "async"
        page_bytes = sum(tensor.page_size_bytes for tensor in kv_caches.tensors)
        tier_bytes = self.num_chunks * page_bytes
        max_page = max(
            (tensor.page_size_bytes for tensor in kv_caches.tensors), default=0
        )
        # The sync buffer (sync mode) or the page-locked nrta arena (nrta mode).
        staging_bytes = (
            self._nrta_staging_bytes()
            if nrta
            else max(self._staging_buffer_bytes(), max_page)
        )
        locked_bytes = tier_bytes + staging_bytes if nrta else 0
        per_rank_bytes = tier_bytes + staging_bytes
        world_size = max(1, self.config.parallel.world_size)
        self._check_budget(
            tier_bytes * world_size, staging_bytes * world_size, page_bytes
        )
        available_here = _cgroup_available_bytes()
        logger.info(
            "Neuron CPU offloading capacity: %d blocks x %.2f MiB/block/rank = "
            "%.2f GiB per rank, %.2f GiB across %d ranks; with staging %.2f GiB "
            "per rank; %s GiB available on this host",
            self.num_chunks,
            page_bytes / (1 << 20),
            tier_bytes / (1 << 30),
            tier_bytes * world_size / (1 << 30),
            world_size,
            per_rank_bytes / (1 << 30),
            "unknown"
            if available_here is None
            else f"{available_here / (1 << 30):.1f}",
        )
        if fraction <= 0 and not nrta:
            return
        entries = _gather_host_memory(
            (
                socket.gethostname(),
                available_here,
                per_rank_bytes,
                _memlock_shortfall(locked_bytes) if nrta else None,
            )
        )
        shortfalls = sorted(
            {(host, shortfall) for host, _, _, shortfall in entries if shortfall}
        )
        if shortfalls:
            host, shortfall = shortfalls[0]
            raise ValueError(
                f"The async copy mode page-locks its host memory, and on {host} "
                f"{shortfall}. Raise the limit (ulimit -l unlimited, or --ulimit "
                "memlock=-1 for a container), or set xfer_mode to sync in "
                "kv_connector_extra_config"
            )
        if fraction <= 0:
            return
        short = _short_host(entries, fraction)
        if short is None:
            return
        host, need, ranks, available = short
        # cpu_bytes_to_use covers the staging too, so each rank may take its share.
        max_budget = available * fraction / ranks * world_size
        raise ValueError(
            f"cpu_bytes_to_use needs {need / (1 << 30):.2f} GiB of host memory on "
            f"{host} for its {ranks} ranks (with their staging buffers) but only "
            f"{available / (1 << 30):.2f} GiB is available; lower cpu_bytes_to_use "
            f"to at most {max_budget / (1 << 30):.2f} GiB, or set "
            "host_memory_safety_fraction=0 in kv_connector_extra_config to skip "
            "this check"
        )

    def _check_ranks_agree(self, fraction: float) -> None:
        """Refuse ranks whose copy settings differ.

        Each node's launcher resolves ``auto`` on its own (``resolve_xfer_mode``),
        so two nodes can pick different modes, for example under different lock
        limits. The host memory gathers depend on the mode and on ``fraction``.
        Ranks that differ would wait on each other's gather until a timeout.
        Their ``num_chunks`` would also differ from what the scheduler hands out.
        So every rank first compares these settings in one gather.
        """
        own = (
            socket.gethostname(),
            self.xfer_mode,
            int(self.num_chunks),
            fraction,
        )
        others = sorted(
            {entry for entry in _all_gather(own) if tuple(entry[1:]) != own[1:]}
        )
        if not others:
            return
        host, mode, num_chunks, other_fraction = others[0]
        raise ValueError(
            f"The ranks of this engine do not agree on their CPU offloading "
            f"settings. On {own[0]}: xfer_mode={own[1]}, {own[2]} host blocks, "
            f"host_memory_safety_fraction={own[3]}. On {host}: xfer_mode={mode}, "
            f"{num_chunks} host blocks, host_memory_safety_fraction={other_fraction}. "
            "Each node resolves xfer_mode auto on its own. Set xfer_mode in "
            "kv_connector_extra_config, or give every node the same lock limit "
            "(ulimit -l) and the same kv_connector_extra_config"
        )

    def populate_host_tier(self) -> None:
        """Make this rank's host tier resident, once warmup is done.

        The tier is not resident after the init (``_empty_unfilled``). So the
        compile, whose host memory peaks well above what the server keeps, runs
        before the tier takes any. It is committed here, before the engine serves:
        populated in sync mode, page-locked in nrta mode. A host that cannot back
        it fails at startup, not once the tier fills.

        With ``host_memory_safety_fraction`` > 0, every rank first reads its host's
        available memory again. A host whose ranks' tiers exceed that fraction of
        it is refused here, because a populate past the cgroup limit is OOM-killed,
        not failed. Every rank calls this and checks the same per-host table, so
        all ranks reach the same decision. Each rank then reserves its tier while
        it populates it (``_reserve_host_memory``). Other servers and engines on
        the host that commit at the same time are then counted too.
        """
        worker = self._worker
        if worker is None:
            return
        fraction = float(
            self.extra_config.get(
                "host_memory_safety_fraction", DEFAULT_HOST_MEMORY_SAFETY_FRACTION
            )
        )
        if fraction > 0:
            entries = _gather_host_memory(
                (
                    socket.gethostname(),
                    _cgroup_available_bytes(),
                    worker.host_bytes,
                    None,
                )
            )
            short = _short_host(entries, fraction)
            if short is not None:
                host, need, ranks, available = short
                world_size = max(1, self.config.parallel.world_size)
                max_budget = (
                    available * fraction / ranks + self._staging_bytes_per_rank()
                ) * world_size
                raise ValueError(
                    f"the CPU offloading host tier takes {need / (1 << 30):.2f} GiB on "
                    f"{host} for its {ranks} ranks, but after warmup only "
                    f"{available / (1 << 30):.2f} GiB of host memory is available. "
                    f"Lower cpu_bytes_to_use to at most {max_budget / (1 << 30):.2f} GiB"
                )
        start = time.perf_counter()
        with _reserve_host_memory(worker.host_bytes, fraction):
            worker.populate_host_tier()
        logger.info(
            "CPU offloading host tier resident: %.2f GiB on this rank in %.1f s",
            worker.host_bytes / (1 << 30),
            time.perf_counter() - start,
        )

    def _check_budget(
        self, allocated_bytes: int, staging_bytes: int, page_bytes: int
    ) -> None:
        """Refuse a host tier that, with its staging, is larger than ``cpu_bytes_to_use``.

        ``num_chunks`` comes from the bytes one block takes in the first KV cache
        tensor, less the staging memory (see ``__init__``); this worker allocates
        the pages of the regions it registered. Where the two disagree,
        ``cpu_bytes_to_use`` is no longer the host memory the connector takes: more
        is refused, less is logged.
        """
        budget = self.extra_config.get("cpu_bytes_to_use")
        if not budget:
            return
        budget = int(budget)
        upstream_page = getattr(self.config, "worker_kv_bytes_per_block", None)
        if allocated_bytes + staging_bytes > budget:
            raise ValueError(
                f"the CPU offloading host tier takes {allocated_bytes / (1 << 30):.2f} "
                f"GiB and its staging {staging_bytes / (1 << 30):.2f} GiB, more than "
                f"cpu_bytes_to_use ({budget / (1 << 30):.2f} GiB): {page_bytes} B per "
                f"block per rank registered, {upstream_page} B sized by vLLM"
            )
        if upstream_page and upstream_page != page_bytes:
            logger.warning(
                "CPU offloading host tier takes %.2f GiB of cpu_bytes_to_use=%.2f "
                "GiB: %d B per block per rank registered, %d B sized by vLLM",
                allocated_bytes / (1 << 30),
                budget / (1 << 30),
                page_bytes,
                upstream_page,
            )


class NeuronTieringOffloadingSpec(NeuronCPUOffloadingSpec, TieringOffloadingSpec):
    """``TieringOffloadingSpec`` on Neuron: secondary tiers (``fs`` and others)
    behind the Neuron host tier.

    The secondary tiers run in the scheduler process and read and write host
    blocks through upstream's ``SharedOffloadRegion``, a file in /dev/shm. So each
    worker's host tier is its slots of that region instead of private memory. The
    worker maps the region when it commits the tier, after warmup
    (``NeuronCPUOffloadingSpec.populate_host_tier``), before the scheduler maps it.
    The scheduler removes the file at shutdown (``get_manager``). Copies run in
    sync mode only, on one node, without pipeline parallelism
    (``resolve_xfer_mode``).

    A rank's slot holds its K and V slabs, not upstream's layout, so the disk
    files are never shared across parallel layouts (``is_parallelism_agnostic``
    and ``replicated_layout`` are off). ``verify_host_hash`` is refused: a block
    promoted from a secondary tier has no store of this worker to compare with.
    """

    def __init__(self, config):
        config = dataclasses.replace(
            config,
            parallel=dataclasses.replace(
                config.parallel, is_parallelism_agnostic=False
            ),
            replicated_layout=False,
        )
        super().__init__(config)
        if _config_flag(self.extra_config, "verify_host_hash"):
            raise ValueError(
                "verify_host_hash does not support secondary tiers "
                "(TieringOffloadingSpec); remove it from kv_connector_extra_config"
            )

    def get_manager(self):
        if self._manager is None:
            super().get_manager()
            # The worker that creates the region file never shuts its connector
            # down (NeuronWorker.shutdown calls the runner's no-op
            # ensure_kv_transfer_shutdown). EngineCore shuts the scheduler down
            # after the executor, so the scheduler's region removes the file.
            self._scheduler_mmap._creator = True
        return self._manager

    def _warn_if_not_larger_than_hbm(self, kv_caches: CanonicalKVCaches) -> None:
        # Hits come from the secondary tiers through the host tier, too.
        if not self.secondary_tier_configs:
            super()._warn_if_not_larger_than_hbm(kv_caches)

    def _host_region(self) -> Callable[[], SharedOffloadRegion]:
        return functools.partial(
            SharedOffloadRegion,
            engine_id=self.config.engine_id,
            num_chunks=self.num_chunks,
            rank=self.config.parallel.rank,
            kv_bytes_per_chunk=self.kv_bytes_per_chunk,
            cpu_page_size=self.cpu_page_size_per_worker,
        )


class NeuronOffloadingConnectorWorker(OffloadingConnectorWorker):
    """Registers Neuron's K/V slabs as two regions per layer, and drains the
    runner's in-flight async output before any step that copies."""

    def __init__(self, spec, vllm_config, kv_cache_config):
        super().__init__(spec, vllm_config, kv_cache_config)
        self._async_output_drain: Callable[[], None] | None = None
        # Set from the (rank-identical) metadata, not from this rank's own
        # queue: a non-writer rank has no stores queued, but every rank must
        # make the same drain decision, because MRv2's lazy TP sampling
        # collective must not be materialized on only some ranks.
        self._stores_deferred = False
        self._drained_this_step = False
        self._nrta = False
        # nrta with the byte check on: landed jobs are checked here.
        self._verify_landed = False
        # The nrta gate needs both (see the module docstring); None = unknown.
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        self._async_scheduling = getattr(scheduler_config, "async_scheduling", None)
        self._speculative = getattr(vllm_config, "speculative_config", None) is not None
        self._connector_worker_meta = NeuronOffloadingWorkerMetadata()
        # job id -> destination device blocks of an in-flight load, the blocks of
        # failed loads not yet reported to the scheduler, and the requests whose
        # load failed as a whole (see get_finished).
        self._load_block_ids: dict[int, list[int]] = {}
        self._load_error_block_ids: set[int] = set()
        self._failed_recving: set[str] = set()

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Upstream's ``get_finished``, which asserts success, plus failed jobs.

        A failed job has completed and is reported completed, so the scheduler
        releases its host blocks; a failed load's request is still a finished
        receive. A failed store is named in the worker metadata, and the scheduler
        drops its blocks. A failed load is a late cache miss. Under
        ``kv_load_failure_policy=recompute``, vLLM computes what it would have
        loaded. The request's next lookup takes no host hit
        (``NeuronOffloadingConnector._failed_load_requests``). How it is reported:

        - no DMA can touch its device blocks, one KV cache group: its blocks are
          load errors, and only they are computed again;
        - no DMA can touch them, several groups (vLLM's block-level load errors
          need block ids unique across groups): the request is a failed receive,
          computed again from its start;
        - quarantined (``NeuronCPUOffloadingWorker._nrta_quarantine``): a failed
          receive, and its device blocks go to the scheduler in the metadata, so
          they are never handed out again and the request runs in other blocks.
        """
        assert self.worker is not None
        finished_recving: set[str] = set()
        meta = self._connector_worker_meta
        for result in self.worker.get_finished():
            job_id = result.job_id
            req_id = self._load_jobs.pop(job_id, None)
            block_ids = self._load_block_ids.pop(job_id, None)
            if result.success:
                if (
                    result.transfer_time is not None
                    and result.transfer_size is not None
                ):
                    stats = meta.transfer_stats
                    (stats.load if req_id is not None else stats.store).record(
                        result.transfer_size, result.transfer_time
                    )
            elif req_id is not None:
                meta.failed_loads.add(job_id)
                num_groups = len(self.kv_cache_config.kv_cache_groups)
                if self.worker.pop_quarantined(job_id):
                    how = "a failed receive, with its device blocks quarantined"
                    meta.quarantined_blocks.update(block_ids or ())
                    self._failed_recving.add(req_id)
                elif num_groups != 1:
                    how = f"a failed receive ({num_groups} KV cache groups)"
                    self._failed_recving.add(req_id)
                else:
                    how = "load errors"
                    self._load_error_block_ids.update(block_ids or ())
                logger.error(
                    "CPU offloading load job %d of request %s (%d blocks) failed; "
                    "reported as %s, so its tokens are computed instead",
                    job_id,
                    req_id,
                    len(block_ids or ()),
                    how,
                )
            else:
                logger.error(
                    "CPU offloading store job %d failed; the scheduler drops its "
                    "host blocks",
                    job_id,
                )
                meta.failed_stores.add(job_id)
            meta.mark_completed(job_id)
            if req_id is not None:
                finished_recving.add(req_id)
        return set(), finished_recving

    def take_load_error_block_ids(self) -> set[int]:
        block_ids, self._load_error_block_ids = self._load_error_block_ids, set()
        return block_ids

    def take_failed_recving(self) -> set[str]:
        req_ids, self._failed_recving = self._failed_recving, set()
        return req_ids

    def build_connector_worker_meta(self) -> NeuronOffloadingWorkerMetadata | None:
        if not self._connector_worker_meta.completed_jobs:
            return None
        meta = self._connector_worker_meta
        self._connector_worker_meta = NeuronOffloadingWorkerMetadata()
        return meta

    def set_async_output_drain(self, drain: Callable[[], None]) -> None:
        """Register the runner's "read the in-flight step's output back" hook."""
        self._async_output_drain = drain

    def _drain(self) -> None:
        """Read the in-flight step's async output back on this thread.

        Raises when async scheduling is on and the runner registered no drain:
        the copy that follows could then wait on the same execution as the
        executor's output thread, and one of the two would never wake (see the
        module docstring). Without async scheduling no output is in flight.
        """
        if self._async_output_drain is not None:
            self._async_output_drain()
        elif self._async_scheduling:
            raise RuntimeError(
                "CPU KV offloading must read the in-flight async output back before "
                "this copy, and the model runner registered no drain (its KV cache "
                "init must call register_async_output_drain)"
            )

    def _drain_before_copies(self, metadata) -> None:
        if self._verify_landed:
            # The check reads device blocks on this thread. Drain on every step
            # so every rank makes the same drain decision.
            self._drain()
            self.worker.verify_landed()
            return
        if self._nrta:
            # nrta copies wait on READBACK_GATE instead. Only a flush wait() blocks on
            # it, and on one rank (UniProcExecutor) no other thread reads outputs back.
            # With several ranks, skipping the drain relies on every rank reading its
            # outputs back on its own output thread. vLLM does that only because a KV
            # connector gives the executor a kv_output_aggregator, which makes every
            # rank reply; without it only output_rank reads back, and the other ranks'
            # gates would stay closed (register_kv_caches checks the executor).
            if metadata.jobs_to_flush and self.spec.config.parallel.world_size == 1:
                self._drain()
            return
        if self._stores_deferred or metadata.load_jobs or metadata.jobs_to_flush:
            self._drain()
            if not self._drained_this_step:
                self._drained_this_step = True
                logger.debug("kv-offload drained the async output before KV copies")

    def handle_preemptions(self, kv_connector_metadata) -> None:
        # Submits the stores deferred from the previous step.
        self._drained_this_step = False
        self._drain_before_copies(kv_connector_metadata)
        super().handle_preemptions(kv_connector_metadata)

    def start_kv_transfers(self, metadata) -> None:
        # Submits any stores still deferred, then this step's loads.
        for job_id, entry in metadata.load_jobs.items():
            dst_spec = getattr(entry, "dst_spec", None)
            if dst_spec is not None:
                self._load_block_ids[job_id] = [int(b) for b in dst_spec.block_ids]
        self._drain_before_copies(metadata)
        super().start_kv_transfers(metadata)
        self._stores_deferred = False

    def prepare_store_kv(self, metadata) -> None:
        super().prepare_store_kv(metadata)
        # These stores are submitted at the start of the next step.
        self._stores_deferred = bool(metadata.store_jobs)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        kv_cache_config = self.kv_cache_config
        num_blocks = kv_cache_config.num_blocks
        # The scheduler side builds its transfer specs over these groups only.
        offloaded_groups = [
            kv_cache_config.kv_cache_groups[group_id]
            for group_id in get_offloading_group_ids(kv_cache_config)
        ]

        # layer_name -> (K region, V region), plus that layer's region page size
        layer_regions: dict[str, tuple[torch.Tensor, ...]] = {}
        region_page_size: dict[str, int] = {}
        for kv_cache_group in offloaded_groups:
            group_kv_cache_spec = kv_cache_group.kv_cache_spec
            if isinstance(group_kv_cache_spec, UniformTypeKVCacheSpecs):
                per_layer_specs = group_kv_cache_spec.kv_cache_specs
            else:
                per_layer_specs = {}
            for layer_name in kv_cache_group.layer_names:
                layer_kv_cache_spec = per_layer_specs.get(
                    layer_name, group_kv_cache_spec
                )
                if not isinstance(layer_kv_cache_spec, AttentionSpec):
                    raise NotImplementedError(
                        "Neuron CPU offloading supports attention layers only; "
                        f"{layer_name} has "
                        f"{type(layer_kv_cache_spec).__name__}"
                    )
                page = layer_kv_cache_spec.page_size_bytes
                if page != layer_kv_cache_spec.unpadded_page_size_bytes:
                    raise NotImplementedError(
                        f"{layer_name} uses a padded page ({page} bytes padded "
                        f"vs {layer_kv_cache_spec.unpadded_page_size_bytes} "
                        "unpadded); Neuron CPU offloading requires unpadded pages"
                    )
                if page % 2 != 0:
                    raise ValueError(
                        f"{layer_name} page size {page} is odd and cannot split "
                        "into K and V slabs"
                    )
                slab_page = page // 2

                cache = kv_caches[layer_name]
                if cache.shape[0] != 2:
                    raise ValueError(
                        "expected Neuron's (2, num_blocks, ...) K/V-slab layout, "
                        f"got {tuple(cache.shape)} for {layer_name}"
                    )
                if cache.shape[1] != num_blocks:
                    raise ValueError(
                        f"{layer_name}: slab has {cache.shape[1]} blocks, "
                        f"kv_cache_config says {num_blocks}"
                    )

                regions = []
                for slab_index in range(2):
                    slab = cache[slab_index]
                    if not slab.is_contiguous():
                        raise ValueError(
                            f"{layer_name} slab {slab_index} is not contiguous"
                        )
                    element_size = slab.element_size()
                    byte_offset = slab.storage_offset() * element_size
                    stride_bytes = slab.stride(0) * element_size
                    if stride_bytes != slab_page:
                        raise ValueError(
                            f"{layer_name} slab {slab_index}: block stride "
                            f"{stride_bytes} != half page {slab_page}"
                        )
                    regions.append(
                        torch.tensor([], dtype=torch.int8, device=slab.device).set_(
                            slab.untyped_storage(),
                            byte_offset,
                            (num_blocks, slab_page),
                            (slab_page, 1),
                        )
                    )
                layer_regions[layer_name] = tuple(regions)
                region_page_size[layer_name] = slab_page

        # Layers whose K (or V) slab aliases the same bytes share one region.
        block_tensors: list[CanonicalKVCacheTensor] = []
        layer_data_refs: dict[str, list[CanonicalKVCacheRef]] = {}
        region_index: dict[tuple[int, tuple[int, ...]], int] = {}
        for layer_name, regions in layer_regions.items():
            slab_page = region_page_size[layer_name]
            refs: list[CanonicalKVCacheRef] = []
            for region in regions:
                key = (region.data_ptr(), region.stride())
                index = region_index.get(key)
                if index is None:
                    block_tensors.append(
                        CanonicalKVCacheTensor(tensor=region, page_size_bytes=slab_page)
                    )
                    index = len(block_tensors) - 1
                    region_index[key] = index
                refs.append(
                    CanonicalKVCacheRef(
                        tensor_idx=index,
                        page_size_bytes=slab_page,
                        # Canonical (parallelism-free) mappings are not derived
                        # for the split layout, so replicated-layout dedup and
                        # the canonical copy plans stay off.
                        mapping=None,
                    )
                )
            layer_data_refs[layer_name] = refs

        group_data_refs: list[list[CanonicalKVCacheRef]] = []
        for kv_cache_group in offloaded_groups:
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in kv_cache_group.layer_names:
                group_refs += layer_data_refs[layer_name]
            group_data_refs.append(group_refs)

        logger.info(
            "Neuron offloading registration: %d layers -> %d regions, "
            "num_blocks=%d, region page=%d B",
            len(layer_regions),
            len(block_tensors),
            num_blocks,
            next(iter(region_page_size.values())) if region_page_size else 0,
        )

        self._init_worker(
            CanonicalKVCaches(tensors=block_tensors, group_data_refs=group_data_refs)
        )
        self._nrta = getattr(self.worker, "xfer_mode", "sync") == "async"
        self._verify_landed = self._nrta and bool(getattr(self.worker, "verify", False))
        if self._nrta and self._async_scheduling is False:
            # No async output, no readback: the gate would never open.
            raise ValueError(
                "xfer_mode=async needs async scheduling. Set xfer_mode to auto or "
                "sync in kv_connector_extra_config, or drop --no-async-scheduling"
            )
        if self._nrta and self._speculative:
            # A readback proves the target graph done, not the draft graph after it.
            raise ValueError(
                "xfer_mode=async does not support speculative decoding. Set "
                "xfer_mode to auto or sync in kv_connector_extra_config"
            )
        if self._nrta and self.spec.config.parallel.world_size > 1:
            parallel_config = getattr(self.vllm_config, "parallel_config", None)
            backend = getattr(parallel_config, "distributed_executor_backend", None)
            if backend is not None and backend not in _NRTA_EXECUTORS:
                # See _drain_before_copies: every rank must read its outputs back.
                raise ValueError(
                    "xfer_mode=async needs every rank to read its "
                    "async outputs back, which vLLM's "
                    f"{'/'.join(_NRTA_EXECUTORS)} executors do with a KV connector; "
                    f"got distributed_executor_backend={backend!r}"
                )


class NeuronOffloadingConnector(OffloadingConnector):
    """``OffloadingConnector`` with the Neuron-aware worker."""

    # Transfer jobs the scheduler has retired so far (see `lookup_deferred`).
    _completions = 0

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        # Store and load jobs some rank reported failed, until their last rank
        # reports, and the device blocks taken out of use (see _quarantine).
        self._failed_stores: set[int] = set()
        self._failed_loads: set[int] = set()
        self._quarantined_blocks: set[int] = set()
        if self.connector_worker is not None:
            self.connector_worker = NeuronOffloadingConnectorWorker(
                self.connector_worker.spec, vllm_config, kv_cache_config
            )

    # ── scheduler side: deferred lookups and failed jobs ────────────────────

    def _deferred_lookups(self) -> dict[str, int]:
        """request id -> ``_completions`` when its last lookup was deferred."""
        return self.__dict__.setdefault("_deferred_lookups_by_req", {})

    def _failed_load_requests(self) -> set[str]:
        """Requests a load of which failed, whose next lookup takes no host hit.

        A failed load releases its host chunks, which stay ready. vLLM looks the
        request up again after a failed receive, which starts over from token 0.
        It also does so after load errors that leave no computed token. That lookup would
        load the same chunks. A failure that repeats would then retry the load
        instead of computing the tokens. A quarantined load would also take more
        device blocks out of use each time. So the next lookup that is not
        deferred reports no hit, and the tokens are computed.
        """
        return self.__dict__.setdefault("_failed_load_req_ids", set())

    def _note_lookup(self, request_id: str, hit: int | None) -> None:
        if hit is None:
            self._deferred_lookups()[request_id] = self._completions
        else:
            self._deferred_lookups().pop(request_id, None)

    def lookup_deferred(self, request_id: str) -> bool:
        """Whether this request's last lookup was deferred and no job finished since.

        The upstream lookup defers (returns None) while a chunk it needs is being
        loaded for another request, is still being stored, or the request has
        transfers of its own. Each of those ends with a job finishing, so until one
        does, the next lookup defers again and a prefill step for the request
        would schedule nothing.
        """
        if isinstance(
            getattr(self.connector_scheduler, "manager", None), TieringOffloadingManager
        ):
            # A secondary tier's lookup or promotion ends without a worker job,
            # which _completions does not count.
            return False
        deferred_at = self._deferred_lookups().get(request_id)
        return deferred_at is not None and deferred_at == self._completions

    def update_connector_output(self, connector_output) -> None:
        scheduler = self.connector_scheduler
        assert scheduler is not None
        meta = connector_output.kv_connector_worker_meta
        jobs_before = len(scheduler._jobs)
        if isinstance(meta, NeuronOffloadingWorkerMetadata):
            # Before upstream frees any block of a finished receive.
            self._quarantine(meta.quarantined_blocks)
            self._failed_stores.update(meta.failed_stores)
            self._failed_loads.update(meta.failed_loads)
            # While upstream still holds the jobs, so their requests are known.
            for job_id in meta.failed_loads:
                status = scheduler._jobs.get(job_id)
                if status is not None:
                    self._failed_load_requests().add(status.req_id)
        if self._failed_stores and isinstance(meta, OffloadingWorkerMetadata):
            self._retire_failed_stores(meta)
        super().update_connector_output(connector_output)
        if self._failed_loads:
            # Counted once per job, when its last rank has reported it.
            retired = {job for job in self._failed_loads if job not in scheduler._jobs}
            self._failed_loads -= retired
            for _ in retired:
                scheduler._connector_stats.increase_counter(LOAD_FAILURES_METRIC)
        if len(scheduler._jobs) < jobs_before:
            self._completions += 1

    def _quarantine(self, block_ids: set[int]) -> None:
        """Never hand out these device blocks again: a DMA may still write them.

        They belong to a load reported as a failed receive (see
        ``NeuronCPUOffloadingWorker._nrta_quarantine``), whose request still holds
        them: upstream frees its blocks only once every rank has reported the
        receive, after this call. The extra reference taken here keeps each block
        out of the free pool for the life of the engine.
        """
        new = block_ids - self._quarantined_blocks
        if not new:
            return
        assert self._kv_cache_manager is not None
        pool = self._kv_cache_manager.block_pool
        pool.touch([pool.blocks[block_id] for block_id in sorted(new)])
        self._quarantined_blocks |= new
        logger.warning(
            "CPU offloading: %d device blocks of a load whose DMAs may still run are "
            "out of use for good (%d in all)",
            len(new),
            len(self._quarantined_blocks),
        )

    def _retire_failed_stores(self, meta: OffloadingWorkerMetadata) -> None:
        """Retire each failed store whose last rank reports in ``meta``.

        Upstream would mark its keys stored. They are dropped instead
        (``complete_store(success=False)``), and the request's store index goes
        back to the first of them, so a request still running stores them again
        rather than leaving a hole that hides every later block of its prefix.
        The rest mirrors upstream's completion bookkeeping, and the job is taken
        out of ``meta`` so upstream does not complete it a second time.
        """
        scheduler = self.connector_scheduler
        failed_stores = self._failed_stores
        for job_id in [job for job in meta.completed_jobs if job in failed_stores]:
            status = scheduler._jobs.get(job_id)
            count = meta.completed_jobs[job_id]
            if status is None:
                failed_stores.discard(job_id)  # stale: dropped by a reset
                continue
            if status.pending_count > count:
                continue  # other ranks have not reported yet
            del meta.completed_jobs[job_id]
            failed_stores.discard(job_id)
            req_status = scheduler._req_status[status.req_id]
            scheduler.manager.complete_store(
                status.keys, req_status.req_context, success=False
            )
            for group_state in req_status.group_states:
                indexes = [
                    index
                    for index, key in enumerate(group_state.offload_keys)
                    if key in status.keys
                ]
                if indexes:
                    group_state.next_stored_chunk_idx = min(
                        group_state.next_stored_chunk_idx, min(indexes)
                    )
            if scheduler._block_id_to_pending_jobs:
                scheduler._remove_pending_job(job_id, status.fenced_block_ids)
                if req_status.req.is_finished():
                    scheduler._remove_pending_job(
                        job_id, status.deferred_fence_block_ids
                    )
            del scheduler._jobs[job_id]
            req_status.transfer_jobs.remove(job_id)
            if req_status.finished_signaled and not req_status.transfer_jobs:
                del scheduler._req_status[status.req_id]
            scheduler._connector_stats.increase_counter(STORE_FAILURES_METRIC)
            logger.warning(
                "CPU offloading store job %d of request %s failed on a rank; "
                "dropped its %d blocks from the host tier",
                job_id,
                status.req_id,
                len(status.keys),
            )

    def request_finished(self, request, block_ids):
        self._deferred_lookups().pop(request.request_id, None)
        self._failed_load_requests().discard(request.request_id)
        return super().request_finished(request, block_ids)

    def request_finished_all_groups(self, request, block_ids):
        self._deferred_lookups().pop(request.request_id, None)
        self._failed_load_requests().discard(request.request_id)
        return super().request_finished_all_groups(request, block_ids)

    def get_block_ids_with_load_errors(self) -> set[int]:
        if self.connector_worker is None:
            return set()
        return self.connector_worker.take_load_error_block_ids()

    def get_transfer_results(self, finished_req_ids: set[str]):
        """Upstream's results plus the requests whose load failed as a whole.

        Each is also a finished receive in the same results (see
        ``NeuronOffloadingConnectorWorker.get_finished``), as vLLM requires.
        """
        results = super().get_transfer_results(finished_req_ids)
        if self.connector_worker is not None:
            results.failed_recving.update(self.connector_worker.take_failed_recving())
        return results

    def get_num_new_matched_tokens(
        self, request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        # Same cap as the HBM prefix cache: segmented prefill needs a block-aligned prior.
        hit, load_async = super().get_num_new_matched_tokens(
            request, num_computed_tokens
        )
        self._note_lookup(request.request_id, hit)
        if hit is not None and request.request_id in self._failed_load_requests():
            # A retry after a failed load computes the tokens (see _failed_load_requests).
            self._failed_load_requests().discard(request.request_id)
            return 0, False
        if not hit:
            return hit, load_async
        block_size = self._vllm_config.cache_config.block_size
        limit = (request.num_tokens - 1) // block_size * block_size
        hit = min(hit, max(0, limit - num_computed_tokens))
        return hit, bool(hit)

    def populate_host_tier(self) -> None:
        """Make the host tier resident; see ``NeuronCPUOffloadingSpec.populate_host_tier``.

        A spec the platform did not swap in (a ``spec_name`` other than
        ``CPUOffloadingSpec`` or ``TieringOffloadingSpec``) has no such method and
        is left as it is.
        """
        if self.connector_worker is None:
            return
        populate = getattr(self.connector_worker.spec, "populate_host_tier", None)
        if populate is not None:
            populate()

    def set_async_output_drain(self, drain: Callable[[], None]) -> None:
        """Called by the Neuron model runners once the connector is registered.

        ``drain`` must read the runner's newest un-read async output back on the
        calling thread (a no-op when there is none or async scheduling is off).
        """
        if self.connector_worker is not None:
            self.connector_worker.set_async_output_drain(drain)
