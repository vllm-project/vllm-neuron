# SPDX-License-Identifier: Apache-2.0
"""Host-resident PLE n-gram table (below TP 32 when ``ple_device.place`` puts it on the host: :func:`enable`).

Device placement (TP >= 32): the PLE n-gram table is a model parameter (row-sharded over TP, FP8 bytes for the FP8
checkpoint), the n-gram ids are hashed in the graph, and the looked-up rows are all-reduced. Nothing in this module
runs.

Host placement (ple_device): the table is never on the device. Every worker process memory-maps the checkpoint's
``ngram_embedding.shard_{0..S-1}.weight`` read-only (one page cache shared by all TP ranks and DP replicas). In each
step the graph hashes the n-gram ids, ``v2._host_ple_rows`` (a graph break) gathers the rows ``[T, heads * D]`` on the
host and sends them back: the raw e4m3fn bytes (``uint8``) for the FP8 checkpoint, decoded on the device by the same
exact arithmetic decode as the device placement (``parallel.e4m3fn_bytes_to`` x ``ngram_scale``), or the rows in the
checkpoint dtype for a BF16 checkpoint. Every rank gets the full rows (no row sharding, no all-reduce), so the PLE
embedding output equals the device placement's bit for bit (except a ``-0.0`` that the device all-reduce turns into
``+0.0`` at TP > 1).

The gather is a record-view copy per shard (single-threaded below 4,096 rows, a thread pool above). Everything here
is bound per instance (a class swap of the model and of its ``Qwen4ExpNGramEmbedding`` modules at construction), so
the device placement runs the model classes unchanged.

Attribution: the memory-mapped table and its gather follow the host-memory n-gram table design of an independent
qwen4_exp port (Apache License 2.0), adapted to FP8 bytes and to this model's loader.
"""

from __future__ import annotations

import collections
import ctypes
import json
import logging
import math
import mmap
import os
import re
import struct
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .ngram import NGramLayout

logger = logging.getLogger(__name__)

_GATHER_THREADS = 8  # gather threads for large (prefill) gathers
_PREFETCH_THREADS = 16
_PREFETCH_CHUNK_BYTES = 1 << 28

_MADV_RANDOM = 1
_MADV_WILLNEED = 3
# Below this many gathered rows (tokens x heads) the gather stays on the calling thread.
_MIN_PARALLEL_GATHER_ROWS = 4096
_ST_DTYPES = {"F8_E4M3": torch.uint8, "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
_PLE_TABLE = re.compile(r"^(.*\.ngram_embedding)\.(shard_(\d+)\.weight|weight_scale)$")


# ── The memory-mapped table ──────────────────────────────────────────────────────────────────────────────
_libc = None


def _madvise(addr: int, length: int, advice: int) -> int:
    """libc madvise through ctypes (releases the GIL). Returns errno (0 = ok)."""
    global _libc
    if _libc is None:
        _libc = ctypes.CDLL(None, use_errno=True)
        _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    page = mmap.PAGESIZE
    start = addr // page * page
    return 0 if _libc.madvise(start, length + addr - start, advice) == 0 else ctypes.get_errno()


def _safetensors_header(path: str) -> tuple[dict, int]:
    """(tensor metadata, absolute byte offset of the data section)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


class _MappedFile:
    """A checkpoint file mapped ``MAP_PRIVATE`` (``PROT_WRITE`` only so torch gets a writable buffer without a copy;
    nothing writes into it, so no page is ever copied on write)."""

    def __init__(self, path: str):
        self.path = path
        fd = os.open(path, os.O_RDONLY)
        try:
            self.size = os.fstat(fd).st_size
            self.mm = mmap.mmap(fd, self.size, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self._anchor = ctypes.c_char.from_buffer(self.mm)  # pins the mapping; gives its address
        self.addr = ctypes.addressof(self._anchor)
        _madvise(self.addr, self.size, _MADV_RANDOM)  # gathers touch random rows: no readahead on faults

    def tensor(self, offset: int, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
        return torch.frombuffer(self.mm, dtype=dtype, count=math.prod(shape), offset=offset).view(*shape)


class HostPLETable:
    """The PLE n-gram table ``[V, D]`` in host memory as row shards (their row concatenation is the table).

    ``shards`` are 2-D contiguous CPU tensors of one dtype (``uint8`` for e4m3fn bytes) and width: views into
    memory-mapped checkpoint files (:meth:`from_checkpoint`).
    :meth:`gather` returns ``[N, H * D]`` (head ``h`` of row ``n`` at columns ``h * D : (h + 1) * D``, the column
    order of the device lookup's ``.flatten(-2)``).
    """

    def __init__(self, shards: Sequence[torch.Tensor], _files=(), _regions=()):
        if not shards:
            raise ValueError("no table shards")
        self.shards = [s.view(torch.uint8) if s.dtype == torch.float8_e4m3fn else s for s in shards]
        self.dim = int(self.shards[0].shape[1])
        self.dtype = self.shards[0].dtype
        for s in self.shards:
            if s.dim() != 2 or s.shape[1] != self.dim or s.dtype != self.dtype or not s.is_contiguous():
                raise ValueError("table shards must be contiguous 2-D tensors of one width and dtype")
        rows = [int(s.shape[0]) for s in self.shards]
        self.shard_starts = np.cumsum([0] + rows[:-1]).astype(np.int64)
        self.num_rows = int(sum(rows))
        # Uniform shards (the checkpoint layout): route by a division instead of searchsorted.
        self._uniform = rows[0] if all(r == rows[0] for r in rows[:-1]) and rows[-1] <= rows[0] else None
        # One numpy record per row: fancy indexing then copies whole rows and releases the GIL.
        self._row = np.dtype((np.void, self.dim * self.shards[0].element_size()))
        self._np = [self._records(s) for s in self.shards]
        self._files = list(_files)
        self._regions = list(_regions)  # (mapped file, byte offset, byte length) per shard, for prefetch
        self._pool = None
        self._pool_lock = threading.Lock()

    def _records(self, t: torch.Tensor) -> np.ndarray:
        return t.view(torch.uint8).numpy().view(self._row).reshape(-1)

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str, entries: Sequence[tuple[str, str]]) -> "HostPLETable":
        """Map the shards ``entries`` = ``[(tensor name, file)]`` (in row order). No row is read here."""
        files: dict[str, _MappedFile] = {}
        headers: dict[str, tuple[dict, int]] = {}
        shards, regions = [], []
        for name, fname in entries:
            path = os.path.join(checkpoint_dir, fname)
            if fname not in headers:
                headers[fname] = _safetensors_header(path)
            header, data_start = headers[fname]
            meta = header.get(name)
            if meta is None:
                raise KeyError(f"{name} not in {path}")
            if meta["dtype"] not in _ST_DTYPES:
                raise ValueError(f"{name}: unsupported table dtype {meta['dtype']}")
            if fname not in files:
                files[fname] = _MappedFile(path)
            mf = files[fname]
            begin, end = meta["data_offsets"]
            t = mf.tensor(data_start + begin, meta["shape"], _ST_DTYPES[meta["dtype"]])
            if t.numel() * t.element_size() != end - begin:
                raise ValueError(f"{name}: {end - begin} bytes for shape {meta['shape']} {meta['dtype']}")
            shards.append(t)
            regions.append((mf, data_start + begin, end - begin))
        table = cls(shards, _files=files.values(), _regions=regions)
        table.checkpoint_dtype = {headers[f][0][n]["dtype"] for n, f in entries}
        return table

    @property
    def nbytes(self) -> int:
        return self.num_rows * self.dim * self.shards[0].element_size()

    def _executor(self):
        with self._pool_lock:  # created on first use (not before a fork)
            if self._pool is None:
                self._pool = ThreadPoolExecutor(_GATHER_THREADS, thread_name_prefix="ple-gather")
            return self._pool

    def gather(self, ids) -> torch.Tensor:
        """``ids`` ``[N, H]`` int rows of the table -> ``[N, H * D]`` in the table dtype."""
        flat = np.asarray(ids.numpy() if isinstance(ids, torch.Tensor) else ids)
        n, h = flat.shape
        flat = flat.reshape(-1).astype(np.int64, copy=False)
        out = torch.empty(n, h * self.dim, dtype=self.dtype)
        if flat.size == 0:
            return out
        lo, hi = int(flat.min()), int(flat.max())
        if lo < 0 or hi >= self.num_rows:
            raise IndexError(f"n-gram rows [{lo}, {hi}] outside the table [0, {self.num_rows})")
        dst = self._records(out.view(n * h, self.dim))
        s = len(self.shards)
        shard = flat // self._uniform if self._uniform is not None else (
            np.searchsorted(self.shard_starts, flat, side="right") - 1)
        shard = shard.astype(np.int32)
        order = np.argsort(shard, kind="stable")
        bounds = np.searchsorted(shard[order], np.arange(s + 1)).tolist()
        local = flat[order]
        work = [k for k in range(s) if bounds[k + 1] > bounds[k]]

        def run(ks):
            for k in ks:
                a, b = bounds[k], bounds[k + 1]
                dst[order[a:b]] = self._np[k][local[a:b] - self.shard_starts[k]]

        if len(work) < 2 or flat.size < _MIN_PARALLEL_GATHER_ROWS:
            run(work)
        else:
            m = min(_GATHER_THREADS, len(work))
            for f in [self._executor().submit(run, work[i::m]) for i in range(m)]:
                f.result()
        return out

    def prefetch(self):
        """Warm the page cache for the whole table (``MADV_WILLNEED`` per chunk, in a background thread). No
        ``MADV_POPULATE_READ``: with many TP ranks and DP replicas, every process would build page tables for the whole
        table."""
        step = _PREFETCH_CHUNK_BYTES
        jobs = [(mf.addr + off + a, min(step, length - a))
                for mf, off, length in self._regions for a in range(0, length, step)]
        if not jobs:
            return None

        def run():
            with ThreadPoolExecutor(_PREFETCH_THREADS, thread_name_prefix="ple-prefetch") as pool:
                list(pool.map(lambda j: _madvise(*j, _MADV_WILLNEED), jobs))

        t = threading.Thread(target=run, name="ple-prefetch", daemon=True)
        t.start()
        return t


# ── Per-model host state ─────────────────────────────────────────────────────────────────────────────────
@dataclass
class _Layer:
    layout: NGramLayout
    dim: int  # columns per head
    dtype: torch.dtype  # row dtype on the graph input (uint8 for the FP8 table; else the table's checkpoint dtype)
    table: HostPLETable | None = None


@dataclass
class HostPLEState:
    layers: dict[int, _Layer]
    eos: int


# Kept off the module (torch.compile would guard on / trace through an attribute).
_STATE: "weakref.WeakKeyDictionary[nn.Module, HostPLEState]" = weakref.WeakKeyDictionary()


def state(model) -> HostPLEState:
    return _STATE[getattr(model, "_orig_mod", model)]


def is_host(model) -> bool:
    return getattr(model, "_orig_mod", model) in _STATE


class _TablePlaceholder(nn.Module):
    """``ngram_embedding`` of a host-placed table: no rows on the device, ``weight`` ``[0, D]``."""

    def __init__(self, dim: int, dtype: torch.dtype):
        super().__init__()
        self.register_buffer("weight", torch.empty(0, dim, dtype=dtype, device="cpu"), persistent=False)


def _ple_modules(model):
    """``{layer: Qwen4ExpNGramEmbedding}`` of the model's PLE layers."""
    return {i: model.model.layers[i].ple.ple_embedding for i in model.model.ngram_layouts}


def enable(model) -> HostPLEState:
    """Switch a constructed (not yet loaded) ``Qwen4ExpForCausalLM`` to the host-placed table."""
    from . import model_bf16 as MB

    if is_host(model):
        return state(model)
    if type(model) is not MB.Qwen4ExpForCausalLM:
        raise TypeError(f"host PLE placement needs a model_bf16.Qwen4ExpForCausalLM, got {type(model).__name__}")
    layers = {}
    for i, emb in _ple_modules(model).items():
        w = emb.ngram_embedding.weight
        layers[i] = _Layer(model.model.ngram_layouts[i], int(w.shape[1]), w.dtype)
        emb.ngram_embedding = _TablePlaceholder(int(w.shape[1]), w.dtype)  # frees the (meta or CPU) table
        emb.__class__ = HostPLENGramEmbedding
    model.__class__ = HostPLEQwen4ExpForCausalLM
    st = _STATE[model] = HostPLEState(layers=layers, eos=int(model.config.eos_token_id))
    logger.info("[qwen4_exp] PLE n-gram table placement: host (layers %s)", sorted(layers))
    return st


def attach_tables(model, tables: dict[int, HostPLETable], scales: dict[int, torch.Tensor | None]) -> None:
    """Give a host-placed model its tables and (FP8) scales, with the checks the device loader makes."""
    st = state(model)
    mods = _ple_modules(model)
    if set(tables) != set(st.layers):
        raise ValueError(f"host PLE tables for layers {sorted(tables)}, model PLE layers {sorted(st.layers)}")
    for i, lay in st.layers.items():
        t, s, emb = tables[i], scales.get(i), mods[i]
        heads = lay.layout.num_heads
        if t.num_rows != lay.layout.padded_vocab_size or t.dim != lay.dim:
            raise ValueError(f"layer {i}: host table [{t.num_rows}, {t.dim}] vs n-gram layout "
                             f"[{lay.layout.padded_vocab_size}, {lay.dim}] ({heads} heads)")
        fp8 = "ngram_scale" in emb._buffers
        if fp8:
            if t.dtype != torch.uint8 or getattr(t, "checkpoint_dtype", {"F8_E4M3"}) != {"F8_E4M3"}:
                raise ValueError(f"layer {i}: the FP8 PLE table must be e4m3fn, got {t.dtype}")
            if s is None:
                raise ValueError(f"layer {i}: FP8 table without ngram_embedding.weight_scale")
            # As the device loader (_ple_bytes): the scale in the model dtype. Without it the buffer stays NaN.
            emb.ngram_scale = s.reshape(()).to(model.config.torch_dtype)
            if not bool(torch.isfinite(emb.ngram_scale)):
                raise ValueError(f"layer {i}: PLE scale {emb.ngram_scale} is not finite")
        else:
            if s is not None:
                raise ValueError(f"layer {i}: weight_scale given for a {t.dtype} table")
            if not t.dtype.is_floating_point:
                raise ValueError(f"layer {i}: host table {t.dtype} for a {lay.dtype} model")
            # Rows are sent in the checkpoint dtype and converted in the graph (HostPLENGramEmbedding), where the
            # device loader converts the whole table at load (_checked: tensor.to(dtype)).
        lay.dtype = t.dtype
        lay.table = t


def load_tables(model, checkpoint_path: str) -> None:
    """Map the PLE shards of ``checkpoint_path`` for the model's PLE layers."""
    from . import model_bf16 as MB

    st = state(model)
    wm = MB.Qwen4ExpForCausalLM._weight_map(checkpoint_path)
    shards: dict[int, list] = collections.defaultdict(list)
    scale_entries: dict[int, tuple[str, str]] = {}
    for ckpt_name, file in wm.items():
        name = MB.Qwen4ExpForCausalLM._map_name(ckpt_name)
        m = None if name is None else _PLE_TABLE.match(name)
        if m is None:
            continue
        li = int(name.split(".")[2])
        if li not in st.layers:
            continue
        if m.group(3) is not None:
            shards[li].append((int(m.group(3)), ckpt_name, file))
        else:
            scale_entries[li] = (ckpt_name, file)
    tables, scales = {}, {}
    for li in st.layers:
        if not shards.get(li):
            raise ValueError(f"layer {li}: no ngram_embedding.shard_*.weight in {checkpoint_path}")
        idx = sorted(k for k, _, _ in shards[li])
        if idx != list(range(len(idx))):
            raise ValueError(f"layer {li}: PLE shards {idx[:8]}... are not 0..{len(idx) - 1}")
        tables[li] = HostPLETable.from_checkpoint(checkpoint_path, [(n, f) for _, n, f in sorted(shards[li])])
        scales[li] = MB._read_ple_scale(checkpoint_path, scale_entries.get(li))
    attach_tables(model, tables, scales)
    for li, t in tables.items():
        logger.info("[qwen4_exp] host PLE table layer %d: %d rows x %d (%s, %.2f GB) mapped from %d shards", li,
                    t.num_rows, t.dim, t.dtype, t.nbytes / 1e9, len(t.shards))
        t.prefetch()


# ── Model side (class swap at construction; device placement never sees these classes) ─────────────────────
from . import layers as _L  # noqa: E402
from . import model_bf16 as _MB  # noqa: E402


class HostPLENGramEmbedding(_L.Qwen4ExpNGramEmbedding):
    """PLE n-gram embedding of a host-placed table: the graph input is the gathered rows."""

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        if rows.dtype == torch.uint8:
            if "ngram_scale" not in self._buffers:
                raise TypeError("uint8 PLE rows (FP8 bytes) for a model without ngram_scale")
            from . import parallel as P

            # The device placement's decode (parallel.sharded_lookup_dequant), applied to the same bytes.
            return P.e4m3fn_bytes_to(rows, self.ngram_scale.dtype) * self.ngram_scale
        w = self.ngram_embedding.weight  # [0, D] placeholder in the device table's dtype
        return rows if rows.dtype == w.dtype else rows.to(w.dtype)


class HostPLEQwen4ExpForCausalLM(_MB.Qwen4ExpForCausalLM):
    """``Qwen4ExpForCausalLM`` with the host-placed PLE table (set by :func:`enable`, never constructed directly)."""

    # The host rows break the graph: V2 allows that only for a model with explicit compile regions.
    neuron_compile_fullgraph = False
    uses_explicit_neuron_compile_regions = True

    @staticmethod
    def _weight_map(checkpoint_path: str) -> dict[str, str]:
        """The checkpoint without the PLE table (shards and scale): the device loader never reads them."""
        return {k: v for k, v in _MB.Qwen4ExpForCausalLM._weight_map(checkpoint_path).items()
                if _PLE_TABLE.match(k) is None}

    def load_weights(self, checkpoint_path: str, device=None, cache_dir=None) -> set[str]:
        loaded = super().load_weights(checkpoint_path, device, cache_dir)
        load_tables(self, checkpoint_path)
        return loaded
