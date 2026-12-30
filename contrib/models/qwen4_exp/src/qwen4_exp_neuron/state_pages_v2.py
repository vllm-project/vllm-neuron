# SPDX-License-Identifier: Apache-2.0
"""The verify-step GDN + PLE state-page writes of every pool in ONE ``state_pages_write_multi`` call
(``kernels/state_pages_multi.py``: the page DMAs interleaved over the pools instead of one serial chain per pool).

On by default; ``QWEN4_EXP_STATE_PAGES_V2=0`` turns it off (read at import). ``install()`` rebinds two module
attributes of ``v2`` (looked up at call time):

  v2._write_states         -> write_states_v2: a verify step (more than one write column) writes with the multi-pool
                              kernel; prefill steps keep the grouped V2 write and decode steps the original kernel
  v2._prewarm_page_writes  -> prewarm_page_writes_v2 (the original prewarm, then the multi-pool shims)

One call for all pools, every base on the Sync hardware-DGE queue, the round-robin page-DMA issue order kept with
compiler scheduling dependencies (no semaphore waits). No Python state is written in traced code: the shims are built
in prewarm (bind_kv_cache), the traced code only reads the dict.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import os

import torch

from vllm_neuron import envs
from vllm_neuron.model.kv_cache import mamba_state_page_ids

from . import v2 as V2
from .kernels import state_pages_multi as kmod
from .state_layout import row_kernel_grid, state_layout_in_base, validate_layout

try:  # the device path (absent only in a CPU-only install)
    from libtorch_neuronx_lite.nki.nki_hop import nki_kernel_wrapper, wrap_nki
except ImportError:  # noqa: BLE001
    nki_kernel_wrapper = wrap_nki = None

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("QWEN4_EXP_STATE_PAGES_V2", "1") != "0"
ENGINES = ("sync",)  # hardware-DGE queue of every base
ORDER = "schedule"  # keep the round-robin page-DMA issue order (compiler scheduling dependencies, no semaphore waits)

_SHIMS: dict = {}
_ORIG: dict = {}


def _dname(t: torch.Tensor) -> str:
    return str(t.dtype).split(".")[-1]


def _entry(width: int, dname: str, rpps: tuple) -> tuple:
    """(width, rows per page, chunk rows) of one base: plain ints (the kernel plan; chunk rows as v2._page_chunk_rows)."""
    return (int(width), tuple(int(r) for r in rpps),
            tuple(V2._page_chunk_rows(int(r), int(width), dname) for r in rpps))


def shim_key(entries: tuple, engines: tuple, split: bool) -> tuple:
    return (entries, tuple(engines), bool(split), ORDER)


def build_shim(key: tuple):
    """Build (once, outside the trace) the traced kernel for one (plan, engines, split) key."""
    if key in _SHIMS:
        return _SHIMS[key]
    import nki

    entries, engines, split, order = key
    plan = tuple((w, r, c) for (w, _d, r, c) in entries)
    nb, nsrc = len(plan), sum(len(p[1]) for p in plan)
    digest = hashlib.sha256((inspect.getsource(kmod) + repr(key)).encode()).hexdigest()[:12]
    bn = ", ".join(f"b{i}" for i in range(nb))
    sn = ", ".join(f"s{i}" for i in range(nsrc))
    ns = {"kmod": kmod, "plan": plan, "split": split, "engines": engines, "order": order}
    exec(f"def trace({bn}, firsts, {sn}):\n"  # one tensor argument per base and per state: no varargs
         f"    return kmod.state_pages_write_multi(({bn},), firsts, ({sn},), plan=plan, split_rows=split, "
         f"engines=engines, order=order)\n", ns)
    trace = ns["trace"]
    trace.__name__ = trace.__qualname__ = f"qwen4_exp_state_pages_write_multi_n{nb}_s{nsrc}_{'_'.join(engines)}_{order}_{digest}"
    _SHIMS[key] = nki.jit(mode="trace")(trace)
    return _SHIMS[key]


def _calls_from_layout(model):
    """[(base, dname, width, rpps)] in the order write_states_v2 makes its calls (no attention metadata needed)."""
    out = []
    for bases, keys in getattr(model, "_v2_groups", ()):
        widths = V2._group_row_widths(bases, model, keys)
        per_base: dict[int, list] = {}
        for key in keys:
            for base_index, dtype, shape, stride, offset in model.v2_state[key].state_cache_layout:
                bshape, _bstride, _boff = state_layout_in_base(bases[base_index], dtype, shape, stride, offset)
                per_base.setdefault(base_index, []).append(bshape[1] // widths[base_index])
        for base_index, rpps in per_base.items():
            out.append((bases[base_index], _dname(bases[base_index]), widths[base_index], tuple(rpps)))
    return out


def keys_for(calls_meta, split: bool) -> list:
    """The shim keys one step needs, from [(dname, width, rpps)] in call order."""
    entries = tuple((int(w), d, *_entry(w, d, r)[1:]) for d, w, r in calls_meta)
    return [shim_key(entries, ENGINES, split)]


def prewarm_page_writes_v2(model) -> None:
    _ORIG["_prewarm_page_writes"](model)  # the original shims (decode keeps the original kernel, fallbacks)
    meta = [(d, w, r) for _b, d, w, r in _calls_from_layout(model)]
    for key in keys_for(meta, bool(V2._WRITE_SPLIT_ROWS)):
        build_shim(key)
    logger.info("[qwen4_exp] state_pages_write_multi shims: %d (engines %s, split %s)", len(_SHIMS), ENGINES,
                bool(V2._WRITE_SPLIT_ROWS))


def multi_write(calls: list) -> None:
    """Write [(base, [first [n] int32], [src [n, rpp * W]], rpps, width)] (one entry per base) with the multi kernel."""
    meta = [(_dname(c[0]), c[4], c[3]) for c in calls]
    keys = keys_for(meta, bool(V2._WRITE_SPLIT_ROWS))
    groups = [calls]
    for key, group in zip(keys, groups, strict=True):
        bases = [c[0] for c in group]
        for b in bases:
            if b.dim() != 1 or b.numel() >= 2**31:
                raise ValueError(f"state_pages_write_multi needs 1-D bases below 2**31 elements, got {tuple(b.shape)}.")
        firsts = torch.cat([f for c in group for f in c[1]]).reshape(1, -1)
        srcs = [s for c in group for s in c[2]]
        if envs.VLLM_NEURON_CPU_MODE:
            plan = tuple((w, r, ch) for (w, _d, r, ch) in key[0])
            kmod.state_pages_write_multi_torch_ref(bases, firsts, srcs, plan)
            continue
        shim = _SHIMS.get(key)
        if shim is None:
            raise RuntimeError(f"state_pages_write_multi has no shim for {key}. Build it before the trace "
                               "(prewarm_page_writes_v2 in bind_kv_cache).")
        caller = wrap_nki(shim)[row_kernel_grid()]
        nki_kernel_wrapper(kernel_idx=caller.kernel_idx, grid=caller.grid, backend_config="",
                           operand_output_aliases={i: i for i in range(len(bases))},
                           args=(*bases, firsts.contiguous(), *[s.contiguous() for s in srcs]),
                           arg_names=caller.kernel_arg_names, constant_args_key=-1)


def collect_calls(self, attn_metadata, states) -> list:
    """The per-base write items of one decode / verify step, as the original v2._write_states builds them."""
    calls = []
    for bases, keys in self._v2_groups:
        widths = V2._group_row_widths(bases, self, keys)
        per_base: dict[int, list] = {}
        for key in keys:
            st = self.v2_state[key]
            layout = st.state_cache_layout
            pages = attn_metadata[st.name]["recurrent_state_write_page_ids"].to(torch.int32)
            pid = mamba_state_page_ids(pages, validate_layout(bases, layout)).reshape(-1).to(torch.int64)
            n = pid.shape[0]  # R * C pages
            for (base_index, dtype, shape, stride, offset), value in zip(layout, states[key], strict=True):
                base = bases[base_index]
                bshape, bstride, boff = state_layout_in_base(base, dtype, shape, stride, offset)
                w = widths[base_index]
                packed = value.reshape(n, *shape[1:]).to(dtype).contiguous()
                if packed.dtype != base.dtype:
                    packed = packed.view(base.dtype)
                first = (boff + pid * int(bstride[0])).to(torch.int32)  # element offsets into the 1-D base
                per_base.setdefault(base_index, []).append((first, packed.reshape(n, -1), bshape[1] // w))
        for base_index, items in per_base.items():
            calls.append((bases[base_index], [f for f, _, _ in items], [s for _, s, _ in items],
                          tuple(r for _, _, r in items), widths[base_index]))
    return calls


def write_states_v2(self, attn_metadata, states) -> None:
    """v2._write_states with the decode / verify writes of every pool in one multi-pool kernel call."""
    if V2._STEP_IS_PREFILL[0] is not False:
        return V2._write_states_grouped(self, attn_metadata, states)
    first = self.v2_state[next(iter(self.v2_state))].name
    if attn_metadata[first]["recurrent_state_write_page_ids"].shape[1] <= 1:  # decode: the original kernel
        return _ORIG["_write_states"](self, attn_metadata, states)
    multi_write(collect_calls(self, attn_metadata, states))
    return None


def install() -> bool:
    """Rebind ``v2._write_states`` and ``v2._prewarm_page_writes`` when the switch is on (idempotent)."""
    if not ENABLED:
        return False
    if "_write_states" not in _ORIG:
        _ORIG["_write_states"] = V2._write_states
        _ORIG["_prewarm_page_writes"] = V2._prewarm_page_writes
    V2._write_states = write_states_v2
    V2._prewarm_page_writes = prewarm_page_writes_v2
    return True
