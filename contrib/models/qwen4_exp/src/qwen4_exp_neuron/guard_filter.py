# SPDX-License-Identifier: Apache-2.0
"""Drop the Dynamo guards on the loaded model's own state (modules, parameters, buffers) when the PLE table is on
the host.

On by default; ``QWEN4_EXP_GUARD_FILTER=0`` turns it off, any value other than unset / "1" / "0" raises ValueError
(read at import). With ``VLLM_NEURON_PRECOMPILE_GUARD_FILTER`` set to a filter (not "" / "off") this module installs
nothing and logs one line: the explicit filter wins.

Why: when the PLE table is on the host (``ple_device``: Qwen3.8-Flash-Next below TP 32), its row read breaks the decode
forward (``v2._host_ple_rows``, a device-to-host read). Dynamo enters the resume frame after that read, so its guard
check runs while the device is idle, and the resume frame reads the whole model: its guards walk every module dict and
check every parameter (about 36,000 guards per resume frame on Qwen3.8-Flash-Next, about 17,500 of them rooted in the
model's state). The model's modules, parameters and buffers do not change after load_weights, so their guards never
select between compiled entries: the shape buckets and prefill / decode are told apart by the input tensors, the
metadata and the global state, which are all kept. Measured on Qwen3.8-Flash-Next at TP 8 with MTP: decode step -2.75 ms
(36.6 -> 33.8 ms), greedy outputs unchanged.

What changes: ``vllm_neuron.envs.get_precompile_guard_filter_fn``. The V2 runner calls it (at call time, after the
target and draft models are loaded) and passes the returned function to every torch.compile of its forward adapters;
Dynamo applies it to their resume frames. It returns :func:`guard_filter` when one of the loaded models has the host
PLE table (``ple_host.is_host``), else the original's result. ``install()`` also wraps ``Qwen4ExpForCausalLM`` and
``Qwen4ExpMTP.load_weights`` to record weak references of the loaded models. Traced code is not touched: the graphs
and the NEFF keys are unchanged.

Rule: a guard is dropped when its value is one of the loaded models' nn.Modules / Parameters / buffers, or its source
passes through a module's ``._modules`` / ``._parameters`` / ``._buffers`` (or is an nn.Module attribute chain of the
frame's ``self``, names containing ``_modules['``). Everything else is kept.
"""

from __future__ import annotations

import functools
import logging
import os
import weakref

from . import ple_host

ENV = "QWEN4_EXP_GUARD_FILTER"
VALUE = os.environ.get(ENV, "1").strip()
VLLM_ENV = "VLLM_NEURON_PRECOMPILE_GUARD_FILTER"
LOG_FRAMES = 8  # compiled frames with a log line, per process

_MODELS: list = []  # weakrefs of the loaded models (target and MTP draft)
_STATE = {"frames": 0}
_ORIG: dict = {}
_MARKS = ("._modules[", "._parameters[", "._buffers[", "_modules['")
_log = logging.getLogger(__name__)


def loaded_models() -> list:
    return [m for m in (r() for r in _MODELS) if m is not None]


def active() -> bool:
    """True when one of the loaded models has the host PLE table (the configuration with the graph break)."""
    return any(ple_host.is_host(m) for m in loaded_models())


def _model_ids(models) -> set[int]:
    ids = set()
    for m in models:
        for mod in m.modules():
            ids.add(id(mod))
            for p in mod._parameters.values():
                if p is not None:
                    ids.add(id(p))
            for b in mod._buffers.values():
                if b is not None:
                    ids.add(id(b))
    return ids


def guard_filter(entries) -> list[bool]:
    """Dynamo guard_filter_fn: False for the guards on the loaded models' state. Keeps every guard when no loaded
    model has the host PLE table."""
    models = loaded_models()
    if not any(ple_host.is_host(m) for m in models):
        return [True] * len(entries)
    ids = _model_ids(models)
    keep = [not ((g.has_value and id(g.value) in ids) or any(mk in g.name for mk in _MARKS)) for g in entries]
    _STATE["frames"] += 1
    if _STATE["frames"] <= LOG_FRAMES:
        _log.warning("guard_filter: pid=%d frame=%d guards=%d dropped=%d", os.getpid(), _STATE["frames"],
                     len(entries), len(keep) - sum(keep))
    return keep


def get_precompile_guard_filter_fn():
    """Replacement of ``vllm_neuron.envs.get_precompile_guard_filter_fn``."""
    return guard_filter if active() else _ORIG["fn"]()


def _record(cls) -> None:
    orig = cls.load_weights
    if getattr(orig, "_guard_filter", False):
        return

    @functools.wraps(orig)
    def load_weights(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        if not any(r() is self for r in _MODELS):
            _MODELS.append(weakref.ref(self))
        return out

    load_weights._guard_filter = True
    cls.load_weights = load_weights


def install(value: str | None = None) -> bool:
    """Install unless the switch is "0" or an explicit VLLM_NEURON_PRECOMPILE_GUARD_FILTER is set. ``value`` overrides
    the switch (tests). Raises ValueError on a switch value other than "", "1", "0"."""
    v = VALUE if value is None else value.strip()
    if v not in ("", "1", "0"):
        raise ValueError(f"{ENV}={v!r}: use 1 (on, the default) or 0 (off)")
    if v == "0":
        return False
    theirs = os.environ.get(VLLM_ENV, "").strip().lower()
    if theirs not in ("", "off"):
        _log.warning("guard_filter: not installed, %s=%s is set (pid=%d)", VLLM_ENV, theirs, os.getpid())
        return False
    from vllm_neuron import envs

    from .model_bf16 import Qwen4ExpForCausalLM
    from .mtp import Qwen4ExpMTP

    if "fn" not in _ORIG:
        _ORIG["fn"] = envs.get_precompile_guard_filter_fn
    _record(Qwen4ExpForCausalLM)
    _record(Qwen4ExpMTP)
    envs.get_precompile_guard_filter_fn = get_precompile_guard_filter_fn
    _log.warning("guard_filter: on (pid=%d): model-state guards dropped when the PLE table is on the host",
                 os.getpid())
    return True


def uninstall() -> None:
    """Test helper: restore the original getter (the load_weights wrappers stay; they only record models)."""
    if "fn" in _ORIG:
        from vllm_neuron import envs

        envs.get_precompile_guard_filter_fn = _ORIG.pop("fn")
