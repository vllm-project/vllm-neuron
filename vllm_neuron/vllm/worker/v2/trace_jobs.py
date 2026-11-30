# SPDX-License-Identifier: Apache-2.0
"""Keep the trace jobs for one compiled callable in one process.

TODO: Temporary. A hybrid model has graph breaks, because it compiles its
recurrent cache reads and writes as child graphs (#5262 kept them in one graph
and was reverted in #5391 for MTP). The graph breaks also cost NEFF switches at
run time. Fix the graph breaks, then remove this module and its callers.
"""

from collections.abc import Callable
from typing import Any

import torch


class NativeTraceJobGroup(torch.nn.Module):
    """Run all shape buckets for one compiled callable in one trace lane."""

    def __init__(self, jobs: tuple[tuple, ...]) -> None:
        super().__init__()
        self.jobs = jobs

    def forward(self) -> None:
        """Trace each bucket with its original compiler arguments.

        Example:
            >>> group = NativeTraceJobGroup(((model, inputs, None),))
            >>> group()  # doctest: +SKIP
        """
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        for target, kwargs, *rest in self.jobs:
            compiler_args = rest[0] if rest else None
            with scoped_compiler_args(compiler_args):
                target(**kwargs)


def _callable_identity(target: Callable[..., Any]) -> tuple[int, ...]:
    """Identify a callable, including a new reference to the same bound method."""
    owner = getattr(target, "__self__", None)
    function = getattr(target, "__func__", None)
    if owner is not None and function is not None:
        return (id(owner), id(function))
    return (id(target),)


def group_native_trace_jobs(jobs: list[tuple]) -> list[tuple]:
    """Keep each compiled callable's buckets in one SDK trace job.

    The SDK merges guarded code from separate lanes without all resume aliases.
    A group keeps those aliases and their guarded code in the same process.
    Separate compiled callables retain separate trace jobs.

    Args:
        jobs: ``(target, kwargs)`` or ``(target, kwargs, compiler_args)`` jobs.

    Returns:
        One ``(NativeTraceJobGroup, {})`` job for each compiled callable, in
        the order of its first job.

    Example:
        >>> grouped = group_native_trace_jobs([(model, prefill_inputs), (model, decode_inputs)])
        >>> len(grouped)
        1
    """
    groups: dict[tuple[int, ...], list[tuple]] = {}
    for job in jobs:
        groups.setdefault(_callable_identity(job[0]), []).append(job)
    return [(NativeTraceJobGroup(tuple(group)), {}) for group in groups.values()]
