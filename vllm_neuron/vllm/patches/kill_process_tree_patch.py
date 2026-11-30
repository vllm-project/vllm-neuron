# SPDX-License-Identifier: Apache-2.0
"""Backport vllm-project/vllm#59984 to vLLM < 0.32.1.

``kill_process_tree`` lists the children, then calls ``child.name()`` on each one. A
child that exits in between raises ``psutil.NoSuchProcess``, which the per-child
``suppress(ProcessLookupError)`` does not catch: the error escapes ``shutdown()``, and
the remaining children and the parent are never killed, so they can keep their Neuron
cores.
"""

import contextlib
import os
import signal
import sys

import psutil
from vllm.logger import init_logger
from vllm.version import __version_tuple__

logger = init_logger(__name__)

# TODO: delete this module when the vLLM pin reaches 0.32.1.
_FIXED_IN = (0, 32, 1)
# Modules that bind ``kill_process_tree`` by name when they are imported.
_IMPORTERS = ("vllm.v1.utils", "vllm.entrypoints.launchers.dp_supervisor")

_applied = False


def kill_process_tree(pid: int) -> None:
    """``vllm.utils.system_utils.kill_process_tree`` as of vLLM 0.32.1.

    Example:
        >>> kill_process_tree(engine_core_proc.pid)
    """
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return

    children = parent.children(recursive=True)

    for child in children:
        with contextlib.suppress(ProcessLookupError, psutil.NoSuchProcess):
            logger.warning(
                "[shutdown] force killing sub process %s pid %d",
                child.name(),
                child.pid,
            )
            os.kill(child.pid, signal.SIGKILL)

    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


def apply_kill_process_tree_patch() -> None:
    """Install the fixed ``kill_process_tree`` on vLLM < 0.32.1.

    Does nothing on later versions or on a second call.

    Example:
        >>> apply_kill_process_tree_patch()
    """
    global _applied
    if _applied or __version_tuple__[:3] >= _FIXED_IN:
        return

    from vllm.utils import system_utils

    original = system_utils.kill_process_tree
    system_utils.kill_process_tree = kill_process_tree
    for name in _IMPORTERS:
        module = sys.modules.get(name)
        if (
            module is not None
            and getattr(module, "kill_process_tree", None) is original
        ):
            setattr(module, "kill_process_tree", kill_process_tree)
    _applied = True
    logger.debug("Applied the kill_process_tree patch (vllm-project/vllm#59984)")
