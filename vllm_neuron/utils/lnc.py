# SPDX-License-Identifier: Apache-2.0
"""Helpers for the Logical NeuronCore (LNC) configuration.

Read the degree itself with
:func:`vllm_neuron.utils.hardware_config.get_logical_nc_config`. The runtime,
the compiler, and the NKI launch grids all read ``NEURON_LOGICAL_NC_CONFIG``, so
the configured degree reaches them through that variable. Lite passes the degree
to neuronx-cc as ``--logical-nc-config`` at each compile.

A server sets the degree with ``additional_config["logical_nc_config"]``, and an
``MPExecutor`` sets it with its ``logical_nc_config`` argument.

This module also holds the helper that a kernel gate calls when its kernel cannot
run at LNC 1.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Mapping
from typing import Any

import torch

from vllm_neuron.utils.hardware_config import (
    _DEFAULT_LNC_CONFIG,
    _SUPPORTED_LNC_CONFIGS,
    get_logical_nc_config,
)

logger = logging.getLogger(__name__)

LNC_ENV = "NEURON_LOGICAL_NC_CONFIG"

# The additional_config key of the LNC degree. It is a top-level key, because the
# degree applies to the whole process and not to one model config.
LNC_CONFIG_KEY = "logical_nc_config"
LNC_CONFIG_SOURCE = f"additional_config.{LNC_CONFIG_KEY}"

# Each (environment value, configured degree, source) gets one warning.
_warned_mismatches: set[tuple[str, int, str]] = set()

# The LNC degree of the Neuron runtime that this process started, or None.
_runtime_lnc: int | None = None

# The kernels that an LNC gate rejected in this process. The fallback warning
# fires once for each kernel, because a gate runs at each trace.
_LNC1_FALLBACK_KERNELS: set[str] = set()

# The action in a message about a kernel that needs LNC 2.
LNC2_ACTION = (
    'Set the LNC degree to 2 with additional_config["logical_nc_config"], '
    "MPExecutor(logical_nc_config), or NEURON_LOGICAL_NC_CONFIG."
)


def validate_logical_nc_config(value: Any, source: str) -> int:
    """Return a configured LNC degree as an int, or raise for a bad value.

    Args:
        value: The configured value, for example ``2`` or ``"2"``.
        source: The name of the setting, for the error message.

    Returns:
        int: 1 or 2.

    Raises:
        ValueError: The value is not 1 or 2.

    Example:
        >>> validate_logical_nc_config("1", LNC_CONFIG_SOURCE)
        1
    """
    lnc = None
    if isinstance(value, int) and not isinstance(value, bool):
        lnc = value
    elif isinstance(value, str) and value.strip().isdigit():
        lnc = int(value.strip())
    if lnc not in _SUPPORTED_LNC_CONFIGS:
        raise ValueError(
            f"{source} is {value!r}, which is not a supported LNC degree. "
            f"Set it to one of {list(_SUPPORTED_LNC_CONFIGS)}."
        )
    return lnc


def logical_nc_config_from(additional_config: Mapping[str, Any] | None) -> int | None:
    """Return the LNC degree that ``additional_config`` sets.

    Args:
        additional_config: The vLLM ``additional_config`` dict, or None.

    Returns:
        int | None: The degree of ``additional_config["logical_nc_config"]``, or
        None when the key is absent.

    Raises:
        ValueError: The key holds a value other than 1 or 2.

    Example:
        >>> logical_nc_config_from({"logical_nc_config": 2})
        2
        >>> logical_nc_config_from({"neuron_config": {}}) is None
        True
    """
    if not additional_config or LNC_CONFIG_KEY not in additional_config:
        return None
    return validate_logical_nc_config(
        additional_config[LNC_CONFIG_KEY], LNC_CONFIG_SOURCE
    )


def resolve_logical_nc_config(lnc: int, source: str) -> int:
    """Check a configured LNC degree against ``NEURON_LOGICAL_NC_CONFIG``.

    The configured degree wins. When the variable holds another degree, log one
    warning for each pair of values.

    The import of vLLM Neuron writes the default degree into the variable, and
    a child process inherits it. This function cannot tell that default from a
    value that the caller set. So a mismatch is not an error, and a variable
    that holds the default degree gives no warning.

    Args:
        lnc: The configured degree, 1 or 2.
        source: The name of the setting, for the message.

    Returns:
        int: ``lnc``.

    Example:
        >>> resolve_logical_nc_config(2, LNC_CONFIG_SOURCE)
        2
    """
    # TODO: Raise an error on a mismatch when no library writes a default into
    # NEURON_LOGICAL_NC_CONFIG. A mismatch then always comes from the caller.
    current = os.environ.get(LNC_ENV)
    if current is None or current.strip() in (str(lnc), str(_DEFAULT_LNC_CONFIG)):
        return lnc
    key = (current, lnc, source)
    if key not in _warned_mismatches:
        _warned_mismatches.add(key)
        logger.warning(
            "%s is %s, but %s is %d. The LNC degree is %d. Set only one of the "
            "two, or set both to the same value.",
            LNC_ENV,
            current,
            source,
            lnc,
            lnc,
        )
    return lnc


def apply_logical_nc_config(lnc: int, source: str = LNC_CONFIG_SOURCE) -> None:
    """Set the LNC degree of this process to a configured degree.

    Write ``NEURON_LOGICAL_NC_CONFIG``, so that the processes that start later
    inherit the degree. Call it before the first compile and before the Neuron
    runtime starts.

    Args:
        lnc: The configured degree, 1 or 2.
        source: The name of the setting, for the log messages.

    Example:
        >>> apply_logical_nc_config(2)
        >>> os.environ["NEURON_LOGICAL_NC_CONFIG"]
        '2'
    """
    lnc = resolve_logical_nc_config(validate_logical_nc_config(lnc, source), source)
    previous = os.environ.get(LNC_ENV)
    os.environ[LNC_ENV] = str(lnc)
    if previous != str(lnc):
        logger.info("The LNC degree of this process is %d, from %s.", lnc, source)


def check_runtime_logical_nc_config() -> None:
    """Stop a second Neuron runtime at another LNC degree in this process.

    The runtime reads the degree one time, when it starts. Call this function
    just before the runtime starts.

    Raises:
        RuntimeError: This process already started a runtime at another degree.

    Example:
        >>> check_runtime_logical_nc_config()
    """
    global _runtime_lnc
    lnc = get_logical_nc_config()
    if _runtime_lnc is not None and _runtime_lnc != lnc:
        raise RuntimeError(
            f"This process already started a Neuron runtime at LNC {_runtime_lnc}, "
            f"so it cannot start one at LNC {lnc}. Start the engine at LNC {lnc} "
            "in a new process."
        )
    _runtime_lnc = lnc


def convert_visible_cores(
    core_ids: Iterable[int], from_lnc: int, to_lnc: int
) -> list[int]:
    """Map visible NeuronCore IDs from one LNC degree to another.

    A core ID counts logical cores, and a logical core holds ``lnc`` physical
    cores. The result holds each core at ``to_lnc`` whose physical cores are all
    in the input.

    Args:
        core_ids: Core IDs at ``from_lnc``.
        from_lnc: The degree of ``core_ids``.
        to_lnc: The degree of the result.

    Returns:
        list[int]: Sorted core IDs at ``to_lnc``.

    Example:
        >>> convert_visible_cores([8, 9, 10, 11], from_lnc=1, to_lnc=2)
        [4, 5]
        >>> convert_visible_cores([4, 5], from_lnc=2, to_lnc=1)
        [8, 9, 10, 11]
    """
    physical: set[int] = set()
    for core in core_ids:
        physical.update(range(core * from_lnc, (core + 1) * from_lnc))
    candidates = sorted({p // to_lnc for p in physical})
    return [
        c
        for c in candidates
        if all(p in physical for p in range(c * to_lnc, (c + 1) * to_lnc))
    ]


# assume_constant_result runs the call off-graph, once for each trace. A bare
# logger call inside a traced function is a hard Dynamo failure, not a graph break.
@torch._dynamo.assume_constant_result
def _log_lnc1_fallback_once(kernel: str, reason: str) -> None:
    """Log one WARNING the first time an LNC gate rejects ``kernel``.

    Grep for ``[lnc1-fallback]`` to find each kernel that a process replaced with
    its fallback path.

    Example:
        >>> _log_lnc1_fallback_once("topk_reduce", "the kernel splits H in 2 halves")
    """
    if kernel in _LNC1_FALLBACK_KERNELS:
        return
    _LNC1_FALLBACK_KERNELS.add(kernel)
    logger.warning(
        "[lnc1-fallback] %s: %s. This kernel does not run at "
        "NEURON_LOGICAL_NC_CONFIG=1, so the fallback path runs. %s",
        kernel,
        reason,
        LNC2_ACTION,
    )


def use_lnc1_fallback(kernel: str, reason: str) -> bool:
    """Return True when the process runs at LNC 1, and log the fallback once.

    A kernel gate calls this for a kernel that cannot run at a launch grid of 1.
    The gate then returns False, so the caller runs the fallback path at the same
    LNC degree. Call it after ``can_run_kernel()``, so a CPU run without the NKI
    simulator logs nothing.

    Args:
        kernel: The kernel name for the log line, for example ``"topk_reduce"``.
        reason: Why the kernel cannot run at LNC 1, in a few words.

    Returns:
        bool: True at LNC 1, so the gate must reject the kernel. False at LNC 2.

    Example:
        >>> import os
        >>> os.environ["NEURON_LOGICAL_NC_CONFIG"] = "1"
        >>> use_lnc1_fallback("topk_reduce", "the kernel splits H in 2 halves")
        True
        >>> os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"
        >>> use_lnc1_fallback("topk_reduce", "the kernel splits H in 2 halves")
        False
    """
    if get_logical_nc_config() != 1:
        return False
    _log_lnc1_fallback_once(kernel, reason)
    return True
