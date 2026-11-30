# SPDX-License-Identifier: Apache-2.0
"""Write each native graph's persistent key to the compile ledger.

Lite's ``native_backend._record_persistent_key`` maps a graph's cache key to the
persistent key that names its NEFF. It keys that record by the compiler
environment of the process, so another process can miss it. This patch wraps
the function so it also appends ``{"key", "backend", "persistent_key"}`` to
``<NEURON_LIBTORCH_COMPILE_LEDGER_DIR>/<pid>.persistent_keys.jsonl``.

Applied from ``ManifestWriter.arm_ledger``, because it is needed only when the
compile manifest is on. It does nothing on the XLA route, and a second call
does nothing either. A failure to write the line is logged, not raised. Remove
the patch when Lite records the persistent key in its own ledger line.
"""

import json
import logging
import os

from vllm_neuron.manifest.writer import LEDGER_DIR_ENV

logger = logging.getLogger(__name__)

_applied = False


def apply_persistent_key_recorder_patch() -> None:
    """Wrap Lite's persistent-key recorder so it also writes to the ledger.

    Example:
        >>> apply_persistent_key_recorder_patch()  # doctest: +SKIP
    """
    global _applied
    if _applied:
        return
    from vllm_neuron import envs

    if not envs.is_native_backend():
        return
    try:
        from libtorch_neuronx_lite.compile import native_backend

        original = native_backend._record_persistent_key
    except (ImportError, AttributeError) as e:
        logger.info("manifest: Lite has no persistent-key recorder to wrap: %s", e)
        return

    def record_persistent_key(cache_key: str, persistent_key: str) -> None:
        original(cache_key, persistent_key)
        ledger_dir = os.environ.get(LEDGER_DIR_ENV)
        if not ledger_dir:
            return
        line = json.dumps(
            {"key": cache_key, "backend": "native", "persistent_key": persistent_key}
        )
        path = os.path.join(ledger_dir, f"{os.getpid()}.persistent_keys.jsonl")
        try:
            os.makedirs(ledger_dir, exist_ok=True)
            with open(path, "a") as f:
                f.write(line + "\n")
        except Exception as e:
            logger.warning("manifest: cannot write persistent key to %s: %s", path, e)

    native_backend._record_persistent_key = record_persistent_key
    _applied = True
