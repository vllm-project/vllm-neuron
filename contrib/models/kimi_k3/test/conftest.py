# SPDX-License-Identifier: Apache-2.0
"""Pytest configuration for the Kimi-K3 contrib tests.

* This directory goes on ``sys.path``, so ``test/unit``, ``test/module`` and
  ``test/integration`` can import ``_local_src`` and ``kimi_test_utils``.
* ``_worker_pool_cleanup`` shuts down the ``MPExecutor`` worker pool at the end
  of the session (its workers outlive the last test otherwise).
"""

import os
import sys
from pathlib import Path

import pytest

_TEST_DIR = str(Path(__file__).resolve().parent)
if _TEST_DIR not in sys.path:
    sys.path.insert(0, _TEST_DIR)


@pytest.fixture(scope="session", autouse=True)
def _worker_pool_cleanup():
    pid = os.getpid()
    yield
    if os.getpid() == pid:
        from vllm_neuron.utils.executor import _worker_pool

        _worker_pool.shutdown_all()
