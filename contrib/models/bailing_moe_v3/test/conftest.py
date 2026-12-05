# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Pytest configuration for the BailingMoeV3 contrib tests.

Three things live here:

* This directory goes on ``sys.path``, so that ``test/unit`` and
  ``test/integration`` can import ``_local_src`` (the loader for this model's
  ``src/``), ``bailing_moe_v3_test_utils`` and ``bailing_moe_v3_reference``.
  pytest puts the directory of a test file on ``sys.path``, not the directory
  above it.
* ``pytest_configure`` registers the ``integration`` marker.
* ``_worker_pool_cleanup`` shuts down the ``MPExecutor`` worker pool at the
  end of the session.
"""

import os
import sys
from pathlib import Path

import pytest

_TEST_DIR = str(Path(__file__).resolve().parent)
if _TEST_DIR not in sys.path:
    sys.path.insert(0, _TEST_DIR)


def pytest_configure(config):
    """Register the ``integration`` marker of ``test/integration``."""
    config.addinivalue_line(
        "markers",
        "integration: serves the model through vLLM on Neuron hardware",
    )


@pytest.fixture(scope="session", autouse=True)
def _worker_pool_cleanup():
    """Shut down the plugin's ``MPExecutor`` worker pool when the session ends.

    ``MPExecutor`` keeps its worker processes in a module-level pool so later
    tests can reuse them. Those workers outlive the last test, so without this
    shutdown pytest prints its summary and then never exits.
    """
    pid = os.getpid()
    yield
    if os.getpid() == pid:
        from vllm_neuron.utils.executor import _worker_pool

        _worker_pool.shutdown_all()
