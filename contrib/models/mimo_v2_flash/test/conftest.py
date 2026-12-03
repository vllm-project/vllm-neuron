# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Pytest configuration for the MiMo-V2-Flash contrib tests.

Four things live here:

* This directory goes on ``sys.path``, so that ``test/unit`` and
  ``test/integration`` can import ``_local_src`` (the loader for this model's
  ``src/``) and ``mimo_v2_flash_test_utils``. pytest puts the directory of a test file
  on ``sys.path``, not the directory above it.
* ``dist_cleanup``: with the XLA backend (``VLLM_NEURON_BACKEND=vllm_neuron``),
  it closes the Neuron runtime of the test process before a test that starts
  its own worker processes. With the native backend it does nothing.
* ``_worker_pool_cleanup`` shuts down the ``MPExecutor`` worker pool at the
  end of the session.
* ``pytest_configure`` registers the ``integration`` marker of
  ``test/integration/test_model.py``.
"""

import os
import sys
from pathlib import Path

import pytest

_TEST_DIR = str(Path(__file__).resolve().parent)
if _TEST_DIR not in sys.path:
    sys.path.insert(0, _TEST_DIR)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: serves the model on Neuron hardware"
    )


@pytest.fixture(scope="function")
def dist_cleanup():
    """Close the Neuron runtime before a test that starts its own workers."""
    import torch

    from vllm_neuron import envs

    if not envs.is_native_backend():
        try:
            torch.classes.neuron.Runtime().unsafe_close()
        except Exception as e:  # noqa: BLE001
            print(f"Warning: Runtime close failed: {e}")
    yield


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
