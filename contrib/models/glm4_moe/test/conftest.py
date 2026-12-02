# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Pytest configuration for the GLM-4.5 MoE contrib tests.

* ``_worker_pool_cleanup`` shuts down the ``MPExecutor`` worker pool at the
  end of the session.
* ``pytest_configure`` registers the ``integration`` marker of
  ``test/integration/test_model.py``.

The test files load ``test/_local_src.py`` by file location, so this file does
not change ``sys.path``.
"""

import os

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: serves the model on Neuron hardware"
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
