# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Pytest configuration for the Laguna contrib tests."""

import os

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: serves the model on Neuron hardware"
    )


@pytest.fixture(scope="session", autouse=True)
def _worker_pool_cleanup():
    """Shut down the plugin's ``MPExecutor`` worker pool when the session ends.

    ``MPExecutor`` keeps its worker processes in a module-level pool, so that
    later tests can reuse them. Those workers outlive the last test. Without
    this shutdown, pytest prints its summary and then does not exit.
    """
    pid = os.getpid()
    yield
    if os.getpid() == pid:
        from vllm_neuron.utils.executor import _worker_pool

        _worker_pool.shutdown_all()
