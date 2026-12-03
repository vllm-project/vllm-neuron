# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Pytest configuration for the H2OVL-Mississippi contrib tests.

* ``dist_cleanup`` removes the default process group that a CPU-mode engine
  leaves behind, so that a later test can start its own.
* ``_worker_pool_cleanup`` shuts the plugin's ``MPExecutor`` worker pool down
  at the end of the session.
"""

import os

import pytest


@pytest.fixture(scope="function")
def dist_cleanup():
    """Destroy the default process group after a test that made one."""
    yield
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()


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
