# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Pytest configuration for the PaddleOCR-VL contrib tests.

* ``dist_cleanup`` removes the default process group that a CPU-mode engine
  leaves behind, so that a later test can start its own.
* ``_worker_pool_cleanup`` shuts the plugin's ``MPExecutor`` worker pool down
  at the end of the session.
* ``tiny_checkpoint`` saves one tiny random checkpoint for the session
  (``paddleocr_vl_reference.save_tiny_checkpoint``).
"""

import importlib.util
import os
import pathlib
import sys

import pytest


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_paddleocr_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parent / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    """Save the tiny random checkpoint once and return its directory."""
    reference = _load_local_src().helper("paddleocr_vl_reference")
    path = str(tmp_path_factory.mktemp("tiny_paddleocr_vl"))
    return reference.save_tiny_checkpoint(path)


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
