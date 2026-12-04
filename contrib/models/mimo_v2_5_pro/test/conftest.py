# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Pytest configuration for the MiMo-V2 contrib tests.

``tiny_e2e_env`` sets the environment of a CPU-mode ``LLM()`` run of the tiny
checkpoint, and restores it after the test:

- ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` runs the engine core in the test
  process. The tensor-parallel workers still start as separate processes.
- ``VLLM_NEURON_MIN_KV_BUDGET_GIB=0``: CPU mode has no HBM, so the KV-cache
  budget that the CPU worker reports is almost zero.
- ``NKI_SIMULATOR=1`` and ``NEURON_PLATFORM_TARGET_OVERRIDE=trn2`` give the
  CPU worker a platform target.
- ``NEURON_LOGICAL_NC_CONFIG=2`` runs the tiny model at the LNC of the serve
  command on every host. At LNC 2 the prefill MoE runs the NKI ``moe_cte``
  kernel in the simulator; at LNC 1 it takes the torch path.
"""

import os

import pytest

_TINY_E2E_ENV = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
    "NEURON_LOGICAL_NC_CONFIG": "2",
}


@pytest.fixture
def tiny_e2e_env():
    """Set the tiny end-to-end environment for one test. Restore it after."""
    old = {k: os.environ.get(k) for k in _TINY_E2E_ENV}
    os.environ.update(_TINY_E2E_ENV)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
