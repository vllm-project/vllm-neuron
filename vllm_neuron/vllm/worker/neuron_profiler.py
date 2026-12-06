# SPDX-License-Identifier: Apache-2.0
"""
NeuronProfiler - Neuron runtime profiling via vLLM's profiler interface.

Hooks into vLLM's /start_profile and /stop_profile endpoints to toggle
Neuron runtime (NRT) profiling on and off at runtime.

Usage:
    Start the server with:
        vllm serve <model> \
          --profiler-config '{"profiler": "cuda"}' \
          --additional-config '{"neuron_profiler": {"output_dir": "/tmp/nrt_profile"}}'

    Then toggle at runtime:
        curl -X POST http://localhost:8000/start_profile
        curl -X POST http://localhost:8000/stop_profile

    Traces (NTFF files) will be saved to the configured output directory.
"""

import os
import time
from typing import Any

import torch
from vllm.config import ProfilerConfig
from vllm.profiler.wrapper import WorkerProfiler

from vllm_neuron import envs
import libtorch_neuronx_lite.envs as libtorch_envs

import logging

logger = logging.getLogger(__name__)

_DEFAULT_ACTIVITIES = ["device_profile", "system_profile"]


class NeuronProfilerConfig:
    """Parsed neuron_profiler configuration from --additional-config."""

    def __init__(self, config_dict: dict[str, Any] | None = None) -> None:
        config_dict = config_dict or {}
        self.activities: list[str] = config_dict.get("activities", _DEFAULT_ACTIVITIES)
        self.neuron_cores: list[int] | None = config_dict.get("neuron_cores", None)
        self.output_dir: str = config_dict.get(
            "output_dir", os.path.join(".", "neuron_profiles")
        )
        self.sys_trace_max_events_per_nc: int | None = config_dict.get(
            "sys_trace_max_events_per_nc", None
        )


class NeuronProfiler(WorkerProfiler):
    """Wraps NRT inspect APIs via torch.classes.neuron.Runtime bindings.

    On the Neuron platform, the ``"cuda"`` profiler kind is reinterpreted
    to use Neuron profiling instead of CUDA profiler APIs.

    Args:
        profiler_config: vLLM profiler configuration.
        neuron_profiler_config: Parsed Neuron-specific profiling configuration.
    """

    def __init__(
        self,
        profiler_config: ProfilerConfig,
        neuron_profiler_config: NeuronProfilerConfig,
    ) -> None:
        if envs.VLLM_NEURON_CPU_MODE:
            raise RuntimeError("Neuron profiling is not available in CPU mode.")
        super().__init__(profiler_config)
        self._neuron_profiler_config = neuron_profiler_config
        self._profiling = False

    def _start(self) -> None:
        # NRT inspect APIs copy NEFFs from the cache to the profiler output
        # to make the NEFFs available to Neuron explorer.
        neff_cache_dir = libtorch_envs.get_neff_cache_dir(
            backend=envs.get_compile_backend_name()
        )

        runtime = torch.classes.neuron.Runtime()
        # neuron_cores is not passed here — per-rank gating in NeuronWorker
        # ensures only the configured ranks invoke profiling. Each worker
        # has a single visible NeuronCore, so we profile all visible cores
        # (i.e., the one core this worker owns).
        args = (
            self._neuron_profiler_config.output_dir,
            self._neuron_profiler_config.activities,
            None,
            self._neuron_profiler_config.sys_trace_max_events_per_nc,
            neff_cache_dir,
        )
        if not envs.VLLM_NEURON_BACKEND_PROFILER_DRAIN:
            runtime.start_profiling(*args)
        else:
            self._start_drained(runtime, args)
        logger.info(
            "Neuron profiling started. Output dir: %s",
            self._neuron_profiler_config.output_dir,
        )
        self._profiling = True

    @staticmethod
    def _start_drained(runtime: Any, args: tuple, tries: int = 5) -> None:
        """Start a profiler session after the executions in flight on the core end.

        Runtime 2.36 refuses a device profile while executions are queued on the
        core (status 1005, "Execution Locked"). Wait for them with
        torch.neuron.synchronize(), then start; retry a few times if a new
        execution came in between.

        Raises:
            RuntimeError: The last start failed.
        """
        for i in range(tries):
            t0 = time.perf_counter()
            torch.neuron.synchronize()
            try:
                runtime.start_profiling(*args)
            except RuntimeError as e:
                if i == tries - 1:
                    raise
                logger.warning(
                    "Neuron profiler start %d of %d failed after a drain of %.1f ms: %s",
                    i + 1,
                    tries,
                    1e3 * (time.perf_counter() - t0),
                    e,
                )
                continue
            logger.info(
                "Neuron profiler started after a drain of %.1f ms (try %d)",
                1e3 * (time.perf_counter() - t0),
                i + 1,
            )
            return

    def _stop(self) -> None:
        if not self._profiling:
            return
        os.makedirs(self._neuron_profiler_config.output_dir, exist_ok=True)

        runtime = torch.classes.neuron.Runtime()
        runtime.stop_profiling()
        logger.info(
            "Neuron profiling stopped. Traces saved to: %s",
            self._neuron_profiler_config.output_dir,
        )
        self._profiling = False
