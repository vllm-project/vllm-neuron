# SPDX-License-Identifier: Apache-2.0
"""vLLM Neuron plugin module."""

import glob
import os
import sys
import warnings

# Hide CUDA devices with "-1", not "". vLLM reads an empty value as a Ray actor
# that is still starting, so its Triton probe keeps Triton on with no driver.
# With "-1", vLLM disables Triton and its host ops use the PyTorch path.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Seed the LNC degree HERE, before the first Lite import. Lite sets
# NEURON_LOGICAL_NC_CONFIG to its own default when the variable is unset, and NRT,
# the compiler flag, and the NKI launch grids all read the variable. So the
# vLLM Neuron default applies only if this module writes it first. ``setdefault``
# keeps an explicit value.
from vllm_neuron.utils.hardware_config import _DEFAULT_LNC_CONFIG

# The degree that the caller set, or None. The default below hides the
# difference, and a model default (NeuronPlatform._apply_logical_nc_config)
# applies only when the caller set no degree.
CALLER_LOGICAL_NC_CONFIG = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", str(_DEFAULT_LNC_CONFIG))

# Disable Lite's vocab-sharding FX pass. The pass is for training, and it can
# slow an inference graph.
os.environ.setdefault("TORCH_NEURONX_VOCAB_SHARDING_SPMD_DISABLE", "1")

from vllm_neuron import envs as envs

# neuron_config imports only the standard library at module level. Keep it so: the seeds below must
# run before the first nkilib import.
from vllm_neuron.model.neuron_config import GK_DLOC_VARIANTS as _GK_DLOC_VARIANTS

# The kernel configuration the shipped GPT-OSS giga-kernel DMA order was derived on. nkilib derived
# it with these flags set, and several of them rename or split the DMAs the order names: the batched
# quant-row transpose produces ``qmx_quant_store`` and ``qmx_scale_store``, and the split gate
# prefetch produces ``gu_w_prefetch_e0_0_h0..h5``. An order applied to a kernel without them names
# ops the graph never emits, and the compiler skips each one with no error.
#
# The flag list comes from the derive invocation in nkilib
# steering_private/gptoss_dma_json_rev15_nki07/RUNBOOK_gk_hostmask.md. Update both together.
#
# Seed these HERE, before the first nkilib import. ``VLLM_NEURON_MEGA_GU_PREFETCH_HSPLIT`` is read
# at module level in nkilib (gate_up_projection_mx.py), so it freezes on import. A write in
# ``init_device`` is already too late: the order then loses the 216 ``gu_w_prefetch`` constraints
# and the bind count drops with no error.
#
# The kernel library owns and reads the VLLM_NEURON_MEGA_* flags at trace time, so they are not
# declared in vllm_neuron/envs.py. ``setdefault`` seeds them, so an explicit value still wins.
_MEGA_DMA_ORDER_KERNEL_FLAGS = {
    "VLLM_NEURON_MEGA_ROUTERW_DMA_ENGINE": "sync",
    "VLLM_NEURON_MEGA_H0_RESID1": "1",
    "VLLM_NEURON_MEGA_QMX_BATCH_XPOSE": "1",
    "VLLM_NEURON_MEGA_GU_RS_FLOWGATE": "1",
    "VLLM_NEURON_MEGA_MOE_OUT_FP8": "1",
    "VLLM_NEURON_MEGA_GU_IOUTER": "2",
    "VLLM_NEURON_MEGA_GU_PREFETCH_HSPLIT": "1",
}

# A c512 or c1024 decode server sets VLLM_NEURON_MEGA_GIGA to its variant on every process. These
# DLoC kernel packages read some of the c128 names above, so they do not get the c128 seed.
_MEGA_GIGA_DLOC = envs.VLLM_NEURON_MEGA_GIGA in _GK_DLOC_VARIANTS
_MEGA_DMA_ORDER_FILE = (envs.VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE or "").strip()
if _MEGA_DMA_ORDER_FILE and not _MEGA_GIGA_DLOC:
    for _name, _value in _MEGA_DMA_ORDER_KERNEL_FLAGS.items():
        os.environ.setdefault(_name, _value)
# The c512 and c1024 kernels write the KV cache in place only when VLLM_NEURON_MEGA_KV_UPDATE is not
# empty. Unset or "" skips the write with no error, and decode then reads a KV cache without the
# current token. Seed "1" for an unset or empty value. Any other value wins ("0" also turns the
# write on, because the kernels test the value for truth).
if _MEGA_GIGA_DLOC and not os.environ.get("VLLM_NEURON_MEGA_KV_UPDATE"):
    os.environ["VLLM_NEURON_MEGA_KV_UPDATE"] = "1"

# Initialize logging early so VLLM_NEURON_LOG_LEVEL takes effect
from vllm_neuron.logging_config import setup_logging as _setup_logging

_setup_logging()
import logging

logger = logging.getLogger(__name__)
# Enable prometheus multiprocess mode so that metrics observed in vLLM Neuron
# EngineCore/Worker processes (e.g. scheduler padding metrics) are written to
# shared mmap files and visible at the API server's /metrics endpoint.
# Note: Prometheus requires PROMETHEUS_MULTIPROC_DIR to be set before
# prometheus_client is imported anywhere. Typically a user would set the env
# var manually, but we set it during package init to set this up for the user.
# In case prometheus_client is imported before vLLM Neuron, users can
# set PROMETHEUS_MULTIPROC_DIR manually in their env to enable metrics.
if "PROMETHEUS_MULTIPROC_DIR" not in os.environ:
    import tempfile

    os.environ["PROMETHEUS_MULTIPROC_DIR"] = tempfile.mkdtemp(
        prefix="vllm_neuron_prometheus_"
    )

# Suppress PyTorch kernel override warnings
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=".*Overriding a previously registered kernel.*",
)
warnings.filterwarnings(
    "ignore", category=UserWarning, message=".*other operators may also be overridden.*"
)


def _is_neuron_dev() -> bool:
    """Detect Neuron device by checking for /dev/neuron* devices."""
    neuron_devices = glob.glob("/dev/neuron*")
    return len(neuron_devices) > 0


def _is_cpu_mode() -> bool:
    """Check if VLLM_NEURON_CPU_MODE is enabled via environment variable."""
    return os.environ.get("VLLM_NEURON_CPU_MODE", "0") == "1"


def _is_cpu_compile() -> bool:
    """Check if VLLM_NEURON_CPU_COMPILE is enabled via environment variable."""
    return os.environ.get("VLLM_NEURON_CPU_COMPILE", "0") == "1"


def _init_backend():
    """Initialize the native route's Lite ownership, or the XLA backend."""
    if envs.is_native_backend() and not envs.VLLM_NEURON_CPU_MODE:
        # Import Lite so it names the PrivateUse1 "neuron" device before vLLM
        # builds DeviceConfig.
        import libtorch_neuronx_lite  # noqa: F401
        import torch._dynamo.backends.registry as registry

        # Lite skips its own backend registration during vllm_neuron import,
        # so register the FX-to-HLO capture backend here.
        from libtorch_neuronx_lite.compile.capture_backend import capture

        if "neuron_libtorch_graph_capture" not in registry.list_backends():
            registry.register_backend(
                compiler_fn=capture, name="neuron_libtorch_graph_capture"
            )

        return

    # In CPU mode, the NKI CPU simulator is OFF by default.
    # Users opt-in by setting NKI_SIMULATOR=1 for kernel development,
    # integration and accuracy validation on small shapes and tiny models.
    if envs.VLLM_NEURON_CPU_MODE:
        if os.environ.get("NKI_SIMULATOR") == "1":
            os.environ.setdefault("NKI_PRECISE_FP", "1")

    if envs.VLLM_NEURON_CPU_MODE and _is_cpu_compile():
        raise RuntimeError(
            "VLLM_NEURON_CPU_MODE and VLLM_NEURON_CPU_COMPILE are not compatible with each other"
        )

    os.environ["PJRT_DEVICE"] = "CPU"

    import torch
    import torch._dynamo.backends.registry as registry

    _has_neuron_hw = _is_neuron_dev()

    import libtorch_neuronx_lite

    from libtorch_neuronx_lite.compile.backend import compile
    from libtorch_neuronx_lite.compile.capture_backend import capture

    if "neuron_libtorch" not in registry.list_backends():
        registry.register_backend(compiler_fn=compile, name="neuron_libtorch")

    if "neuron_libtorch_graph_capture" not in registry.list_backends():
        registry.register_backend(
            compiler_fn=capture, name="neuron_libtorch_graph_capture"
        )

    # The XLA route cannot use an unsigned NKI kernel output after Lite re-types it.
    from vllm_neuron.vllm.patches.nki_xla_unsigned_output_patch import (
        apply_nki_xla_unsigned_output_patch,
    )

    apply_nki_xla_unsigned_output_patch()

    if not envs.VLLM_NEURON_CPU_MODE or _has_neuron_hw:
        try:
            from libtorch_neuronx_lite.overrides import neuron_collectives  # noqa: F401
            from libtorch_neuronx_lite.overrides import xla_collectives  # noqa: F401
        except RuntimeError:
            pass

        sys.modules["torch.neuron"] = libtorch_neuronx_lite
        torch.neuron = libtorch_neuronx_lite
        torch.neuron.is_available = lambda: True
        torch.neuron.current_device = lambda: 0

    else:
        # CPU-only: register minimal privateuse1 backend so dynamo's
        # SymbolicStreamState doesn't fall through to CUDA
        import types

        torch.utils.rename_privateuse1_backend("neuron")
        neuron_module = types.ModuleType("torch.neuron")
        neuron_module.is_available = lambda: False
        neuron_module.current_device = lambda: 0
        neuron_module.current_stream = lambda device=None: type(
            "_S", (), {"device": torch.device("cpu")}
        )()
        neuron_module.set_stream = lambda stream: None
        sys.modules["torch.neuron"] = neuron_module
        torch.neuron = neuron_module

        try:
            torch.utils.generate_methods_for_privateuse1_backend(
                for_tensor=True,
                for_module=True,
                for_storage=True,
            )
        except RuntimeError:
            pass

    _original_current_accelerator = torch.accelerator.current_accelerator

    def _current_accelerator_wrapper(check_available: bool = False):
        device = _original_current_accelerator(check_available)
        if device is not None:
            if envs.VLLM_NEURON_CPU_MODE:
                return torch.device("cpu")
            elif envs.VLLM_NEURON_CPU_COMPILE:
                return torch.device("neuron", torch.neuron.current_device())
            elif device.type == "neuron" and device.index is None:
                return torch.device("neuron", torch.neuron.current_device())
            else:
                return device
        return device

    torch.accelerator.current_accelerator = _current_accelerator_wrapper

    # Patch accelerator stream/device APIs for CPU mode to prevent CUDA fallthrough
    if envs.VLLM_NEURON_CPU_MODE:
        torch.accelerator.current_stream = lambda device=None: type(
            "_S", (), {"device": torch.device("cpu")}
        )()
        torch.accelerator.current_device_index = lambda: 0


def register():
    """Register the Neuron platform if Neuron devices are present, else return None.

    The backend is selected based on the VLLM_NEURON_BACKEND environment variable:
    - "vllm_neuron": Use the XLA route. The route is opt-in and deprecated.
    - "neuron_native": Use the neuron native route.

    If VLLM_NEURON_BACKEND is not set, defaults to neuron_native.
    """
    if not _is_cpu_mode() and not _is_cpu_compile() and not _is_neuron_dev():
        warnings.warn(
            "No Neuron devices found. Skipping Neuron plugin registration.",
            category=UserWarning,
        )
        return None

    from vllm_neuron.backend import get_platform_class
    from vllm_neuron.vllm.model_runner_v2_policy import (
        patch_vllm_config_for_neuron,
    )
    from vllm_neuron.vllm.platform import (
        _patch_dcp_config_validation,
        _patch_llm_init_optimization_level,
    )

    _patch_dcp_config_validation()
    _patch_llm_init_optimization_level()
    patch_vllm_config_for_neuron()

    return get_platform_class()


def __getattr__(name):
    import importlib

    if name == "nn":
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Import-time backend init + patches run LAST, after `register` and
# `__getattr__` are bound. vLLM's plugin discovery
# (vllm.plugins.load_general_plugins) can re-enter this module while these
# imports execute; deferring them until `register` exists avoids a circular
# import crash ("partially initialized module 'vllm_neuron' has no attribute
# 'register'") on multi-worker device runs.
# Patches are applied at import time so they survive spawn-mode re-imports
# (the EngineCore subprocess never calls check_and_update_config).
try:
    _init_backend()
except (ImportError, KeyError):
    pass

# Set UNSAFE_FP8FNCAST on Trn2 at package import, after _init_backend() loads Lite.
# Each process that imports vLLM Neuron gets the value before its first kernel
# trace: workers, MPExecutor workers, tests that call a kernel directly, and eager
# use. Child processes inherit the value.
envs.set_unsafe_fp8fncast_for_target()
envs.set_nki_cache_urls_default()

from vllm_neuron.vllm.patches.port_hold_patch import apply_port_hold_patch

apply_port_hold_patch()

# vLLM's cleanup_dist_env_and_memory calls torch.accelerator.empty_cache() on
# engine shutdown; torch asserts the accelerator has a caching DeviceAllocator,
# which Neuron's backend does not register. The crash leaks Neuron cores and
# fails every later engine in the pod. See the patch module docstring.
from vllm_neuron.vllm.patches.accelerator_empty_cache_patch import (
    apply_accelerator_empty_cache_patch,
)

apply_accelerator_empty_cache_patch()

# Replica-mesh patches are installed by NeuronWorker.init_device() right before
# it calls _init_neuron_distributed_environment_and_runtime(). That location
# runs *after* vLLM has finished importing (avoiding the vllm.utils.torch_utils
# partially-initialized-module circular import at plugin-load time) and *before*
# any process group is created (preserving the "meshes registered before PGs
# exist" invariant the patches rely on). Spawn-mode workers re-enter
# init_device(), so this survives re-imports without needing to run here.
