# SPDX-License-Identifier: Apache-2.0
"""
Neuron Platform implementation for vLLM

This module provides the NeuronPlatform class that integrates vLLM Neuron with vLLM's
platform plug-in system.
"""

import json
import logging
import math
import os
import sys
import time as _time
from multiprocessing.process import BaseProcess
from typing import TYPE_CHECKING, NamedTuple

import torch
from vllm_neuron import envs
from vllm_neuron.utils.lnc import apply_logical_nc_config, logical_nc_config_from
from vllm_neuron.vllm.kv_connector import NEURON_CONNECTOR_MODULES

from vllm.platforms import Platform, PlatformEnum
from vllm.v1.attention.backends.registry import AttentionBackendEnum

if TYPE_CHECKING:
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm.config import VllmConfig
    from vllm.inputs import EngineInput
    from vllm.sampling_params import SamplingParams
    from vllm.pooling_params import PoolingParams
else:
    VllmConfig = None

logger = logging.getLogger(__name__)


class VisionPacking(NamedTuple):
    """The packing config of a vision encoder, for request validation.

    Block sizes and the buckets are in raw tokens.
    """

    block_sizes: tuple[int, ...]  # from the smallest to the largest
    max_bucket: int
    merge_factor: int
    dp_size: int  # vision DP degree
    # The largest bucket of each block size (encoder_graph_shapes). Empty: each
    # block size uses max_bucket.
    size_max_buckets: tuple[int, ...] = ()

    def max_bucket_for(self, block_size: int) -> int:
        """Return the largest bucket that the graphs of ``block_size`` hold."""
        if not self.size_max_buckets:
            return self.max_bucket
        return self.size_max_buckets[self.block_sizes.index(block_size)]


# vLLM's upstream default for ParallelConfig.cp_kv_cache_interleave_size
# (token-level interleaving). Verified against vLLM 0.24.0
# (vllm/config/parallel.py). Used as the "unset" sentinel: DCP replaces it with
# block_size, and an explicit non-default value is honored/validated as-is.
# If a future vLLM bump changes this default, revisit the DCP interleave
# defaulting in update_block_size_for_backend and _validate_dcp_config.
_UPSTREAM_DCP_INTERLEAVE_DEFAULT = 1

# The KV block size that update_block_size_for_backend sets when the user does
# not set one.
_NEURON_DEFAULT_BLOCK_SIZE = 32

# NRT variable that selects the GpSIMD kernel library of each NEFF. "0" keeps
# the runtime on the shared library for all NEFFs.
_GPSIMD_KERNEL_LIBS_ENV = "NEURON_RT_GPSIMD_USE_KERNEL_LIBS"

_SO_TOOL_CALL_NOTE = (
    'Tool calls use structured outputs when tool_choice is "required" or names '
    'a tool, and with some tool parsers when tool_choice is "auto" and a tool '
    "sets strict: true or the server sets --tool-strict-level."
)

SO_DISABLED_MESSAGE = (
    "This request uses structured outputs, but this Neuron server was started "
    "with additional_config.neuron_config.enable_structured_outputs=false. "
    f"{_SO_TOOL_CALL_NOTE} "
    "Restart the server with enable_structured_outputs=true to serve "
    "structured-output requests. For this SO-off-only server, retry the "
    "request without structured_outputs."
)

SO_ASYNC_MESSAGE = (
    "This request uses structured outputs, but this Neuron server runs Model "
    "Runner V1 with asynchronous scheduling. Model Runner V1 serves structured "
    f"outputs only with synchronous scheduling. {_SO_TOOL_CALL_NOTE} "
    "Restart the server with --no-async-scheduling. If VLLM_USE_V2_MODEL_RUNNER=0 "
    "selects Model Runner V1, unset the variable instead."
)

# How to turn segmented prefill on (see bucket_utils.segmented_prefill_enabled).
_SEGMENTED_PREFILL_HINT = (
    "To turn segmented prefill on, set max_num_batched_tokens to 512, 1024, "
    "2048, 4096 or 8192, smaller than max_model_len, or set "
    "kv_segment_size_buckets in neuron_config. With an FP8 KV cache, also set "
    "fp8_packed_kv to true in neuron_config."
)


def _requested_mamba_block_size(cache_config) -> int | None:
    """Return the ``--mamba-block-size`` that the user asked for.

    Use this function in the aligned mode (``mamba_cache_mode="align"``) only.
    vLLM copies the block size into an unset ``--mamba-block-size``
    (``MambaModelConfig.verify_and_update_config``) before Neuron sets its
    default block. Without ``--block-size``, the copy is the vLLM default
    block of 16 tokens. With ``--block-size``, the copy equals the requested
    block.

    The cache config records ``user_specified_block_size``, but it does not
    record an explicit ``--mamba-block-size``. Thus a value counts as
    requested only when it differs from the copy. An explicit value equal to
    the copy, for example ``--mamba-block-size 16`` without ``--block-size``,
    counts as unset, and the platform replaces it. The proposed upstream
    field ``CacheConfig.user_specified_mamba_block_size`` removes this limit.

    Args:
        cache_config: The cache configuration of a hybrid model, before
            Neuron sets its default block.

    Returns:
        The requested recurrent block size, or None when the value is unset
        or equals the copy of the block size.

    Example:
        >>> from types import SimpleNamespace
        >>> _requested_mamba_block_size(SimpleNamespace(
        ...     mamba_block_size=1024, block_size=32, user_specified_block_size=False))
        1024
        >>> _requested_mamba_block_size(SimpleNamespace(
        ...     mamba_block_size=16, block_size=32, user_specified_block_size=False))
        >>> _requested_mamba_block_size(SimpleNamespace(
        ...     mamba_block_size=512, block_size=512, user_specified_block_size=True))
    """
    from vllm.config import CacheConfig

    mamba_block_size = getattr(cache_config, "mamba_block_size", None)
    if mamba_block_size is None:
        return None
    if getattr(cache_config, "user_specified_block_size", False):
        copied_block_size = cache_config.block_size
    else:
        copied_block_size = CacheConfig.DEFAULT_BLOCK_SIZE
    if mamba_block_size == copied_block_size:
        return None
    return mamba_block_size


def _default_hybrid_block_size(
    kernel_block_alignment: int,
    state_page_bytes: int,
    attention_bytes_per_token: int,
    checkpoint_alignment: int = 1,
) -> int:
    """Return the aligned hybrid block that a server without --block-size uses.

    The start block is the Neuron default block on the recurrent checkpoint
    grid, the least common multiple of 32 tokens and the checkpoint
    alignment. The step is the start block, or the kernel block alignment
    when that is larger. The result is the smallest number of steps whose
    attention page holds one recurrent state page, and at least the start
    block. Each step is a multiple of the checkpoint alignment, so the result
    stays on the checkpoint grid.

    This is the arithmetic of vLLM 0.32 ``Platform._align_hybrid_block_size``
    for the Neuron attention backend. That method also rounds the block to
    the kernel block of each backend. Each Neuron backend supports each block
    size, so that step does not change the result. This function reads no
    configuration and changes none.

    Args:
        kernel_block_alignment: The kernel block alignment of the attention
            backend in tokens (see ``hybrid_kernel_block_alignment``).
        state_page_bytes: The largest recurrent state page of one rank in
            bytes (see ``model_class_state_page_size``).
        attention_bytes_per_token: The attention cache bytes of one token in
            one layer on one rank (see ``attention_page_bytes_per_token``).
        checkpoint_alignment: The recurrent checkpoint alignment of the model
            in tokens, or 1 when the model declares none.

    Returns:
        The aligned block size in tokens.

    Example:
        >>> # Qwen3.8 27B at TP8 with a BF16 cache: a 400896-byte state page.
        >>> _default_hybrid_block_size(1, 400896, 1024, checkpoint_alignment=128)
        512
        >>> _default_hybrid_block_size(1, 400896, 1024)
        416
    """
    from vllm.utils.math_utils import cdiv

    block_size = math.lcm(_NEURON_DEFAULT_BLOCK_SIZE, checkpoint_alignment)
    if state_page_bytes == 0:
        return block_size
    step = max(kernel_block_alignment, block_size)
    aligned_block_size = step * cdiv(state_page_bytes, step * attention_bytes_per_token)
    return max(block_size, aligned_block_size)


# Relax DCP config validation for prefill-side DCP where TP <= num_kv_heads.
# Upstream asserts TP > num_kv_heads when DCP is enabled, but prefill DCP
# shards attention across the DCP sub-group, not full TP.
#
# During plugin registration, vllm.config.model may not be importable due to
# circular imports. We attempt eagerly; if that fails we use sys.addaudithook
# to patch as soon as the module loads. The hook self-disables after one
# successful patch, so ongoing overhead is a single boolean check per import.
_dcp_config_patched = False


def _patch_dcp_config_validation():
    """Patch ModelConfig.verify_with_parallel_config to skip DCP checks on prefill.

    Called during plugin registration. If the import fails (circular import),
    installs an audit hook that patches on first successful import of
    vllm.config.model. The hook is lightweight (one boolean check) after
    firing and cannot be removed per CPython API, but the cost is negligible
    compared to import overhead itself.
    """
    global _dcp_config_patched
    if _dcp_config_patched:
        return
    _dcp_config_patched = True

    try:
        from vllm.config.model import ModelConfig

        _apply_dcp_patch(ModelConfig)
    except (ImportError, AttributeError):
        # Circular import during plugin registration. Use an audit hook to
        # apply the patch as soon as vllm.config.model finishes loading.
        # The hook fires on every "import" event but self-disables (via
        # _applied flag) after the first successful patch, reducing ongoing
        # cost to a single boolean check per subsequent import.
        import sys

        _applied = [False]

        def _audit_hook(event, args):
            if _applied[0]:
                return
            if event == "import" and "vllm.config" in str(args[0]):
                mod = sys.modules.get("vllm.config.model")
                if mod is not None and hasattr(mod, "ModelConfig"):
                    _applied[0] = True
                    _apply_dcp_patch(mod.ModelConfig)

        sys.addaudithook(_audit_hook)


# Detects an explicit `optimization_level` kwarg on the offline `LLM()`
# constructor. vLLM's own EngineArgs/VllmConfig defaulting can't distinguish
# "caller passed O2" from "O2 is just the dataclass default" once the value
# lands on VllmConfig, so we capture the signal one layer up -- from the raw
# kwargs dict `LLM.__init__` forwards into `EngineArgs(**kwargs)` -- while it
# still carries that information. Mirrors the CLI-side `sys.argv` check in
# `apply_config_platform_defaults` below for the offline API.
_llm_init_explicit_optimization_level = False
# Every kwarg of the current offline `LLM()` call, for the same reason: a model
# default must not overwrite a value that the caller set.
_llm_init_explicit_kwargs: frozenset[str] = frozenset()
_llm_init_patched = False


def _config_file_flags(argv: list[str]) -> frozenset[str]:
    """Return the CLI flags that the ``--config`` YAML file sets, e.g. ``--max-num-seqs``.

    vLLM reads that file into its argument parser, not into ``sys.argv``, so a
    value set there is as explicit as one on the command line.

    Args:
        argv: The command line, ``sys.argv``.

    Example:
        >>> _config_file_flags(["vllm", "serve", "m"])
        frozenset()
    """
    path = None
    for index, arg in enumerate(argv):
        if arg == "--config" and index + 1 < len(argv):
            path = argv[index + 1]
        elif arg.startswith("--config="):
            path = arg.split("=", 1)[1]
    if path is None:
        return frozenset()
    import yaml

    try:
        with open(path) as config_file:
            config = yaml.safe_load(config_file)
    except (OSError, yaml.YAMLError):
        return frozenset()
    if not isinstance(config, dict):
        return frozenset()
    return frozenset("--" + str(key).replace("_", "-") for key in config)


def _explicitly_set(cli_flag: str, kwarg: str) -> bool:
    """Return True when the caller set an engine argument (CLI, ``--config`` file or `LLM()`).

    Args:
        cli_flag: The CLI flag, e.g. ``--max-num-seqs``.
        kwarg: The `LLM()` keyword, e.g. ``max_num_seqs``.

    Example:
        >>> _explicitly_set("--max-num-seqs", "max_num_seqs")  # doctest: +SKIP
        False
    """
    in_argv = any(a == cli_flag or a.startswith(cli_flag + "=") for a in sys.argv)
    in_config = cli_flag in _config_file_flags(sys.argv)
    return in_argv or in_config or kwarg in _llm_init_explicit_kwargs


def _patch_llm_init_optimization_level():
    """Patch LLM.__init__ to record whether `optimization_level` was passed.

    Called during plugin registration, where `vllm.entrypoints.llm` usually
    can't be imported yet (circular import: it pulls in `vllm.config`,
    which isn't finished initializing while the platform plugin is still
    being resolved). Unlike the DCP patch's `sys.addaudithook` fallback --
    whose "import" event fires *before* the target module is registered in
    `sys.modules`, so a later re-check inside the same hook invocation sees
    nothing and the patch silently never lands -- this wraps `__import__`
    itself and checks `sys.modules` right after each real import call
    returns, when the module is guaranteed fully loaded. Self-removes after
    the first successful patch.
    """
    global _llm_init_patched
    if _llm_init_patched:
        return
    _llm_init_patched = True

    try:
        from vllm.entrypoints.llm import LLM

        _apply_llm_init_patch(LLM)
    except (ImportError, AttributeError):
        import builtins

        _orig_import = builtins.__import__
        _applied = [False]

        def _tracking_import(name, globals=None, locals=None, fromlist=(), level=0):
            result = _orig_import(name, globals, locals, fromlist, level)
            if not _applied[0]:
                mod = sys.modules.get("vllm.entrypoints.llm")
                if mod is not None and hasattr(mod, "LLM"):
                    _applied[0] = True
                    builtins.__import__ = _orig_import
                    _apply_llm_init_patch(mod.LLM)
            return result

        builtins.__import__ = _tracking_import


def _apply_llm_init_patch(LLM):
    """Monkey-patch LLM.__init__ to set a module-level flag around the call.

    `EngineArgs`/`VllmConfig` construction happens synchronously inside the
    original `__init__` (no fork yet), so `apply_config_platform_defaults`
    can read the flag while it's still set.
    """
    if getattr(LLM.__dict__.get("__init__"), "_neuron_optlevel_patched", False):
        return

    _orig_init = LLM.__init__

    def _patched_init(self, *args, **kwargs):
        global _llm_init_explicit_optimization_level, _llm_init_explicit_kwargs
        prev = _llm_init_explicit_optimization_level
        prev_kwargs = _llm_init_explicit_kwargs
        _llm_init_explicit_optimization_level = "optimization_level" in kwargs
        _llm_init_explicit_kwargs = frozenset(kwargs)
        try:
            _orig_init(self, *args, **kwargs)
        finally:
            _llm_init_explicit_optimization_level = prev
            _llm_init_explicit_kwargs = prev_kwargs

    _patched_init._neuron_optlevel_patched = True
    LLM.__init__ = _patched_init


def _apply_dcp_patch(ModelConfig):
    """Monkey-patch verify_with_parallel_config to bypass DCP assertion for prefill."""
    if getattr(
        ModelConfig.__dict__.get("verify_with_parallel_config"),
        "_neuron_dcp_patched",
        False,
    ):
        return

    _orig_verify = ModelConfig.verify_with_parallel_config

    def _patched_verify(self, parallel_config):
        dcp = parallel_config.decode_context_parallel_size
        if dcp > 1 and not self.use_mla:
            saved_dcp = parallel_config.decode_context_parallel_size
            parallel_config.decode_context_parallel_size = 1
            _orig_verify(self, parallel_config)
            parallel_config.decode_context_parallel_size = saved_dcp
            return
        _orig_verify(self, parallel_config)

    _patched_verify._neuron_dcp_patched = True
    ModelConfig.verify_with_parallel_config = _patched_verify


class NeuronPlatform(Platform):
    # OOT (Out-Of-Tree) refers to hardware platforms that are integrated with vLLM
    # through plugin projects.
    _enum = PlatformEnum.OOT
    # Note we need to make sure libtorch_neuronx_lite has been imported before
    # getting here. This is to guarantee the privateuseone binding and
    # neuron renaming has been registered with torch.
    device_name: str = "cpu" if envs.VLLM_NEURON_CPU_MODE else "neuron"
    device_type: str = "cpu" if envs.VLLM_NEURON_CPU_MODE else "neuron"
    ray_device_key: str = "neuron_cores"
    supported_quantization: list[str] = [
        "neuron_quant",
        "compressed-tensors",
        "modelopt",
    ]
    # Neuron quantization paths that CPU-dequant compressed-tensors weights to
    # BF16 on the loader thread. On these paths the device only ever sees BF16
    # (the graph is identical to bf16), so an on-disk compressed-tensors weight/
    # activation quant config describes the checkpoint, not what the device runs.
    # The KV-cache-only guard in _validate_quantization_config is waived for
    # them -- gated on operator intent (neuron_config.quantization), NOT the
    # checkpoint format, so pointing at an MXFP8 checkpoint WITHOUT selecting
    # this path still fails loud.
    _cpu_dequant_quantizations: frozenset[str] = frozenset({"mxfp8"})
    device_control_env_var: str = "NEURON_VISIBLE_DEVICES"
    _device_count: int = -1
    _termination_timeout_patched: bool = False
    # Max embeds one multimodal item can produce. Set once in
    # check_and_update_config. None means "no encoder validation". In embed
    # (post-merge) space, so validate_request can compare directly against
    # mm_pos.get_num_embeds().
    _max_embeds_per_image: int | None = None
    # Encoder-cache block size, when it is above 1. Each image, video frame and
    # audio clip must fill whole blocks, so validate_request rejects an item
    # whose token count does not divide it. None skips the check.
    _encoder_cache_block_size: int | None = None
    # The packing config of a vision encoder that packs frames into attention
    # blocks. validate_request rejects a request whose frames no bucket can
    # hold. None skips the check.
    _vision_packing: VisionPacking | None = None
    # Raw vision tokens per merged token of a vision model. validate_request
    # converts an item grid (raw patches) to merged tokens with it.
    _vision_merge_factor: int | None = None
    # Most encoder embeds that the scheduler gives one prefill step, when
    # segmented prefill is off. A prefill step after the first one then attends
    # only to its own tokens, so validate_request rejects a request whose
    # multimodal items do not fit one step. None skips the check.
    _prefill_step_mm_limit: int | None = None
    # Structured outputs are request-level, while the SO-off perf mode is a
    # server-level compile choice. Validate requests before they reach the
    # engine so a bad request returns a normal request error.
    _enable_structured_outputs: bool = False
    # A V2 speculative server returns logprobs of the sampled tokens but has
    # no prompt-logprobs path, so it rejects prompt_logprobs requests. Set in
    # check_and_update_config.
    _reject_prompt_logprobs: bool = False
    # Model Runner V1 takes the grammar bitmask only from schedule(), which attaches
    # none under async scheduling, so an async V1 server rejects structured-output
    # requests. Set in check_and_update_config.
    _reject_structured_outputs_async: bool = False
    # A V2 server with Neuron max_logprobs 0 compiles no logits output, so it
    # cannot return logprobs and rejects logprobs requests. Set in
    # check_and_update_config.
    _reject_logprobs: bool = False
    # On-device sampling draws one random stream for the batch, so it cannot
    # honor a per-request seed. True when on-device sampling is on. Set in
    # check_and_update_config.
    _reject_sampled_seed: bool = False
    # True when the V1 runner uses the CPU sampler on a Neuron device. There,
    # a request with a temperature above 0, a penalty or allowed_token_ids
    # stops the workers. Set in check_and_update_config.
    _reject_v1_cpu_sampled: bool = False
    # stochastic_sampling_backend="nki" (opt-in RL rollout sampling). The
    # in-graph variant runs the kernel inside the model graph; otherwise it
    # runs as a separate synchronous graph after the gathered LM head.
    _nki_sampling: bool = False
    _nki_in_graph: bool = False
    _sampling_logprobs_mode: str = "raw_logprobs"

    @classmethod
    def import_kernels(cls) -> None:
        """Import platform C kernels without leaking the caller's stack.

        The base implementation passes the live ImportError to
        ``logger.warning_once``, whose ``lru_cache`` retains the exception --
        and through ``__traceback__`` every frame on the import path,
        including the ``LLM`` instance under construction. ``vllm._C`` never
        exists on Neuron, so that would pin each process's first ``LLM``
        (and its EngineCore, and its NeuronCores) until interpreter exit.
        Suppress the imports without capturing the exception instead.
        """
        import contextlib

        with contextlib.suppress(ImportError):
            import vllm._C  # noqa: F401
        with contextlib.suppress(ImportError):
            import vllm._moe_C_stable_libtorch  # noqa: F401

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        # TODO: Return based on hardware generation like GPUs and TPUs
        # It is only used for logging and debugging - hence not critical
        return f"neuron:{device_id}"

    @classmethod
    def pre_register_and_update(cls, parser=None) -> None:
        """Register Neuron model architectures before ModelConfig validation."""
        import os

        from vllm_neuron.vllm.model_runner_v2_policy import (
            patch_vllm_config_for_neuron,
        )

        # VllmConfig.__post_init__ reads and validates this property, so install
        # the Neuron policy before ModelConfig validation constructs the config.
        patch_vllm_config_for_neuron()

        if os.environ.get("VLLM_NEURON_SYNTHETIC_MODEL") == "1":
            from vllm.model_executor.models.registry import ModelRegistry

            ModelRegistry.register_model(
                "SyntheticNeuronModel",
                "vllm_neuron.model.synthetic:SyntheticNeuronModel",
            )
            # SyntheticStackedNeuronModel (GK stacked-KV DI adaptor test) is a
            # SyntheticNeuronModel subclass; register it under the same synthetic
            # gate so it resolves in every worker subprocess.
            ModelRegistry.register_model(
                "SyntheticStackedNeuronModel",
                "vllm_neuron.model.synthetic:SyntheticStackedNeuronModel",
            )
            # Register the synthetic hybrid test models here, before ModelConfig
            # validation, so that each worker subprocess resolves them. vLLM
            # reads is_hybrid from the class when it builds ModelConfig.
            ModelRegistry.register_model(
                "SyntheticHybridNeuronModel",
                "vllm_neuron.model.synthetic.hybrid:SyntheticHybridNeuronModel",
            )
            ModelRegistry.register_model(
                "SyntheticHybridMTPNeuronModel",
                "vllm_neuron.model.synthetic.hybrid:SyntheticHybridMTPNeuronModel",
            )

    @staticmethod
    def _check_hybrid_checkpoint_grid(vllm_config: "VllmConfig") -> int | None:
        """Check that the requested cache geometry is on the recurrent checkpoint grid.

        A hybrid model declares the token alignment of its recurrent
        checkpoints (``state_prefill_checkpoint_alignment`` on each
        ``RecurrentLayerSpec``). A recurrent state saved at a multiple of it
        equals the state of a cold prefill. Prefix caching in the aligned mode
        (``mamba_cache_mode="align"``) saves the state at block ends and
        resumes it at prefix hits, so each block and each prefix match unit
        must be a multiple of the alignment. For example, a Qwen3.8 resume at
        token 64 of a 128-token GDN chunk does not match a cold prefill.

        Without the aligned mode, no request resumes from a saved state, so the
        grid does not apply. The block then keeps the hybrid alignment only.

        Args:
            vllm_config: Complete vLLM configuration of a hybrid model.

        Returns:
            The checkpoint alignment of the model in the aligned mode, or None
            in another mode or when the model declares no recurrent checkpoint.

        Raises:
            ValueError: If ``--block-size``, ``--mamba-block-size`` or
                ``--prefix-match-unit`` is not a multiple of the alignment in
                the aligned mode.

        Example:
            >>> NeuronPlatform._check_hybrid_checkpoint_grid(cfg)  # doctest: +SKIP
            128
        """
        from vllm_neuron.vllm.worker.neuron_kv_cache_allocation import (
            model_class_prefill_checkpoint_alignment,
        )

        cache_config = vllm_config.cache_config
        if getattr(cache_config, "mamba_cache_mode", "none") != "align":
            return None
        alignment = model_class_prefill_checkpoint_alignment(vllm_config)
        if alignment is None:
            return None
        requested = []
        if getattr(cache_config, "user_specified_block_size", False):
            requested.append(("--block-size", cache_config.block_size))
        mamba_block_size = _requested_mamba_block_size(cache_config)
        if mamba_block_size is not None:
            requested.append(("--mamba-block-size", mamba_block_size))
        prefix_match_unit = getattr(cache_config, "prefix_match_unit", None)
        if prefix_match_unit is not None:
            requested.append(("--prefix-match-unit", prefix_match_unit))
        for flag, value in requested:
            if value % alignment:
                raise ValueError(
                    f"{flag} {value} is not a multiple of {alignment}, the "
                    "recurrent checkpoint alignment of this hybrid model. A "
                    "recurrent state saved off this token grid does not match "
                    f"a cold prefill. Set {flag} to a multiple of {alignment}, "
                    "or remove it."
                )
        return alignment

    @staticmethod
    def _keeps_user_hybrid_block_size(vllm_config: "VllmConfig") -> bool:
        """Return whether a hybrid model keeps a requested block size.

        Model Runner V2 aligns a hybrid block so that an attention page holds a
        recurrent state page. With prefix caching (``mamba_cache_mode="align"``),
        it also rounds the block up to the recurrent checkpoint alignment, for
        example 512 tokens for Qwen3.8 at TP8. In that mode, the recurrent
        state is saved only at block ends, so that block also limits prefix
        hits.

        With MTP, vLLM drops the last prefix match unit of each prefix hit.
        The unit is the block by default, so with the aligned block, prefix
        caching with MTP seldom gets a hit. With MTP, the model keeps an
        explicit ``--block-size`` in that mode when the block is a multiple of
        its recurrent prefill checkpoint alignment. A kept block that is
        smaller than the aligned block takes a full recurrent state page, so
        an attention token takes more bytes. In the other cases, the platform
        aligns the block.

        Args:
            vllm_config: Complete vLLM configuration of a hybrid model.

        Returns:
            True when the requested block size is kept.

        Example:
            >>> NeuronPlatform._keeps_user_hybrid_block_size(cfg)  # doctest: +SKIP
            True
        """
        from vllm_neuron.vllm.worker.neuron_kv_cache_allocation import (
            model_class_prefill_checkpoint_alignment,
        )

        cache_config = vllm_config.cache_config
        if getattr(cache_config, "mamba_cache_mode", "none") != "align" or not getattr(
            cache_config, "user_specified_block_size", False
        ):
            return False
        speculative_config = getattr(vllm_config, "speculative_config", None)
        if getattr(speculative_config, "method", None) != "mtp":
            return False
        alignment = model_class_prefill_checkpoint_alignment(vllm_config)
        return alignment is not None and cache_config.block_size % alignment == 0

    @staticmethod
    def _configured_default_hybrid_block_size(
        vllm_config: "VllmConfig",
        backend_cls: type,
        checkpoint_alignment: int,
    ) -> int:
        """Return the aligned hybrid block that a server without --block-size uses.

        Read the inputs of ``_default_hybrid_block_size`` from the
        configuration: the kernel block alignment of the backend, the
        recurrent state page of the model class, and the attention bytes of
        one token. The configuration does not change, so the server keeps a
        requested block.

        Args:
            vllm_config: Complete vLLM configuration of a hybrid model.
            backend_cls: The attention backend that the alignment uses.
            checkpoint_alignment: The recurrent checkpoint alignment of the
                model, or 1 when the model declares none.

        Returns:
            The aligned block size in tokens.

        Example:
            >>> NeuronPlatform._configured_default_hybrid_block_size(  # doctest: +SKIP
            ...     cfg, NeuronAttentionBackend, 128
            ... )
            512
        """
        from vllm_neuron.vllm.worker.neuron_kv_cache_allocation import (
            attention_page_bytes_per_token,
            hybrid_kernel_block_alignment,
            model_class_state_page_size,
        )

        return _default_hybrid_block_size(
            hybrid_kernel_block_alignment(vllm_config, backend_cls),
            model_class_state_page_size(vllm_config) or 0,
            attention_page_bytes_per_token(vllm_config),
            checkpoint_alignment,
        )

    @classmethod
    def _check_requested_hybrid_block(
        cls,
        vllm_config: "VllmConfig",
        requested_block_size: int,
        requested_mamba_block_size: int | None,
        checkpoint_alignment: int | None,
        backend_cls: type,
    ) -> None:
        """Stop the startup when prefix caching cannot use a requested block.

        Use this method with prefix caching (``mamba_cache_mode="align"``)
        only. The recurrent state is saved at block ends, so the block sets
        the prefix hit granularity. vLLM sets the recurrent block to the final
        block without a message. Thus a replaced ``--block-size``, or a
        ``--mamba-block-size`` that is not the final block, does not give the
        requested prefix hits.

        The error for a replaced ``--block-size`` names the default hybrid
        block, which the server uses without ``--block-size``. The block that
        the alignment makes from the requested block can be larger. For
        example, Qwen3.8 at TP8 aligns a requested 384-token block to 768
        tokens, but the 512-token default block also works.

        Args:
            vllm_config: Complete vLLM configuration of a hybrid model, with
                the final block size.
            requested_block_size: The block size before the alignment.
            requested_mamba_block_size: The ``--mamba-block-size`` that the
                user asked for, or None.
            checkpoint_alignment: The recurrent checkpoint alignment of the
                model, or None.
            backend_cls: The attention backend that the alignment uses.

        Raises:
            ValueError: If the final block differs from a requested
                ``--block-size`` or from a requested ``--mamba-block-size``.

        Example:
            >>> NeuronPlatform._check_requested_hybrid_block(cfg, 512, None, 128, backend)  # doctest: +SKIP
        """
        cache_config = vllm_config.cache_config
        block_size = cache_config.block_size
        if (
            cache_config.user_specified_block_size
            and block_size != requested_block_size
        ):
            default_block_size = cls._configured_default_hybrid_block_size(
                vllm_config, backend_cls, checkpoint_alignment or 1
            )
            message = (
                f"--block-size {requested_block_size} is not a block that this "
                "hybrid model can use with prefix caching. The hybrid alignment "
                f"changes it to a {block_size}-token block. Remove --block-size "
                f"to use the {default_block_size}-token default hybrid block, or "
                f"set it to {default_block_size}."
            )
            if checkpoint_alignment is not None:
                message += (
                    " Prefix caching with MTP keeps a requested block that is "
                    f"a multiple of {checkpoint_alignment}."
                )
            raise ValueError(message)
        if (
            requested_mamba_block_size is not None
            and requested_mamba_block_size != block_size
        ):
            raise ValueError(
                f"The recurrent block size ({requested_mamba_block_size}) differs "
                f"from the block size ({block_size}) with prefix caching. Set "
                "--mamba-block-size to the block size, or remove it."
            )

    @staticmethod
    def _warn_replaced_hybrid_block_size(
        vllm_config: "VllmConfig", requested_block_size: int
    ) -> None:
        """Warn that the hybrid alignment replaced a requested block.

        Use this method without prefix caching only. With prefix caching, a
        replaced block stops the startup (see ``_check_requested_hybrid_block``).
        vLLM logs the change at INFO only, so a requested ``--block-size 64``
        would quietly become 448 for Qwen3.8 at TP8.

        Args:
            vllm_config: Complete vLLM configuration of a hybrid model, with
                the final block size.
            requested_block_size: The ``--block-size`` that the user asked for.

        Example:
            >>> NeuronPlatform._warn_replaced_hybrid_block_size(cfg, 64)  # doctest: +SKIP
        """
        block_size = vllm_config.cache_config.block_size
        logger.warning(
            "Model Runner V2 replaces the requested %d-token block with the "
            "%d-token hybrid block. The attention page of a hybrid block must "
            "hold one recurrent state page. Remove --block-size to use the "
            "default hybrid block, or set it to %d.",
            requested_block_size,
            block_size,
            block_size,
        )

    @classmethod
    def _set_hybrid_block_size(
        cls, vllm_config: "VllmConfig", backend_classes: list
    ) -> None:
        """Set the final block of a hybrid model on Model Runner V2.

        Align the block so that an attention page holds a recurrent state page.
        With prefix caching (``mamba_cache_mode="align"``), keep the block on
        the recurrent checkpoint grid (see ``_check_hybrid_checkpoint_grid``).
        Prefix caching with MTP keeps a requested block on that grid (see
        ``_keeps_user_hybrid_block_size``).

        With prefix caching, the startup stops when the final block differs
        from a requested ``--block-size`` or ``--mamba-block-size``. Without
        prefix caching, the aligned block can replace a requested block. A
        warning then gives the two blocks.

        Args:
            vllm_config: Complete vLLM configuration of a hybrid model.
            backend_classes: The attention backends of the model. The
                alignment uses the first backend.

        Raises:
            ValueError: If a requested value is not on the checkpoint grid, or
                if prefix caching cannot use a requested block size.

        Example:
            >>> NeuronPlatform._set_hybrid_block_size(cfg, [backend])  # doctest: +SKIP
        """
        cache_config = vllm_config.cache_config
        checkpoint_alignment = cls._check_hybrid_checkpoint_grid(vllm_config)
        prefix_caching = getattr(cache_config, "mamba_cache_mode", "none") == "align"
        requested_block_size = cache_config.block_size
        # Read the recurrent block before the alignment. In the aligned mode,
        # vLLM sets it to the final block without a message.
        requested_mamba_block_size = (
            _requested_mamba_block_size(cache_config) if prefix_caching else None
        )
        if checkpoint_alignment is not None and cls._keeps_user_hybrid_block_size(
            vllm_config
        ):
            # Prefix caching saves the recurrent state at each block end, and
            # MTP drops the last prefix match unit of each hit. The unit is the
            # block by default, so a small block gives prefix hits at a fine
            # granularity. The model runner pads each smaller attention page to
            # the recurrent state page. The attention K/V lives in a dense
            # buffer.
            aligned_block_size = cls._configured_default_hybrid_block_size(
                vllm_config, backend_classes[0], checkpoint_alignment
            )
            cache_config.mamba_block_size = requested_block_size
        else:
            if checkpoint_alignment is not None:
                # Aligned mode only. vLLM aligns the block in steps of the
                # current block. Make each step a multiple of the checkpoint
                # alignment, so the aligned block and each block end stay on
                # the checkpoint grid. A requested block is already a multiple.
                cache_config.block_size = math.lcm(
                    requested_block_size, checkpoint_alignment
                )
            cls._align_hybrid_block_size(vllm_config, backend_classes[0])
            cls._check_aligned_block_size(
                vllm_config, backend_classes, requested_block_size
            )
            aligned_block_size = cache_config.block_size
        if prefix_caching:
            cls._check_requested_hybrid_block(
                vllm_config,
                requested_block_size,
                requested_mamba_block_size,
                checkpoint_alignment,
                backend_classes[0],
            )
        block_size = cache_config.block_size
        if block_size < aligned_block_size:
            # Only a block that prefix caching with MTP keeps is smaller.
            logger.warning(
                "Prefix caching with MTP keeps the requested %d-token block, "
                "which is smaller than the %d-token aligned hybrid block. Each "
                "block still takes a full recurrent state page, so an attention "
                "token takes more bytes. At a long context, the KV cache holds "
                "fewer tokens. Remove --block-size to use the aligned block.",
                block_size,
                aligned_block_size,
            )
        elif (
            cache_config.user_specified_block_size
            and block_size != requested_block_size
        ):
            cls._warn_replaced_hybrid_block_size(vllm_config, requested_block_size)

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: "VllmConfig") -> None:
        """Default block_size to 32 for Neuron when the user didn't override.

        On Model Runner V2, align a hybrid cache page with its recurrent state
        page (see ``_set_hybrid_block_size``). With prefix caching in the
        aligned mode, keep the block on the recurrent checkpoint grid of the
        model (see ``_check_hybrid_checkpoint_grid``). Then set the default
        DCP interleave size from the final block size.

        This method normally runs after the worker creates the attention
        layers. Neuron models own their attention modules, so the vLLM layer
        registry can still be empty; in that case use Neuron's cache-layout
        backend directly.

        The alignment reads the recurrent state page from the registered model
        class. A Neuron hybrid model class must define
        ``get_mamba_specs_from_config`` with the same state layout as its
        ``RecurrentLayerSpec`` entries.
        """
        cache_config = vllm_config.cache_config
        if not cache_config.user_specified_block_size:
            # Qwen3.5 is measured at block size 64: its decode attention reads
            # the cache by block, and the DeltaNet snapshots align to 128.
            cache_config.block_size = (
                64 if cls._is_qwen3_5(vllm_config) else _NEURON_DEFAULT_BLOCK_SIZE
            )

        model_config = vllm_config.model_config
        # Only Model Runner V2 lays out hybrid caches from the aligned page. The
        # V1 runner keeps its own hybrid geometry.
        if (
            model_config
            and model_config.is_hybrid
            and getattr(vllm_config, "use_v2_model_runner", False)
        ):
            backend_classes = cls._find_non_ssm_backends(vllm_config)
            if not backend_classes:
                from vllm_neuron.vllm.attention.attn import NeuronAttentionBackend

                backend_classes = [NeuronAttentionBackend]
            cls._set_hybrid_block_size(vllm_config, backend_classes)

        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.decode_context_parallel_size > 1
            and parallel_config.cp_kv_cache_interleave_size
            == _UPSTREAM_DCP_INTERLEAVE_DEFAULT
        ):
            parallel_config.cp_kv_cache_interleave_size = cache_config.block_size

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: "VllmConfig") -> None:
        """Default the optimization level to O2 on the native route.

        vLLM defaults optimization_level to O2. The native (backend=neuron)
        route keeps O2. -O1 has nondeterministic instruction scheduling that
        makes native compiles flaky, so the native route compiles at O2.
        The XLA route keeps its O1 default.

        An explicit level is always honored: `--optimization-level` (CLI or
        ``--config`` file) or the offline `LLM(optimization_level=...)` API
        (detected via `_llm_init_explicit_optimization_level`).

        TODO: address the -O1 issue so the native route does not need a
        different default.
        """
        from vllm.config.vllm import OptimizationLevel

        explicit = (
            any(a.startswith("--optimization-level") for a in sys.argv)
            or "--optimization-level" in _config_file_flags(sys.argv)
            or _llm_init_explicit_optimization_level
        )
        # Record the signal for the model runner. An explicit level from the
        # caller must win over a model's per-graph default (see
        # compiler_args_for). This hook is the only point where the signal is
        # valid: the CLI argv and the offline-API flag are both still readable
        # here, before EngineArgs defaulting hides them.
        vllm_config._neuron_optimization_level_explicit = explicit
        if explicit:
            logger.info(
                "Explicit --optimization-level: keeping O%s",
                vllm_config.optimization_level.value,
            )
            return
        # The native route keeps vLLM's O2 default. Do not downgrade it.
        if envs.is_native_backend():
            logger.info(
                "Using default optimization level O%s on the Neuron native route",
                vllm_config.optimization_level.value,
            )
            return
        # XLA route: keep the historical O1 default. Non-O2 values come only
        # from the offline API, so lower the ambiguous O2 default alone.
        if vllm_config.optimization_level == OptimizationLevel.O2:
            vllm_config.optimization_level = OptimizationLevel.O1
            logger.info("Defaulting optimization level to O1 on the XLA route")

    @classmethod
    def _resolve_video_shard_encoder_cache_size(
        cls, vllm_config: "VllmConfig", scheduler_config
    ) -> None:
        """Make long-video sharding current, and size the encoder cache for the shards.

        With sharding, the scheduler encodes a shard in a prefill step that
        reaches it, and frees it after prefill passes it. One prefill step
        encodes up to ``VideoShardConfig.prefill_encode_shards`` shards, and
        the cache holds ``VideoShardConfig.encoder_cache_shards`` shards. An
        encoder-only engine holds two shards. The upstream default comes from
        ``max_num_batched_tokens``, which can be smaller. Log the result one
        time, so that the sharding settings of the server are visible.

        This runs before the engine builds the scheduler and the model runner,
        so both follow the new size. It only raises the size. It also checks
        the sharding settings (``check_video_shard_settings``).

        Args:
            vllm_config: The engine configuration.
            scheduler_config: The scheduler configuration to update.

        Raises:
            ValueError: If the settings break a long-video sharding rule.
        """
        from vllm_neuron.utils.video_sharding import (
            check_video_shard_settings,
            configure_video_sharding,
            prefill_shard_counts,
        )

        shard_config = configure_video_sharding(vllm_config)
        if shard_config is None:
            return
        check_video_shard_settings(vllm_config)
        counts = prefill_shard_counts(vllm_config)
        encode_shards, cache_shards = counts if counts is not None else (1, 2)
        needed = cache_shards * shard_config.shard_embeds
        scheduler_config.encoder_cache_size = max(
            scheduler_config.encoder_cache_size, needed
        )
        logger.info(
            "Long-video sharding is on. A shard has up to %d embeds. One step "
            "encodes up to %d shards, and the encoder cache holds %d shards "
            "(encoder_cache_size %d).",
            shard_config.shard_embeds,
            encode_shards,
            cache_shards,
            scheduler_config.encoder_cache_size,
        )

    @classmethod
    def _resolve_prefill_step_mm_limit(
        cls, vllm_config: "VllmConfig", model_config, scheduler_config
    ) -> int | None:
        """Return the encoder embeds of one prefill step when segmented prefill is off.

        The scheduler ends a prefill step before a multimodal item that the
        encoder budget or the encoder cache cannot take in that step. The next
        step then prefills the rest of the prompt. Without segmented prefill,
        that step attends only to its own tokens, so the output is wrong and no
        error occurs. With segmented prefill on, the next step reads the
        earlier tokens from the KV cache, and no limit applies.

        A local encoder takes at most the encoder budget in one step: the
        largest bucket (``_max_embeds_per_image``), or with long-video sharding
        the shards of one step (``VideoShardConfig.prefill_encode_shards``). A
        language-only EPD engine (PD) loads the embeds from the encoder
        engines, so only its encoder cache limits a step. An encoder-only
        engine (VE) has no prefill.

        This limit covers the cut that a multimodal item causes. It does not
        cover a text prompt that is longer than ``max_num_batched_tokens``.
        That case occurs when segmented prefill is off for another reason
        than ``max_num_batched_tokens >= max_model_len``: a step budget that
        is not a supported segment size, or a non-packed FP8 KV cache.

        Args:
            vllm_config: The engine configuration.
            model_config: The model configuration.
            scheduler_config: The scheduler configuration, after the encoder
                cache size is resolved.

        Returns:
            The limit in encoder embeds, or None when no limit applies.
        """
        from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

        multimodal_config = getattr(model_config, "multimodal_config", None)
        if multimodal_config is None or getattr(
            multimodal_config, "mm_encoder_only", False
        ):
            return None
        additional = vllm_config.additional_config or {}
        language_only = bool(additional.get("mm_language_model_only"))
        if not cls._max_embeds_per_image and not language_only:
            # The engine has no Neuron encoder budget, so no encoder limit cuts
            # a prefill step.
            return None
        if segmented_prefill_enabled(
            additional.get("neuron_config") or {},
            scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
            vllm_config.cache_config.cache_dtype,
        ):
            return None

        from vllm_neuron.utils.video_sharding import (
            get_video_shard_config,
            prefill_shard_counts,
        )

        limits = []
        if scheduler_config.encoder_cache_size:
            limits.append(scheduler_config.encoder_cache_size)
        if cls._max_embeds_per_image and not language_only:
            step_limit = cls._max_embeds_per_image
            shard_config = get_video_shard_config()
            counts = prefill_shard_counts(vllm_config) if shard_config else None
            if counts is not None:
                # NeuronScheduler gives one step the same encoder budget.
                step_limit = max(step_limit, counts[0] * shard_config.shard_embeds)
            limits.append(step_limit)
        if not limits:
            return None
        return min(limits)

    @classmethod
    def _resolve_encoder_cache_size(
        cls, vllm_config: "VllmConfig", model_config, scheduler_config
    ) -> None:
        """Raise the encoder-cache budget to a user-set block count.

        Upstream derives ``scheduler_config.encoder_cache_size`` from
        ``max_num_batched_tokens``, a language-model batching budget. A user-set
        ``encoder_cache_num_blocks`` takes priority. Raise the budget to the
        largest token count that the blocks hold, so the scheduler's
        EncoderCacheManager keeps as many items as the device buffer holds.

        This matters most on a disaggregated vision engine (EC producer). It
        holds each encoded item until a remote prefill engine pulls it, so its
        cache must cover every item that is encoded but not read yet.

        This runs before the engine builds the scheduler and the model runner,
        so both follow the new size. The budget is never lowered. Upstream also
        raises it to hold one largest item. The runner then raises an error if
        the user-set count cannot hold the budget.

        Args:
            vllm_config: The engine configuration.
            model_config: The model configuration, for the cache layout.
            scheduler_config: The scheduler configuration to update.
        """
        encoder_config_dict = vllm_config.additional_config.get("encoder_neuron_config")
        if not encoder_config_dict:
            return
        num_blocks = encoder_config_dict.get("encoder_cache_num_blocks")
        if not num_blocks:
            return

        from vllm_neuron.model.neuron_config import EncoderNeuronConfig
        from vllm_neuron.utils.mm_utils import get_encoder_cache_size_for_blocks

        encoder_config = EncoderNeuronConfig.from_dict(encoder_config_dict)
        # One block is scratch: it absorbs encoder padding writes and never holds
        # an item, so it cannot count toward the budget.
        budget = get_encoder_cache_size_for_blocks(
            model_config.hf_config, encoder_config, num_blocks - 1
        )
        if budget <= scheduler_config.encoder_cache_size:
            return

        logger.info(
            "Encoder-cache budget: %d -> %d embeds, to fill the %d allocatable "
            "blocks of encoder_cache_num_blocks. The default comes from "
            "max_num_batched_tokens.",
            scheduler_config.encoder_cache_size,
            budget,
            num_blocks - 1,
        )
        scheduler_config.encoder_cache_size = budget

    @staticmethod
    def _runs_vision_encoder(model_config) -> bool:
        """Return True if the server runs the vision encoder of the checkpoint.

        A checkpoint with a ``vision_config`` served with vLLM's
        ``language_model_only`` (which the Qwen3.5 defaults set) takes no
        multimodal input, so it gets no encoder settings: the runner then has
        no ``encoder_neuron_config``, and a client that checks for an encoder
        (ART's weight refresh) sees a text-only server. Precomputed embeddings
        (``enable_mm_embeds``) still need the encoder settings.
        """
        if not hasattr(model_config.hf_config, "vision_config"):
            return False
        mm_config = getattr(model_config, "multimodal_config", None)
        return not (
            mm_config is not None
            and mm_config.language_model_only
            and not getattr(mm_config, "enable_mm_embeds", False)
        )

    @classmethod
    def _check_vision_graph_shapes(
        cls, encoder_config_dict: dict, model_config
    ) -> None:
        """Check an explicit vision graph list against the other encoder options.

        The graph list replaces the token buckets, so no bucket is generated.
        ``EncoderNeuronConfig`` validates the list itself.

        Args:
            encoder_config_dict: The ``encoder_neuron_config`` dict.
            model_config: The model configuration, for ``max_pixels``.

        Raises:
            ValueError: If another bucket option is also set, or ``max_pixels``
                gives an image larger than the largest block of the list.
        """
        from vllm_neuron.model.neuron_config import EncoderNeuronConfig

        for option in ("num_encoder_input_buckets", "max_encoder_seq_len"):
            if encoder_config_dict.get(option):
                raise ValueError(
                    f"Set encoder_graph_shapes or {option}, not both. "
                    "encoder_graph_shapes gives the compiled graphs."
                )
        # from_dict validates the list and reports a bad entry.
        largest_block_size = EncoderNeuronConfig.from_dict(
            encoder_config_dict
        ).get_attention_block_sizes()[-1]
        mm_config = getattr(model_config, "multimodal_config", None)
        max_pixels = (
            (mm_config.mm_processor_kwargs or {}).get("max_pixels")
            if mm_config
            else None
        )
        if max_pixels:
            from vllm_neuron.utils.mm_utils import get_max_pixels_token_count

            per_image_tokens = get_max_pixels_token_count(
                model_config.hf_config, max_pixels
            )
            if per_image_tokens is not None and per_image_tokens > largest_block_size:
                raise ValueError(
                    f"max_pixels={max_pixels} gives images of {per_image_tokens} "
                    f"vision tokens, more than the largest block of "
                    f"encoder_graph_shapes ({largest_block_size}). Add a graph with "
                    "a larger block, or reduce max_pixels."
                )

    @classmethod
    def _resolve_block_graph_shapes(cls, encoder_config_dict: dict) -> None:
        """Convert an explicit graph list to block-count buckets (audio).

        An encoder without ``vision_config`` (Qwen3-ASR) counts its buckets in
        blocks and has one attention block size. So ``[block_size, num_blocks]``
        is ``encoder_attention_block_size=block_size`` with the bucket
        ``num_blocks``.

        Args:
            encoder_config_dict: The ``encoder_neuron_config`` dict. Updated in
                place.

        Raises:
            ValueError: If the list has more than one block size, or another
                bucket option is also set.
        """
        from vllm_neuron.model.neuron_config import EncoderNeuronConfig

        config = EncoderNeuronConfig.from_dict(encoder_config_dict)
        block_sizes = config.get_attention_block_sizes()
        if len(block_sizes) != 1:
            raise ValueError(
                f"encoder_graph_shapes has the block sizes {block_sizes}. This "
                "encoder counts its buckets in blocks and uses one attention block "
                "size. Use one block size."
            )
        if encoder_config_dict.get("num_encoder_input_buckets"):
            raise ValueError(
                "Set encoder_graph_shapes or num_encoder_input_buckets, not both."
            )
        shapes = encoder_config_dict.pop("encoder_graph_shapes")
        encoder_config_dict[cls._PLATFORM_TOKEN_BUCKETS_KEY] = True
        encoder_config_dict["encoder_attention_block_size"] = block_sizes[0]
        encoder_config_dict["num_encoder_input_buckets"] = sorted(
            num_blocks for _, num_blocks in shapes
        )
        logger.info(
            "encoder_graph_shapes %s: block size %d, buckets of %s blocks.",
            shapes,
            block_sizes[0],
            encoder_config_dict["num_encoder_input_buckets"],
        )

    @classmethod
    def _resolve_vision_auto_config(
        cls, vllm_config: "VllmConfig", model_config
    ) -> None:
        """Auto-generate the vision encoder graphs when not explicitly configured.

        The default is ``encoder_graph_shapes``. Explicit
        ``num_encoder_input_buckets`` stay token buckets, unless ``max_pixels``
        needs a larger block.

        Vision only: each value counts pre-merge vision tokens, and an audio
        encoder counts blocks in the same field. The caller gates on
        ``hasattr(hf_config, "vision_config")``.
        """
        from vllm_neuron.model.neuron_config import EncoderNeuronConfig
        from vllm_neuron.utils.bucket_utils import (
            next_power_of_2,
        )

        if "encoder_neuron_config" not in vllm_config.additional_config:
            vllm_config.additional_config["encoder_neuron_config"] = {}
        encoder_config_dict = vllm_config.additional_config["encoder_neuron_config"]
        if encoder_config_dict.get("encoder_graph_shapes"):
            cls._check_vision_graph_shapes(encoder_config_dict, model_config)
            return
        block_size = encoder_config_dict.get(
            "encoder_attention_block_size",
            EncoderNeuronConfig.encoder_attention_block_size,
        )
        # A block size for the largest image, when max_pixels needs one.
        large_block_size = None

        mm_config = getattr(model_config, "multimodal_config", None)
        user_max_pixels = None
        if mm_config and mm_config.mm_processor_kwargs:
            user_max_pixels = mm_config.mm_processor_kwargs.get("max_pixels")
        if user_max_pixels:
            from vllm_neuron.utils.mm_utils import get_max_pixels_token_count

            per_image_tokens = get_max_pixels_token_count(
                model_config.hf_config, user_max_pixels
            )
            if per_image_tokens is not None and per_image_tokens > block_size:
                large_block_size = next_power_of_2(per_image_tokens)
        largest_block_size = large_block_size or block_size

        generated = not encoder_config_dict.get("num_encoder_input_buckets")
        if generated:
            cls._generate_vision_buckets(
                vllm_config, encoder_config_dict, block_size, largest_block_size
            )
        elif encoder_config_dict.get("max_encoder_seq_len"):
            raise ValueError(
                "Cannot set both num_encoder_input_buckets and max_encoder_seq_len in encoder_neuron_config. Use num_encoder_input_buckets for explicit control, or max_encoder_seq_len to cap auto-generated buckets."
            )
        else:
            max_explicit = max(encoder_config_dict["num_encoder_input_buckets"])
            if max_explicit < largest_block_size:
                raise ValueError(
                    f"Largest bucket ({max_explicit}) is smaller than the largest "
                    f"encoder attention block size ({largest_block_size}). "
                    "Increase num_encoder_input_buckets or reduce max_pixels."
                )
        if generated or large_block_size is not None:
            cls._replace_buckets_with_graphs(
                vllm_config, encoder_config_dict, large_block_size, user_max_pixels
            )

    @classmethod
    def _generate_vision_buckets(
        cls,
        vllm_config: "VllmConfig",
        encoder_config_dict: dict,
        block_size: int,
        largest_block_size: int,
    ) -> None:
        """Generate vision token buckets from max_model_len and max_encoder_seq_len."""
        from vllm_neuron.utils.bucket_utils import (
            get_default_num_encoder_input_buckets,
            next_power_of_2,
        )
        from vllm_neuron.utils.mm_utils import get_vision_token_merge_factor

        merge_factor = get_vision_token_merge_factor(vllm_config.model_config.hf_config)
        max_model_len = vllm_config.model_config.max_model_len
        max_bucket = next_power_of_2(max_model_len * merge_factor)

        max_encoder_seq_len = (
            encoder_config_dict.get("max_encoder_seq_len") or largest_block_size
        )
        if max_encoder_seq_len < largest_block_size:
            raise ValueError(
                f"max_encoder_seq_len ({max_encoder_seq_len}) must be >= the "
                f"largest encoder attention block size ({largest_block_size})."
            )
        max_bucket = min(max_bucket, max_encoder_seq_len)

        buckets = get_default_num_encoder_input_buckets(max_bucket, block_size)
        encoder_config_dict["num_encoder_input_buckets"] = buckets

        logger.info(
            "Auto-generated encoder buckets %s (max_model_len=%d, max_encoder_seq_len=%d).",
            buckets,
            max_model_len,
            max_encoder_seq_len,
        )
        if max_encoder_seq_len < next_power_of_2(max_model_len * merge_factor):
            logger.info(
                "Encoder buckets are capped by max_encoder_seq_len=%d. "
                "Set max_encoder_seq_len in encoder_neuron_config to increase.",
                max_encoder_seq_len,
            )

    @classmethod
    def _replace_buckets_with_graphs(
        cls,
        vllm_config: "VllmConfig",
        encoder_config_dict: dict,
        large_block_size: int | None = None,
        max_pixels: int | None = None,
    ) -> None:
        """Replace the token buckets with the graphs that they compile.

        Each bucket gives the ``[block_size, num_blocks]`` graph that the token
        bucket compiles, so the compiled graphs do not change. A bucket then
        holds all the tokens of its graph: at vision DP > 1, that can be more
        than the token bucket. The result is ``encoder_graph_shapes``, so the
        log shows every graph that compiles.

        When ``max_pixels`` gives an image larger than
        ``encoder_attention_block_size``, also add the graphs of
        ``large_block_size`` for the same buckets. A run of smaller images keeps
        its smaller blocks.

        Args:
            vllm_config: The engine configuration, for the vision DP degree.
            encoder_config_dict: The ``encoder_neuron_config`` dict. Updated in
                place.
            large_block_size: The block size for the largest image, or None.
            max_pixels: The ``max_pixels`` that needs the larger block, or None.
        """
        from vllm_neuron.model.neuron_config import (
            EncoderNeuronConfig,
            compiled_block_count,
        )

        config = EncoderNeuronConfig.from_dict(encoder_config_dict)
        _, dp_size = config.resolve_tp_dp(vllm_config.parallel_config.world_size)
        block_sizes = (config.encoder_attention_block_size,)
        if large_block_size is not None:
            block_sizes += (large_block_size,)
        shapes = sorted(
            {
                (size, compiled_block_count(bucket, size, dp_size))
                for size in block_sizes
                for bucket in config.num_encoder_input_buckets
            }
        )
        encoder_config_dict.pop("num_encoder_input_buckets")
        encoder_config_dict.pop("max_encoder_seq_len", None)
        encoder_config_dict["encoder_graph_shapes"] = [list(s) for s in shapes]
        if large_block_size is None:
            logger.info(
                "Encoder graphs %s.", encoder_config_dict["encoder_graph_shapes"]
            )
            return
        logger.info(
            "Encoder graphs %s: added block size %d to fit max_pixels=%d. Each "
            "encoder run uses the smallest block size that holds its largest image.",
            encoder_config_dict["encoder_graph_shapes"],
            large_block_size,
            max_pixels,
        )

    # Token-bucket options that encoder_graph_shapes replaces. They still work,
    # and a config that sets them gets a deprecation warning.
    _TOKEN_BUCKET_OPTIONS = (
        "num_encoder_input_buckets",
        "encoder_attention_block_size",
    )
    # The encoder_neuron_config key that marks the token-bucket options that the
    # platform wrote from an audio graph list. A later config pass then does not
    # take them for options of the user. The key is next to the options, because
    # VllmConfig copies additional_config but keeps the nested dicts.
    _PLATFORM_TOKEN_BUCKETS_KEY = "_platform_token_buckets"

    # Deprecated encoder option names, mapped to current name.
    _DEPRECATED_ENCODER_OPTIONS = {
        "num_vision_tokens_buckets": "num_encoder_input_buckets",
        "vision_attention_block_size": "encoder_attention_block_size",
        "max_vision_seq_len": "max_encoder_seq_len",
    }

    @classmethod
    def _migrate_deprecated_encoder_config(cls, vllm_config: "VllmConfig") -> None:
        """Accept the old ``vision_neuron_config`` option names.

        Raises:
            ValueError: If a new and an old name are both set, or if the config
                sets ``encoder_attention_block_sizes``, which was removed.
        """

        additional_config = vllm_config.additional_config
        if "vision_neuron_config" in additional_config:
            if additional_config.get("encoder_neuron_config"):
                raise ValueError(
                    "'vision_neuron_config' is deprecated and conflicts with "
                    "'encoder_neuron_config'. Remove 'vision_neuron_config'."
                )
            logger.warning(
                "'vision_neuron_config' is deprecated. Its value applies as "
                "'encoder_neuron_config'. Rename the option to "
                "'encoder_neuron_config'."
            )
            additional_config["encoder_neuron_config"] = additional_config.pop(
                "vision_neuron_config"
            )

        encoder_config = additional_config.get("encoder_neuron_config")
        if not isinstance(encoder_config, dict):
            return

        # A list of block sizes cannot map to a list of graphs, so a removed
        # option gives an error, not a rename.
        if "encoder_attention_block_sizes" in encoder_config:
            raise ValueError(
                "'encoder_attention_block_sizes' was removed. Set "
                "'encoder_graph_shapes', a list of [block_size, num_blocks] "
                "graphs. Or set max_pixels, and the platform adds the larger "
                "block size."
            )

        for old_name, new_name in cls._DEPRECATED_ENCODER_OPTIONS.items():
            if old_name not in encoder_config:
                continue
            if new_name in encoder_config:
                raise ValueError(
                    f"'{old_name}' is deprecated and conflicts with "
                    f"'{new_name}'. Remove '{old_name}'."
                )
            logger.warning(
                "'%s' is deprecated. Its value applies as '%s'. Rename the "
                "option to '%s'.",
                old_name,
                new_name,
                new_name,
            )
            encoder_config[new_name] = encoder_config.pop(old_name)

        deprecated = [
            name for name in cls._TOKEN_BUCKET_OPTIONS if name in encoder_config
        ]
        if deprecated and not encoder_config.get(cls._PLATFORM_TOKEN_BUCKETS_KEY):
            logger.warning(
                "encoder_neuron_config sets the deprecated option(s) %s, which a "
                "later release removes. Set 'encoder_graph_shapes', a list of "
                "[block_size, num_blocks] graphs, instead.",
                " and ".join(f"'{name}'" for name in deprecated),
            )

    @classmethod
    def _resolve_gk_decode(cls, vllm_config: "VllmConfig") -> None:
        """Resolve the GPT-OSS decode giga-kernel selection in neuron_config.

        ``neuron_config.gk_decode`` has three values:

        * Not set: select the giga-kernel when the configuration meets every
          requirement in ``gk_decode_constraints``.
        * ``true``: select the giga-kernel. Raise if a requirement fails.
        * ``false``: do not select the giga-kernel.

        ``neuron_config.gk_variant`` selects the giga-kernel, and with it the
        requirements: c128_trn3_gen1 (the default ``"c128"``), c512_trn3_gen1
        (``"c512"``) or c1024_trn3_gen1 (``"c1024"``).

        The runner policy, the model factory and the NIXL connector all read
        the result from the shared neuron_config dict. An automatic "off"
        leaves the key unset, so a later pass of this hook decides again.

        Args:
            vllm_config: The vLLM config.

        Raises:
            ValueError: If gk_decode is not a bool, or if gk_decode is true and
                a requirement fails.

        Example:
            >>> NeuronPlatform._resolve_gk_decode(vllm_config)  # doctest: +SKIP
        """
        model_config = vllm_config.model_config
        if model_config is None:
            return
        architectures = getattr(model_config.hf_config, "architectures", None) or []
        if "GptOssForCausalLM" not in architectures:
            return
        neuron_config = vllm_config.additional_config.setdefault("neuron_config", {})
        requested = neuron_config.get("gk_decode")
        if requested is not None and not isinstance(requested, bool):
            raise ValueError(
                f"neuron_config.gk_decode is {requested!r}, which is not a bool. "
                "Set it to true or false, or remove it for automatic selection."
            )
        if requested is False:
            logger.info(
                "[gk_decode] Off: neuron_config.gk_decode is false, so the "
                "decode uses the per-layer model."
            )
            return

        from libtorch_neuronx_lite.compile.platform import get_platform_target
        from vllm_neuron.model.gpt_oss.gk_decode_constraints import (
            c128_trn3_gen1_violations,
            c512_trn3_gen1_violations,
            c1024_trn3_gen1_violations,
            gk_decode_inputs_from_vllm_config,
        )
        from vllm_neuron.model.neuron_config import (
            GK_VARIANT_C128,
            GK_VARIANT_C512,
            GK_VARIANT_C1024,
            GK_VARIANTS,
        )
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        cache_config = vllm_config.cache_config
        block_size = (
            cache_config.block_size
            if cache_config.user_specified_block_size
            else _NEURON_DEFAULT_BLOCK_SIZE
        )
        inputs = gk_decode_inputs_from_vllm_config(
            vllm_config,
            platform_target=get_platform_target(),
            logical_nc_config=get_logical_nc_config(),
            block_size=block_size,
        )
        # NeuronConfig is built after this hook, so check gk_variant here. A wrong
        # value would otherwise get the reasons of the c128 kernel.
        gk_variant = neuron_config.get("gk_variant", GK_VARIANT_C128)
        if gk_variant not in GK_VARIANTS:
            raise ValueError(
                f"gk_variant must be one of {list(GK_VARIANTS)}, got "
                f"{gk_variant!r}. Set neuron_config.gk_variant to a valid "
                "variant, or remove it to use the default (c128)."
            )
        if gk_variant == GK_VARIANT_C512:
            kernel, violations = "c512_trn3_gen1", c512_trn3_gen1_violations(inputs)
        elif gk_variant == GK_VARIANT_C1024:
            kernel, violations = "c1024_trn3_gen1", c1024_trn3_gen1_violations(inputs)
        else:
            kernel, violations = "c128_trn3_gen1", c128_trn3_gen1_violations(inputs)
        if violations:
            if requested:
                raise ValueError(
                    "neuron_config.gk_decode is true, but the configuration does "
                    f"not meet the {kernel} giga-kernel requirements: "
                    + "; ".join(violations)
                    + ". Correct the configuration, or remove gk_decode."
                )
            neuron_config.pop("gk_decode", None)
            # Log at INFO only for a server that is a likely giga-kernel
            # candidate, so other GPT-OSS servers do not log a long reason list.
            # kv_both selected the giga-kernel before this check existed, so
            # log its "off" at INFO too.
            candidate = (
                inputs.quantization == "mxfp4"
                and inputs.kv_role in ("kv_consumer", "kv_both")
                and (inputs.platform_target or "").startswith("trn3")
            )
            (logger.info if candidate else logger.debug)(
                "[gk_decode] Off: the decode uses the per-layer model, because %s.",
                "; ".join(violations),
            )
            return

        neuron_config["gk_decode"] = True
        logger.info(
            "[gk_decode] On: the configuration meets every %s giga-kernel "
            "requirement%s.",
            kernel,
            "" if requested else ", so vLLM Neuron selects it automatically",
        )
        # envs.py forces NKILIB_EXPERIMENTAL_ATTN_TKG_NO_SWAP=1 on
        # every process as the Qwen3-MoE packed-KV workaround.
        # The GPT-OSS decode giga-kernel is correct only on nkilib's
        # default QK-swap path. On the non-swap path, its single-pass
        # attention over a long prior context returns wrong values.
        # The model then loses the prompt. Restore the default here.
        # This runs in the launcher process, before the engine and
        # worker processes inherit the environment and import
        # nkilib. nkilib reads the variable once at import time.
        # The write is unconditional on purpose: an explicit "1" in
        # the environment is indistinguishable from the envs.py
        # default, and the giga-kernel decode must not run on the
        # non-swap path. Log it, so the trace shows the kernel path.
        logger.info(
            "[gk_decode] Set NKILIB_EXPERIMENTAL_ATTN_TKG_NO_SWAP=0: "
            "the giga-kernel decode uses the kernel default QK-swap "
            "attention path."
        )
        os.environ["NKILIB_EXPERIMENTAL_ATTN_TKG_NO_SWAP"] = "0"

    @classmethod
    def _apply_logical_nc_config(cls, vllm_config: "VllmConfig") -> None:
        """Apply ``additional_config["logical_nc_config"]`` to this process.

        A Qwen3.5 model that sets neither this value nor
        ``NEURON_LOGICAL_NC_CONFIG`` runs at LNC 2.

        Args:
            vllm_config: The vLLM config.

        Example:
            >>> NeuronPlatform._apply_logical_nc_config(vllm_config)  # doctest: +SKIP
        """
        lnc = logical_nc_config_from(getattr(vllm_config, "additional_config", None))
        if lnc is not None:
            apply_logical_nc_config(lnc)
        elif cls._is_qwen3_5(vllm_config):
            import vllm_neuron

            # The Qwen3.5 kernels and serving defaults are measured at LNC 2, the
            # degree of the releases before 0.32. A degree that the caller sets in
            # NEURON_LOGICAL_NC_CONFIG wins.
            if vllm_neuron.CALLER_LOGICAL_NC_CONFIG is None:
                apply_logical_nc_config(2, source="the Qwen3.5 default")

    @classmethod
    def _apply_gpsimd_kernel_libs_default(cls, vllm_config: "VllmConfig") -> None:
        """Keep the runtime on the shared GpSIMD library when a draft model runs.

        By default, the Neuron runtime gives each NEFF its own GpSIMD kernel
        library. The target NEFF and the draft NEFF of speculative decoding run
        on the same NeuronCores. After the draft NEFF runs, the target NEFF then
        computes wrong hidden states from the first layer on, and each prefill
        gives a wrong first token. The shared library does not have this
        problem.

        This method runs in the launcher process, before the engine and the
        workers start, so they inherit the value. A value in the launch
        environment wins.

        Args:
            vllm_config: The server configuration.

        Example:
            >>> NeuronPlatform._apply_gpsimd_kernel_libs_default(vllm_config)  # doctest: +SKIP
        """
        # Each speculative method of the Neuron runners (EAGLE3, DFlash) has a
        # draft model.
        if vllm_config.speculative_config is None:
            return
        os.environ.setdefault(_GPSIMD_KERNEL_LIBS_ENV, "0")

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Configure vLLM for vLLM Neuron platform."""
        from vllm.config import WatermarkConfig

        # vLLM 0.30 (#54053) watermarks only in the GPU MRv2 sampler; neither
        # Neuron runner applies it, so the output would be unwatermarked.
        if isinstance(getattr(vllm_config, "watermark_config", None), WatermarkConfig):
            raise ValueError("watermark_config is not supported on Neuron.")

        # Apply the LNC degree first. The engine and its workers start later, so
        # they inherit it before the first compile and before the runtime starts.
        cls._apply_logical_nc_config(vllm_config)
        cls._apply_gpsimd_kernel_libs_default(vllm_config)

        from vllm_neuron.vllm.model_runner_v2_policy import (
            cache_neuron_model_runner_decision,
            patch_engine_core_for_neuron,
        )

        # The runner policy reads gk_decode, so resolve it before the decision.
        cls._resolve_gk_decode(vllm_config)
        # --kv-offloading-size becomes a KV transfer config here, before the
        # decision. So the decision and the later runner validation see the same
        # config as for --kv-transfer-config.
        cls._resolve_neuron_kv_offloading_size(vllm_config)
        # Resolve once on the server while the config still contains its full
        # parallelism state. Config copies then carry this bool to child processes.
        use_v2_runner = cache_neuron_model_runner_decision(vllm_config)
        cls._reject_prompt_logprobs = bool(
            use_v2_runner and vllm_config.speculative_config is not None
        )
        # Same default as the runner's NeuronConfig: a neuron_config value
        # wins, otherwise the vLLM max_logprobs applies.
        neuron_cfg = vllm_config.additional_config.get("neuron_config") or {}
        neuron_max_logprobs = neuron_cfg.get(
            "max_logprobs", getattr(vllm_config.model_config, "max_logprobs", 0)
        )
        cls._reject_logprobs = bool(use_v2_runner and neuron_max_logprobs == 0)
        # Same rule as NeuronConfig: only an explicit None disables on-device
        # sampling and selects the CPU sampler.
        cpu_sampler = (
            "on_device_sampling_config" in neuron_cfg
            and neuron_cfg["on_device_sampling_config"] is None
        )
        cls._reject_sampled_seed = not cpu_sampler
        # CPU mode keeps the sampling tensors on the CPU, where the sampler works.
        cls._reject_v1_cpu_sampled = (
            cpu_sampler and not use_v2_runner and not envs.VLLM_NEURON_CPU_MODE
        )
        # EngineCore uses spawn and does not inherit class patches; its wrapper
        # reinstalls the getter before upstream can normalize DP state.
        patch_engine_core_for_neuron()

        # EPD patch for VE SHM receive, no-op for non-EPD setups
        from vllm_neuron.vllm.patches.epd_shm_patch import apply_epd_shm_patch

        apply_epd_shm_patch()

        # Patches for bidirectional KV transfer and streaming KV (DI features).

        cls._patch_termination_timeouts()

        cache_config = vllm_config.cache_config
        if (
            cache_config is not None
            and envs.get_kv_headroom_env() is not None
            and cache_config.gpu_memory_utilization != 1.0
        ):
            logger.info(
                "Neuron uses a KV cache headroom budget. "
                "gpu_memory_utilization is set to 1.0."
            )
            cache_config.gpu_memory_utilization = 1.0

        model_config = vllm_config.model_config
        if model_config is None:
            return

        # Frontend multimodal patchify runs under vLLM's
        # set_default_torch_num_threads(), which pins torch to OMP_NUM_THREADS or
        # 1 when unset -- so patchify runs single-threaded by default. Default OMP
        # to a small count so it parallelizes. Workers inherit this and reset to 1
        # in NeuronWorker.init_device; setdefault lets an operator value win.
        if model_config.multimodal_config is not None:
            os.environ.setdefault("OMP_NUM_THREADS", str(min(8, os.cpu_count() or 1)))

        # ModelConfig resolves mm_device_do_normalize from the upstream model class,
        # because the Neuron classes register only in the worker. When it is on, the
        # processor skips rescale and normalize and leaves both to the model's vision
        # tower. Neuron vision encoders take normalized pixels, so the processor must
        # keep doing both.
        mm_config = model_config.multimodal_config
        if mm_config is not None and mm_config.mm_device_do_normalize:
            logger.info(
                "Neuron encoders take host-normalized pixels; "
                "setting mm_device_do_normalize=False."
            )
            mm_config.mm_device_do_normalize = False

        # Rename each deprecated encoder option before any code reads it.
        cls._migrate_deprecated_encoder_config(vllm_config)

        architectures = getattr(model_config.hf_config, "architectures", None) or []

        # Qwen3-ASR runs the Whisper mel/fbank extractor (torch.stft, OpenMP)
        # during multimodal encoder-budget profiling in scheduler init. Under
        # the default fork start method, the threaded STFT deadlocks in the
        # forked EngineCore. Force spawn so this profiling runs in a clean
        # process. Scope this to Qwen3-ASR; other models keep fork.
        if "Qwen3ASRForConditionalGeneration" in architectures:
            os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        # vLLM-Neuron owns the decode-only weight decision; the customer does not
        # set decode_only_weights. A model reads it to skip its prefill-only
        # weight copies. The gate matches the prefill-warmup gate in
        # NeuronWorker.compile_or_warm_up_model: a kv_consumer pool traces no
        # prefill graph, so its prefill weights are unreachable HBM. A kv_both
        # pool serves prefill too, so it keeps them.
        kv_cfg = vllm_config.kv_transfer_config
        # kv_role == "kv_consumer" is the same test as
        # `is_kv_consumer and not is_kv_producer`, because kv_both sets both.
        decode_only = bool(kv_cfg is not None and kv_cfg.kv_role == "kv_consumer")
        neuron_config = vllm_config.additional_config.setdefault("neuron_config", {})
        neuron_config["decode_only_weights"] = decode_only

        if cls._is_qwen3_5(vllm_config):
            cls._apply_qwen3_5_defaults(vllm_config, neuron_config)

        enable_structured_outputs = neuron_config.get(
            "enable_structured_outputs", False
        )
        if not isinstance(enable_structured_outputs, bool):
            raise ValueError(
                "enable_structured_outputs must be a boolean, "
                f"got {enable_structured_outputs}"
            )
        cls._enable_structured_outputs = enable_structured_outputs
        # vLLM resolves the default of async_scheduling before it calls this method.
        so_async = enable_structured_outputs and bool(
            vllm_config.scheduler_config.async_scheduling
        )
        split_sampling = so_async and use_v2_runner
        cls._reject_structured_outputs_async = so_async and not use_v2_runner
        if cls._reject_structured_outputs_async:
            logger.warning(
                "This server runs Model Runner V1 with asynchronous scheduling, so it "
                "rejects every structured-output request, including constrained tool "
                "calls. To serve them, start the server with --no-async-scheduling. "
                "If VLLM_USE_V2_MODEL_RUNNER=0 selects Model Runner V1, unset the "
                "variable instead."
            )
        cls._configure_nki_sampling(vllm_config, neuron_config)

        if (
            split_sampling
            and not envs.VLLM_NEURON_CPU_MODE
            and not envs.is_native_backend()
        ):
            raise ValueError(
                "Structured outputs with async scheduling need split sampling, which "
                "runs only on the native route. Unset VLLM_NEURON_BACKEND, or start "
                "the server with --no-async-scheduling."
            )
        # _resolve_gk_decode sets gk_decode to true also when it selects the
        # giga-kernel automatically. So this check also catches an automatic
        # selection, and the error names gk_decode also for a user who did not set it.
        if split_sampling and neuron_config.get("gk_decode") is True:
            raise ValueError(
                "Structured outputs with async scheduling need split sampling, but "
                "the GPT-OSS decode giga-kernel (gk_decode) does not support split "
                "sampling. Start this server with --no-async-scheduling to keep the "
                "giga-kernel. Or set neuron_config.gk_decode to false to keep async "
                "scheduling with the per-layer decode."
            )
        # With more than 2 batches in flight, the grammar bitmask misses the newest
        # token under async scheduling.
        if split_sampling and vllm_config.max_concurrent_batches > 2:
            raise ValueError(
                "Structured outputs with async scheduling need a batch queue depth "
                f"of 2, but it is {vllm_config.max_concurrent_batches}. Unset "
                "VLLM_NEURON_BATCH_QUEUE_DEPTH, or start the server with "
                "--no-async-scheduling."
            )
        # JF decoding was initially built for xgrammar only. vLLM-Neuron also
        # supports llguidance, but it is not yet compatible with JF decoding.
        if neuron_config.get("max_jump_forward_tokens", 0) > 0:
            # guard for none for SO
            so_config = vllm_config.structured_outputs_config
            backend = so_config.backend if so_config is not None else None
            if backend != "xgrammar":
                raise ValueError(
                    "max_jump_forward_tokens > 0 requires the xgrammar structured "
                    "outputs backend, but the configured backend is "
                    f"'{backend}'. Set structured_outputs_config.backend to "
                    "'xgrammar' or disable jump-forward decoding."
                )

        # Jump-forward and speculative decoding are mutually exclusive. Resolve the
        # conflict here, on the shared neuron_config dict, before the engine-core and
        # worker processes each build their own NeuronConfig from it -- so both the
        # scheduler and the model runner observe max_jump_forward_tokens=0 and the
        # worker skips warming the (now unused) JF NEFF.
        if (
            neuron_config.get("max_jump_forward_tokens", 0) > 0
            and vllm_config.speculative_config is not None
        ):
            logger.warning(
                "max_jump_forward_tokens > 0 and speculative decoding are both "
                "configured, despite being mutually exclusive. "
                "Defaulting to spec-decoding only."
            )
            neuron_config["max_jump_forward_tokens"] = 0
        cls._validate_jump_forward_dp(vllm_config)

        # Component DP on dense models needs the MoE/DP engine path to
        # preserve data_parallel_size across engine core subprocesses.
        if cls._has_neuron_component_dp(vllm_config):
            cls._validate_component_dp_config(vllm_config)
        cls._maybe_enable_moe_for_component_dp(vllm_config)

        # The DCP check reads the connector the redirect leaves, so that
        # --kv-offloading-size (a connector by then) is checked too. The KV-events
        # check needs the redirect too: _offloading_extra_configs matches only the
        # NeuronOffloadingConnector name that the redirect sets.
        cls._auto_set_neuron_connector_module_path(vllm_config)
        cls._validate_dcp_config(vllm_config)
        cls._validate_hybrid_state_kv_transfer(vllm_config)
        # The KV cache manager publishes a KV event only for a block that prefix
        # caching stores. Without prefix caching, a KV-aware router gets an empty
        # index and no error. A CPU offloading connector publishes its own events,
        # and an encoder-only instance has no KV cache. The check skips both cases.
        kv_events_config = vllm_config.kv_events_config
        if (
            kv_events_config is not None
            and kv_events_config.enable_kv_cache_events
            and not vllm_config.cache_config.enable_prefix_caching
            and not vllm_config.is_mm_encoder_only
            and not cls._offloading_extra_configs(vllm_config.kv_transfer_config)
        ):
            raise ValueError(
                "KV cache events need prefix caching, but prefix caching is off. "
                "The server publishes no KV event without prefix caching. Enable "
                "prefix caching (--enable-prefix-caching), or set "
                "enable_kv_cache_events to false in --kv-events-config."
            )
        cls._auto_set_neuron_ec_connector_module_path(vllm_config)
        cls._validate_quantization_config(vllm_config)

        parallel_config = vllm_config.parallel_config
        # TODO: Implement a CPU fallback based on the value from DeviceConfig
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = (
                "vllm_neuron.vllm.worker.neuron_worker.NeuronWorker"
            )
            # block_size is set in `update_block_size_for_backend`.
            # TODO: Move all Neuron specific config overrides into a separate function
            # TODO: Can vLLM to vLLM Neuron config mapping be done here after the overrides are applied?

        allowed_backends = ("mp", "uni")
        if parallel_config.distributed_executor_backend not in allowed_backends:
            # multi-process executor is now the default executor in vLLM. But want
            # to explicitly set it here for clarity
            parallel_config.distributed_executor_backend = "mp"

        logger.warning(
            f"Neuron Platform only supports the following distributed executor backends: {allowed_backends}, using {parallel_config.distributed_executor_backend}"
        )

        # Set custom scheduler for Neuron platform
        scheduler_config = vllm_config.scheduler_config

        if scheduler_config.enable_chunked_prefill:
            logger.warning(
                "Chunked prefill is enabled on Neuron platform. Currently Neuron only supports"
                " chunking prefills with batch size of 1. Mixing prefill and decode in the same"
                " batch is not supported"
            )

        # Note: we do NOT set disable_chunked_mm_input=True here because
        # upstream vLLM enforces max_tokens_per_mm_item <= max_num_batched_tokens
        # when that flag is set — which fails for models like Qwen3-VL where a
        # single image can theoretically produce more tokens than our
        # max_num_batched_tokens. The encoder budget cap in NeuronScheduler
        # already prevents overflow without needing this flag.

        non_vision_encoder = vllm_config.additional_config.get("encoder_neuron_config")
        if cls._runs_vision_encoder(model_config):
            cls._resolve_vision_auto_config(vllm_config, model_config)
        elif not hasattr(model_config.hf_config, "vision_config") and (
            non_vision_encoder or {}
        ).get("encoder_graph_shapes"):
            cls._resolve_block_graph_shapes(non_vision_encoder)

        # Compute the per-item embed limit for request validation.
        # get_max_encoder_embed_budget converts the buckets to embed-token space.
        # Vision buckets are raw pre-merge tokens. Audio buckets are block
        # counts. The model applies the correct conversion for each modality,
        # so it replaces the vision-only max_bucket / merge_factor formula.
        encoder_config_dict = vllm_config.additional_config.get("encoder_neuron_config")
        # Reset first: a process can build engines with different configs, and
        # _resolve_prefill_step_mm_limit reads this value.
        cls._max_embeds_per_image = None
        if encoder_config_dict:
            buckets = encoder_config_dict.get(
                "num_encoder_input_buckets"
            ) or encoder_config_dict.get("encoder_graph_shapes")
            if buckets:
                from vllm_neuron.model.neuron_config import EncoderNeuronConfig
                from vllm_neuron.utils.mm_utils import get_max_encoder_embed_budget

                encoder_cfg = EncoderNeuronConfig.from_dict(encoder_config_dict)
                cls._max_embeds_per_image = get_max_encoder_embed_budget(
                    model_config.hf_config, encoder_cfg
                )

        cls._encoder_cache_block_size = cls._resolve_encoder_cache_block_size(
            model_config.hf_config, encoder_config_dict
        )
        # A PD pool runs no encoder step. The VE pool checks the frames with its
        # own vision DP degree, which can be larger than the DP of the PD pool.
        cls._vision_packing = (
            None
            if vllm_config.additional_config.get("mm_language_model_only")
            else cls._resolve_vision_packing(
                model_config.hf_config,
                encoder_config_dict,
                vllm_config.parallel_config.world_size,
            )
        )
        cls._vision_merge_factor = None
        # A PD pool gets video placeholders without the is_embed mask, so it
        # counts the embeds of a video from its grid, with the merge factor.
        if (
            cls._encoder_cache_block_size is not None
            or cls._vision_packing is not None
            or hasattr(model_config.hf_config, "vision_config")
        ):
            from vllm_neuron.utils.mm_utils import get_vision_token_merge_factor

            cls._vision_merge_factor = get_vision_token_merge_factor(
                model_config.hf_config
            )

        cls._resolve_video_shard_encoder_cache_size(vllm_config, scheduler_config)

        cls._resolve_encoder_cache_size(vllm_config, model_config, scheduler_config)

        cls._prefill_step_mm_limit = cls._resolve_prefill_step_mm_limit(
            vllm_config, model_config, scheduler_config
        )

        if envs.VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_ENABLE:
            # Capture copies a forward's inputs to host via a standalone op run
            # just before a plain execute. Under async scheduling the input
            # buffers may still hold, or be overwritten by, another in-flight
            # forward, so the op could serialize the wrong tensors — require
            # synchronous scheduling.
            if scheduler_config.async_scheduling:
                raise ValueError(
                    "Snapshot capture (VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_ENABLE) is "
                    "incompatible with async scheduling. Disable async "
                    "scheduling (async_scheduling=False or "
                    "--no-async-scheduling) to capture snapshots."
                )
            # Resolve (and cache) the snapshot config now so a malformed
            # selection or FORMAT fails at startup, not on the first forward.
            from vllm_neuron.snapshot.config import get_snapshot_config

            get_snapshot_config()

        # Override the default vLLM scheduler with our custom Neuron scheduler
        # We need to override even if it's already set to the default scheduler
        if scheduler_config.scheduler_cls is None or scheduler_config.scheduler_cls in (
            "vllm.v1.core.sched.scheduler.Scheduler",
            "vllm.v1.core.sched.async_scheduler.AsyncScheduler",
        ):
            if scheduler_config.async_scheduling:
                scheduler_config.scheduler_cls = (
                    "vllm_neuron.vllm.core.scheduler.NeuronAsyncScheduler"
                )
            else:
                scheduler_config.scheduler_cls = (
                    "vllm_neuron.vllm.core.scheduler.NeuronScheduler"
                )
        else:
            logger.warning(
                "scheduler_cls already set to non-default: %s, "
                "NOT overriding with custom Neuron scheduler",
                scheduler_config.scheduler_cls,
            )
        # Last: the mode reads the scheduling, executor and parallel settings above.
        cls._resolve_neuron_offload_xfer_mode(vllm_config)

    @classmethod
    def _resolve_encoder_cache_block_size(
        cls, hf_config, encoder_config_dict: dict | None
    ) -> int | None:
        """Return the encoder-cache block size for request validation.

        Return a value only for a model that sets its own cache layout
        (``SupportsEncoderCacheLayout``) and a block size above 1. A block size
        of 1 divides every image, frame and audio clip.

        Args:
            hf_config: HuggingFace PretrainedConfig for the model.
            encoder_config_dict: The ``encoder_neuron_config`` dict, or None.

        Returns:
            The embed tokens per cache block, or None to skip the check.
        """
        if not encoder_config_dict:
            return None

        from vllm_neuron.model.neuron_config import EncoderNeuronConfig
        from vllm_neuron.utils.mm_utils import get_encoder_cache_layout_model

        model_cls = get_encoder_cache_layout_model(hf_config)
        if model_cls is None:
            return None
        block_size = model_cls.get_encoder_cache_block_size(
            hf_config, EncoderNeuronConfig.from_dict(encoder_config_dict)
        )
        return block_size if block_size > 1 else None

    @classmethod
    def _resolve_vision_packing(
        cls, hf_config, encoder_config_dict: dict | None, world_size: int
    ) -> VisionPacking | None:
        """Return the vision packing config for request validation, or None.

        Return a value only for a vision model that sets its own cache layout
        (``SupportsEncoderCacheLayout``) and has encoder buckets. This model
        packs whole frames into attention blocks.

        Args:
            hf_config: HuggingFace PretrainedConfig for the model.
            encoder_config_dict: The ``encoder_neuron_config`` dict, or None.
            world_size: Ranks of the engine. The vision DP degree comes from it,
                as in the model runner.

        Returns:
            The packing config, or None to skip the check.
        """
        if not encoder_config_dict or not hasattr(hf_config, "vision_config"):
            return None
        if not (
            encoder_config_dict.get("num_encoder_input_buckets")
            or encoder_config_dict.get("encoder_graph_shapes")
        ):
            return None

        from vllm_neuron.model.neuron_config import EncoderNeuronConfig
        from vllm_neuron.utils.mm_utils import (
            get_encoder_cache_layout_model,
            get_vision_token_merge_factor,
        )

        if get_encoder_cache_layout_model(hf_config) is None:
            return None
        encoder_cfg = EncoderNeuronConfig.from_dict(encoder_config_dict)
        _, dp_size = encoder_cfg.resolve_tp_dp(world_size)
        encoder_cfg.check_graph_shapes_dp()
        block_sizes = tuple(encoder_cfg.get_attention_block_sizes())
        size_max_buckets: tuple[int, ...] = ()
        if encoder_cfg.encoder_graph_shapes is not None:
            by_size = encoder_cfg.get_buckets_by_block_size()
            size_max_buckets = tuple(max(by_size[size]) for size in block_sizes)
        return VisionPacking(
            block_sizes=block_sizes,
            max_bucket=max(encoder_cfg.num_encoder_input_buckets),
            merge_factor=get_vision_token_merge_factor(hf_config),
            dp_size=dp_size,
            size_max_buckets=size_max_buckets,
        )

    @staticmethod
    def _frame_embed_counts(mm_pos) -> list[int]:
        """Return the merged-token count of each frame in one placeholder.

        An image is one run of embed tokens. In a video, timestamp text tokens
        separate the frames, so each contiguous run in ``is_embed`` is one frame.

        Example:
            >>> import torch
            >>> from vllm.multimodal.inputs import PlaceholderRange
            >>> mask = torch.tensor([False, True, True, False, True, True])
            >>> NeuronPlatform._frame_embed_counts(
            ...     PlaceholderRange(offset=0, length=6, is_embed=mask))
            [2, 2]
        """
        if mm_pos.is_embed is None:
            return [mm_pos.length]
        mask = torch.as_tensor(mm_pos.is_embed, dtype=torch.int8).flatten()
        edges = torch.diff(mask, prepend=mask.new_zeros(1), append=mask.new_zeros(1))
        starts = (edges == 1).nonzero().flatten()
        ends = (edges == -1).nonzero().flatten()
        return (ends - starts).tolist()

    @classmethod
    def _frame_merged_counts(
        cls, modality: str, mm_pos, kwargs_item
    ) -> list[int] | None:
        """Return the merged-token count of each frame of one image or video.

        Use the item grid (``<modality>_grid_thw``, in raw patches) when the
        request carries it: ``T`` frames of ``H * W / merge_factor`` tokens. An
        EPD encoder engine gets placeholders without an ``is_embed`` mask, so
        the grid is the only per-frame source there. Without a grid, use the
        ``is_embed`` runs. An image without either is one frame.

        Returns:
            The per-frame counts, or None if a video carries neither a grid nor
            an ``is_embed`` mask. The caller then skips the video.
        """
        merge_factor = cls._vision_merge_factor
        grid = None
        if kwargs_item is not None and merge_factor:
            elem = kwargs_item.get(f"{modality}_grid_thw")
            grid = getattr(elem, "data", elem)
        if grid is not None:
            t, h, w = (int(v) for v in torch.as_tensor(grid).reshape(-1)[:3])
            return [h * w // merge_factor] * t
        if mm_pos.is_embed is not None or modality == "image":
            return cls._frame_embed_counts(mm_pos)
        return None

    @classmethod
    def _configure_nki_sampling(cls, vllm_config, neuron_config: dict) -> None:
        """Validate the server config for stochastic_sampling_backend="nki".

        The NKI sampler is opt-in. With the default "cpu" backend this only
        resets the class state, so every other configuration keeps its sampler.

        Example:
            >>> NeuronPlatform._configure_nki_sampling(cfg, {"stochastic_sampling_backend": "nki"})  # doctest: +SKIP
        """
        backend = neuron_config.get("stochastic_sampling_backend", "cpu")
        if backend not in ("cpu", "nki"):
            raise ValueError(
                f"stochastic_sampling_backend must be 'cpu' or 'nki', got {backend!r}"
            )
        model_config = vllm_config.model_config
        cls._nki_sampling = backend == "nki"
        cls._sampling_logprobs_mode = getattr(
            model_config, "logprobs_mode", "raw_logprobs"
        )
        separate = neuron_config.get("on_device_sampling_config", {}) is None
        cls._nki_in_graph = cls._nki_sampling and not separate
        if not cls._nki_sampling:
            return
        # The NKI sampler draws each row from its own seeded stream and runs on
        # the device in both variants. So it serves a per-request seed and the
        # sampled requests that the on-device and CPU samplers reject.
        cls._reject_sampled_seed = False
        cls._reject_v1_cpu_sampled = False
        if vllm_config.speculative_config is not None:
            raise ValueError("NKI sampling does not support speculative decoding")
        if separate and vllm_config.scheduler_config.async_scheduling:
            raise ValueError(
                "The separate NKI sampler (on_device_sampling_config=null) "
                "requires async scheduling to be off. Keep "
                "on_device_sampling_config set to run NKI sampling in the model "
                "graph with async scheduling."
            )
        if getattr(model_config, "logits_processors", None):
            raise ValueError("NKI sampling does not support custom logits processors")
        if cls._sampling_logprobs_mode not in ("raw_logprobs", "processed_logprobs"):
            raise ValueError(
                "NKI sampling returns raw_logprobs or processed_logprobs, got "
                f"logprobs_mode={cls._sampling_logprobs_mode!r}"
            )
        if neuron_config.get("max_jump_forward_tokens", 0) > 0 or neuron_config.get(
            "enable_structured_outputs", False
        ):
            raise ValueError(
                "NKI sampling does not support structured outputs or jump-forward "
                "decoding"
            )
        logger.info(
            "NKI full-vocabulary sampling: %s graph, %s",
            "in the model" if cls._nki_in_graph else "a separate",
            cls._sampling_logprobs_mode,
        )

    @classmethod
    def _validate_nki_request(cls, params) -> None:
        """Reject a request the NKI sampler cannot serve exactly.

        Example:
            >>> NeuronPlatform._validate_nki_request(SamplingParams(logprobs=0))  # doctest: +SKIP
        """
        from vllm_neuron.vllm.sample.nki_sampler import (
            NKISamplingRequestError,
            validate_nki_sampling_params,
        )

        validate_nki_sampling_params(params, cls._sampling_logprobs_mode)
        if not cls._nki_in_graph:
            return
        # The in-graph kernel samples the full vocabulary. The separate sampler
        # sends a filtered batch to the vLLM CPU sampler instead.
        top_k = getattr(params, "top_k", 0)
        top_p = getattr(params, "top_p", 1.0)
        if (top_k is not None and top_k > 0) or (top_p is not None and top_p < 1.0):
            raise NKISamplingRequestError(
                "In-graph NKI sampling samples the full vocabulary and does not "
                f"support top_k/top_p (got top_k={top_k}, top_p={top_p}). Send "
                "top_k=-1 and top_p=1.0; a request that omits them gets the "
                "checkpoint's generation_config.json values unless the server runs "
                "with --generation-config vllm. To filter on the CPU, serve with "
                "on_device_sampling_config=null and async scheduling off."
            )

    @classmethod
    def validate_request(
        cls,
        processed_inputs: "EngineInput",
        params: "SamplingParams | PoolingParams",
    ) -> None:
        """Reject requests unsupported by the current Neuron server config.

        Called per-request before scheduling. Raises ValueError before model
        execution so SO-off servers do not enter the SO mask path.
        """
        if (
            not cls._enable_structured_outputs
            and getattr(params, "structured_outputs", None) is not None
        ):
            raise ValueError(SO_DISABLED_MESSAGE)

        if (
            cls._reject_structured_outputs_async
            and getattr(params, "structured_outputs", None) is not None
        ):
            raise ValueError(SO_ASYNC_MESSAGE)

        if (
            cls._reject_prompt_logprobs
            and getattr(params, "prompt_logprobs", None) is not None
        ):
            raise ValueError(
                "Speculative decoding on the V2 model runner does not return "
                "prompt logprobs. Remove prompt_logprobs from the request."
            )

        if cls._reject_logprobs and getattr(params, "logprobs", None) is not None:
            raise ValueError(
                "This server runs the V2 model runner with max_logprobs=0, so "
                "it returns no logprobs. Remove logprobs from the request, or "
                "start the server with a nonzero max_logprobs."
            )

        # A greedy request keeps its seed: lm_eval sends seed=1234 with
        # temperature 0, and the seed does not change a greedy result.
        from vllm.exceptions import VLLMValidationError
        from vllm.sampling_params import SamplingParams, SamplingType

        if (
            cls._reject_sampled_seed
            and getattr(params, "sampling_type", None) == SamplingType.RANDOM_SEED
        ):
            # AsyncLLM.generate turns a plain ValueError into a 500. A
            # VLLMValidationError reaches the client as a 400.
            raise VLLMValidationError(
                "The Neuron on-device sampler does not support a per-request "
                "seed for random sampling. Remove seed from the request, or "
                "set temperature to 0.",
                parameter="seed",
                value=params.seed,
            )

        if (
            cls._reject_v1_cpu_sampled
            and isinstance(params, SamplingParams)
            and (
                params.sampling_type != SamplingType.GREEDY
                or params.repetition_penalty != 1.0
                or params.presence_penalty != 0.0
                or params.frequency_penalty != 0.0
                or params.allowed_token_ids
            )
        ):
            raise VLLMValidationError(
                "The CPU sampler of the V1 model runner supports only greedy "
                "requests without penalties or allowed_token_ids. Set "
                "temperature to 0 and remove these options, or remove the null "
                "on_device_sampling_config to use on-device sampling."
            )

        if cls._nki_sampling and hasattr(params, "temperature"):
            cls._validate_nki_request(params)

        if (
            cls._max_embeds_per_image is None
            and cls._encoder_cache_block_size is None
            and cls._vision_packing is None
            and cls._prefill_step_mm_limit is None
        ):
            return

        mm_placeholders = processed_inputs.get("mm_placeholders")
        if not mm_placeholders:
            return

        mm_kwargs = processed_inputs.get("mm_kwargs") or {}
        vision_items: list[tuple[int, str, list[int]]] = []
        for modality, positions in mm_placeholders.items():
            kwargs_items = list(mm_kwargs.get(modality) or [])
            for index, mm_pos in enumerate(positions):
                frames = None
                if modality in ("image", "video"):
                    kwargs_item = (
                        kwargs_items[index] if index < len(kwargs_items) else None
                    )
                    frames = cls._frame_merged_counts(modality, mm_pos, kwargs_item)
                    if frames is not None:
                        cls._validate_encoder_cache_layout(modality, frames)
                        vision_items.append((mm_pos.offset, modality, frames))
                elif modality == "audio":
                    # One audio clip is one run of embed tokens.
                    cls._validate_encoder_cache_layout(
                        modality, [mm_pos.get_num_embeds()]
                    )
                if cls._max_embeds_per_image is None:
                    continue
                # Use get_num_embeds(), not length: a video placeholder span
                # interleaves timestamp TEXT tokens with the vision embeds
                # (is_embed mask), so length overcounts what the vision
                # encoder actually produces. For images they are equal. An EPD
                # engine gets video placeholders without the mask, so count
                # the embeds of the video grid there. An image placeholder has
                # no text tokens, so its length stays the count.
                num_embeds = mm_pos.get_num_embeds()
                if modality == "video" and mm_pos.is_embed is None and frames:
                    num_embeds = sum(frames)
                if num_embeds > cls._max_embeds_per_image:
                    raise ValueError(
                        f"One {modality} item in this request produces "
                        f"{num_embeds} embedding tokens. This value is more "
                        f"than the maximum that the compiled encoder "
                        f"supports ({cls._max_embeds_per_image}). Send a "
                        f"smaller {modality} item, or add a larger graph to "
                        f"encoder_graph_shapes in encoder_neuron_config. For "
                        f"an image, you can also set max_pixels in "
                        f"mm_processor_kwargs."
                    )

        cls._validate_vision_bucket_fit(vision_items)
        # After the per-item checks, so that an item that is too large alone
        # gets the error that names its bucket.
        cls._validate_prefill_step_mm_limit(mm_placeholders)

    @classmethod
    def _validate_prefill_step_mm_limit(cls, mm_placeholders) -> None:
        """Reject a request that needs two prefill steps when segmented prefill is off.

        See ``_resolve_prefill_step_mm_limit``. With segmented prefill off, the
        token budget holds the whole prompt, so only the multimodal items can
        split the prefill into two steps.

        Raises:
            ValueError: If the items of the request need more encoder embeds
                than one prefill step takes.
        """
        limit = cls._prefill_step_mm_limit
        if limit is None:
            return
        total = sum(
            mm_pos.get_num_embeds()
            for positions in mm_placeholders.values()
            for mm_pos in positions
        )
        if total > limit:
            raise ValueError(
                f"The multimodal items in this request need {total} encoder "
                f"embeds, but one prefill step takes {limit}. Segmented prefill "
                f"is off, so a second prefill step cannot attend to the earlier "
                f"tokens. Send fewer or smaller items. "
                f"{_SEGMENTED_PREFILL_HINT}"
            )

    @classmethod
    def _validate_vision_bucket_fit(
        cls, vision_items: list[tuple[int, str, list[int]]]
    ) -> None:
        """Reject a request that has an image or video no encoder bucket can hold.

        The vision encoder packs whole frames into attention blocks with FFD.
        Frames that do not tile a block leave unused space, so the packing can
        need more blocks than the token count shows, and more than the largest
        bucket holds. The model step would then stop the engine.

        The model encodes the items of one step in more than one run when they
        do not fit one bucket together (``split_items_for_bucket``). An item
        never splits across runs, so each item alone must fit the largest
        bucket. A long video that the processor splits into shards gives one
        item for each shard, and each shard fits by construction.

        Args:
            vision_items: ``(placeholder offset, modality, merged tokens per
                frame)`` for each image and video of the request.

        Raises:
            ValueError: If a frame exceeds the largest attention block, or
                the frames of one item need more blocks than the largest
                bucket holds, at each block size that the item can use.
        """
        packing = cls._vision_packing
        if packing is None:
            return
        from vllm_neuron.model.neuron_config import compiled_block_count

        block_sizes, max_bucket = packing.block_sizes, packing.max_bucket
        merge_factor, dp_size = packing.merge_factor, packing.dp_size

        item_frames: list[list[int]] = []
        for _, modality, merged_frames in sorted(vision_items, key=lambda i: i[0]):
            frames = [n * merge_factor for n in merged_frames]
            for frame_tokens in frames:
                if frame_tokens > block_sizes[-1]:
                    raise ValueError(
                        f"One {modality} frame in this request has {frame_tokens} "
                        f"vision tokens, which is more than the largest encoder "
                        f"attention block size ({block_sizes[-1]}). Send a "
                        f"smaller {modality}, or add a graph with a larger block "
                        f"to encoder_graph_shapes in encoder_neuron_config."
                    )
            item_frames.append(frames)

        for frames in item_frames:
            # The encoder run uses the smallest block size that holds the
            # largest frame, or a larger size (pack_vision_run). An item
            # without frames uses the smallest size.
            sizes = [size for size in block_sizes if size >= max(frames, default=0)]
            # First fit leaves at most one block half full or less, so it uses
            # fewer than 2 * tokens / block_size + 1 blocks. Skip FFD when that
            # bound fits.
            max_blocks = compiled_block_count(
                packing.max_bucket_for(sizes[0]), sizes[0], dp_size
            )
            if 2 * sum(frames) / sizes[0] + 1 > max_blocks:
                cls._check_run_fits_bucket(
                    frames,
                    sizes,
                    [packing.max_bucket_for(size) for size in sizes],
                    dp_size,
                )

    @staticmethod
    def _check_run_fits_bucket(
        run: list[int],
        block_sizes: list[int],
        max_buckets: list[int],
        dp_size: int,
    ) -> None:
        """Raise a request error if FFD cannot fit ``run`` in the largest bucket.

        The run fits when, at one of ``block_sizes``, the compiled graph of the
        largest bucket of that size (``max_buckets``, in the same order) has
        the blocks that FFD uses. The error reports the first size.
        """
        from vllm_neuron.model.neuron_config import compiled_block_count
        from vllm_neuron.utils.ffd_packing import ffd_pack_images

        first_failure: tuple[int, int, int, int] | None = None
        for block_size, bucket in zip(block_sizes, max_buckets):
            packed = ffd_pack_images(run, block_size, len(run))
            used_blocks = sum(1 for items in packed.bins if items)
            graph_blocks = compiled_block_count(bucket, block_size, dp_size)
            if used_blocks <= graph_blocks:
                return
            first_failure = first_failure or (
                used_blocks,
                block_size,
                bucket,
                graph_blocks,
            )
        used_blocks, block_size, bucket, graph_blocks = first_failure
        raise ValueError(
            f"The frames of one image or video in this request need "
            f"{used_blocks} encoder attention blocks of {block_size} tokens. "
            f"The largest encoder bucket ({bucket}) holds {graph_blocks}. "
            f"Send a smaller image or fewer video frames, or add a graph "
            f"with more blocks to encoder_graph_shapes."
        )

    @classmethod
    def _validate_encoder_cache_layout(
        cls, modality: str, item_tokens: list[int]
    ) -> None:
        """Reject an image, video frame or audio clip that does not fill whole cache blocks.

        The encoder stores each image, video frame and audio clip in its own run
        of fully packed cache blocks. Check here, so that only this request
        fails. The model step checks again before it allocates cache blocks.

        Args:
            modality: ``"image"``, ``"video"`` or ``"audio"``.
            item_tokens: The embed tokens of each frame (image, video) or of the
                clip (audio).

        Raises:
            ValueError: If the token count of one item does not divide the
                encoder-cache block size.
        """
        block_size = cls._encoder_cache_block_size
        if block_size is None:
            return
        for num_tokens in item_tokens:
            if num_tokens % block_size == 0:
                continue
            if modality == "audio":
                raise ValueError(
                    f"One audio clip in this request has {num_tokens} audio "
                    f"tokens, which is not a multiple of encoder_cache_block_size "
                    f"({block_size}). Send audio whose length is a multiple of "
                    f"1 s, or set encoder_cache_block_size in "
                    f"encoder_neuron_config to 1."
                )
            raise ValueError(
                f"One {modality} frame in this request has {num_tokens} "
                f"merged tokens, which is not a multiple of "
                f"encoder_cache_block_size ({block_size}). Resize the "
                f"{modality}, or set encoder_cache_block_size in "
                f"encoder_neuron_config to a value that divides the merged-"
                f"token count of every image and frame. The value 1 always "
                f"works."
            )

    @classmethod
    def _validate_quantization_config(cls, vllm_config) -> None:
        """Validate quantization config. Only KV cache quantization
        (q_scale/k_scale/v_scale) is supported for compressed-tensors, except on
        Neuron CPU-dequant paths (e.g. quantization="mxfp8") where the device
        never sees on-device weight/activation quant."""
        neuron_config = vllm_config.additional_config.get("neuron_config", {})
        if neuron_config.get("quantization") in cls._cpu_dequant_quantizations:
            return
        model_config = vllm_config.model_config
        quant_cfg = getattr(model_config.hf_config, "quantization_config", None)
        if not quant_cfg or quant_cfg.get("quant_method") != "compressed-tensors":
            return
        for group_name, group in quant_cfg.get("config_groups", {}).items():
            if group.get("weights"):
                raise ValueError(
                    f"Neuron only supports compressed-tensors for KV cache "
                    f"quantization (q_scale/k_scale/v_scale). Weight quantization "
                    f"in config_groups['{group_name}'] is not supported."
                )
            if group.get("output_activations"):
                raise ValueError(
                    f"Neuron only supports compressed-tensors for KV cache "
                    f"quantization (q_scale/k_scale/v_scale). Output activation "
                    f"quantization in config_groups['{group_name}'] is not "
                    f"supported."
                )
            targets = group.get("targets", [])
            if group.get("input_activations") and not any(
                "Attention" in t for t in targets
            ):
                raise ValueError(
                    f"Neuron only supports compressed-tensors for KV cache "
                    f"quantization (q_scale/k_scale/v_scale). Input activation "
                    f"quantization on non-attention targets in "
                    f"config_groups['{group_name}'] is not supported."
                )

    @staticmethod
    def _has_neuron_component_dp(vllm_config) -> bool:
        """Check if any Neuron component DP size > 1 in additional_config."""
        neuron_config = vllm_config.additional_config.get("neuron_config", {})
        return (
            neuron_config.get("attention_dp_size", 1) > 1
            or neuron_config.get("embedding_dp_size", 1) > 1
            or neuron_config.get("mlp_dp_size", 1) > 1
            or neuron_config.get("draft_mlp_dp_size", 1) > 1
            or neuron_config.get("lm_head_dp_size", 1) > 1
        )

    @classmethod
    def _maybe_enable_moe_for_component_dp(cls, vllm_config) -> None:
        """Mark model as MoE when component DP needs cross-DP process groups.

        vLLM's run_engine_core only keeps data_parallel_size > 1 for MoE models.
        Component DP creates cross-DP process groups that require all DP workers
        in the same torch distributed world. Setting num_experts=1 causes
        run_engine_core to take the DPEngineCoreProc path.
        """
        if (
            vllm_config.parallel_config.data_parallel_size > 1
            and not vllm_config.model_config.is_moe
            and cls._has_neuron_component_dp(vllm_config)
        ):
            vllm_config.model_config.model_arch_config.num_experts = 1
            logger.info(
                "Component DP enabled — setting num_experts=1 to preserve "
                "data_parallel_size for cross-DP process groups"
            )

    @classmethod
    def _validate_component_dp_config(cls, vllm_config) -> None:
        """Validate component DP (attention/embedding/mlp/lm_head DP) constraints.

        Component DP is decode-only and requires disaggregated inference (DI)
        with data_parallel_size > 1. Single-node non-DI serving is not supported.
        """
        neuron_config = vllm_config.additional_config.get("neuron_config", {})
        dp_configs = {
            "attention_dp_size": neuron_config.get("attention_dp_size", 1),
            "embedding_dp_size": neuron_config.get("embedding_dp_size", 1),
            "mlp_dp_size": neuron_config.get("mlp_dp_size", 1),
            "draft_mlp_dp_size": neuron_config.get("draft_mlp_dp_size", 1),
            "lm_head_dp_size": neuron_config.get("lm_head_dp_size", 1),
        }
        active = {k: v for k, v in dp_configs.items() if v > 1}
        if not active:
            return

        # On a MoE model the experts shard with EP, so mlp_dp_size only
        # duplicates the rows of the static cross-DP-EP dispatch. The all2all-v
        # dispatch is exempt: it keeps the rows sequence parallel and never
        # gathers over the DP group.
        expert_parallel = (
            vllm_config.parallel_config.enable_expert_parallel
            or neuron_config.get("ep_degree", 1) > 1
        )
        all2all = neuron_config.get("all2all_backend") == "neuron"
        if dp_configs["mlp_dp_size"] > 1 and expert_parallel and not all2all:
            raise ValueError(
                f"mlp_dp_size ({dp_configs['mlp_dp_size']}) must be 1 with "
                "expert parallelism and the static cross-DP-EP dispatch. A MoE "
                "model shards its experts with EP, so mlp_dp_size only "
                "duplicates the dispatch rows. Set draft_mlp_dp_size to shard "
                'the Eagle3 draft MLP instead, or set all2all_backend="neuron".'
            )

        kv_config = vllm_config.kv_transfer_config
        if kv_config is None:
            raise ValueError(
                f"Component DP ({active}) requires disaggregated inference "
                f"(--kv-transfer-config). Single-node serving without DI is "
                f"not supported with component DP."
            )

        kv_role = kv_config.kv_role
        if kv_role not in ("kv_consumer", "kv_both"):
            raise ValueError(
                f"Component DP ({active}) is only supported on the decode "
                f"server (kv_role='kv_consumer' or 'kv_both'), got "
                f"kv_role='{kv_role}'. The prefill server should not set "
                f"component DP sizes > 1."
            )

        if vllm_config.parallel_config.data_parallel_size < 2:
            raise ValueError(
                f"Component DP ({active}) requires --data-parallel-size >= 2. "
                f"Component DP shards modules across DP replicas and needs "
                f"multiple DP ranks to function."
            )

    @staticmethod
    def _validate_jump_forward_dp(vllm_config) -> None:
        """Refuse jump-forward decoding when the graphs span data-parallel ranks.

        With expert parallelism or attention, embedding, MLP or LM-head data
        parallelism, and ``data_parallel_size > 1``, every rank of the DP group
        dispatches the same graph. So when one rank has jump-forward tokens,
        every rank runs the jump-forward graph, whose
        ``1 + max_jump_forward_tokens`` token slots per row sit at the end of
        the KV window. Each rank's scheduler accepts its jump-forward tokens
        before the runners agree on the graph, so a rank cannot skip them for
        a peer's request that is within that many tokens of
        ``max_model_len``, and that request loses part of its KV prefix.

        Raises:
            ValueError: If jump-forward decoding is on and the graphs run
                collectives that span DP ranks.
        """
        neuron_config = (vllm_config.additional_config or {}).get("neuron_config", {})
        max_jump_forward_tokens = neuron_config.get("max_jump_forward_tokens", 0)
        if not (
            neuron_config.get("enable_structured_outputs", False)
            and isinstance(max_jump_forward_tokens, int)
            and max_jump_forward_tokens > 0
        ):
            return
        parallel_config = vllm_config.parallel_config
        if parallel_config.data_parallel_size <= 1:
            return
        component_dp = [
            name
            for name in (
                "attention_dp_size",
                "embedding_dp_size",
                "mlp_dp_size",
                "lm_head_dp_size",
            )
            if (neuron_config.get(name) or 1) > 1
        ]
        if not (parallel_config.enable_expert_parallel or component_dp):
            return
        crossing = (
            ["expert parallelism"] if parallel_config.enable_expert_parallel else []
        )
        crossing += component_dp
        raise ValueError(
            "max_jump_forward_tokens > 0 is not supported with "
            f"{' and '.join(crossing)} across data-parallel ranks "
            f"(data_parallel_size={parallel_config.data_parallel_size}): a "
            "request near max_model_len would lose part of its KV prefix when "
            "another rank runs jump-forward decoding. Set max_jump_forward_tokens "
            "to 0, or run with data_parallel_size 1."
        )

    @classmethod
    def _validate_dcp_config(cls, vllm_config) -> None:
        """Validate all constraints for decode_context_parallel_size > 1."""
        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        if dcp_size <= 1:
            return

        tp_size = vllm_config.parallel_config.tensor_parallel_size
        num_kv_heads = vllm_config.model_config.get_total_num_kv_heads()
        num_q_heads = vllm_config.model_config.hf_config.num_attention_heads

        block_size = vllm_config.cache_config.block_size
        long_prefill_token_threshold = (
            vllm_config.scheduler_config.long_prefill_token_threshold
        )
        ownership_stride = dcp_size * block_size
        if (
            long_prefill_token_threshold > 0
            and long_prefill_token_threshold % ownership_stride != 0
        ):
            raise ValueError(
                "DCP requires long_prefill_token_threshold to be divisible by "
                "decode_context_parallel_size * block_size "
                f"({dcp_size} * {block_size} = {ownership_stride}); got "
                f"{long_prefill_token_threshold}."
            )

        # DI is optional: prefill and decode share one layout/semantics, so DCP
        # runs single-node. If a connector IS set (P/D split) it must be Nixl.
        # check_and_update_config runs this after the connector redirect, so the
        # names are the Neuron ones. There --kv-offloading-size has become a
        # NeuronOffloadingConnector, which does not handle the DCP block span.
        kv_config = vllm_config.kv_transfer_config
        if kv_config is not None and kv_config.kv_connector != "NeuronNixlConnector":
            raise ValueError(
                "DCP requires kv_connector='NeuronNixlConnector', got "
                f"{kv_config.kv_connector!r}; CPU KV offloading (--kv-offloading-size "
                "or OffloadingConnector) does not support DCP. "
                'Set "kv_connector": "NeuronNixlConnector" in --kv-transfer-config'
            )

        # Each KV head must be replicated across a complete DCP group, and its
        # GQA query-head group must split evenly across those ranks.
        if tp_size < dcp_size * num_kv_heads:
            raise ValueError(
                "DCP requires tensor_parallel_size >= "
                "decode_context_parallel_size * num_kv_heads "
                f"(tp={tp_size}, dcp={dcp_size}, num_kv_heads={num_kv_heads}; "
                f"need tp >= {dcp_size * num_kv_heads}). KV must be replicated "
                "across the DCP group so each group member shares a KV head."
            )

        gqa_ratio = num_q_heads // num_kv_heads
        if gqa_ratio % dcp_size != 0:
            raise ValueError(
                "DCP requires (num_q_heads // num_kv_heads) % dcp == 0 "
                f"(gqa_ratio={gqa_ratio}, dcp={dcp_size})."
            )

        # DCP groups cannot cover every TP rank unless the sizes divide evenly.
        if tp_size % dcp_size != 0:
            raise ValueError(
                f"DCP requires tp % decode_context_parallel_size == 0 so the replica "
                f"mesh covers every rank (tp={tp_size}, dcp={dcp_size})"
            )

        # Neuron DCP requires the KV-cache interleave granularity to equal the
        # physical block size (the segmented-CP kernel and the slot-mapping
        # ownership math both assume block-granular interleaving). The default is
        # applied in update_block_size_for_backend (which runs in the worker,
        # where block_size is final); here we only reject an explicit, conflicting
        # value. The default sentinel (1) is left alone so the not-yet-defaulted
        # early passes of check_and_update_config don't false-positive — the
        # worker's update_block_size_for_backend replaces it with block_size.
        block_size = vllm_config.cache_config.block_size
        interleave_size = vllm_config.parallel_config.cp_kv_cache_interleave_size
        if (
            interleave_size != _UPSTREAM_DCP_INTERLEAVE_DEFAULT
            and interleave_size != block_size
        ):
            raise ValueError(
                "DCP requires cp_kv_cache_interleave_size to equal the physical "
                f"KV cache block size (interleave={interleave_size}, "
                f"block_size={block_size}). Omit --cp-kv-cache-interleave-size to "
                "default it to block_size, or set it to match --block-size."
            )

        # TEMPORARY: DCP ownership is computed from one active position per request.
        # Lifting this needs that math generalized to a token span, not just this
        # gate deleted (with test_dcp_with_speculative_decoding_rejected).
        if vllm_config.speculative_config is not None:
            raise ValueError(
                "DCP does not support speculative decoding. Disable speculative "
                "decoding or set decode_context_parallel_size=1."
            )

        # NOTE: whether a DCP prefill can consume an FP8 KV cache is model
        # specific (it depends on the attention kernel the model routes to and
        # whether that model wrote a packed layout), so it is NOT validated here
        # in the shared DCP config check. Each model enforces its own rule in its
        # modeling code — e.g. llama3 calls
        # ``_validate_dcp_prefill_kv_cache`` (rejects FP8 unless packed).

        if tp_size > num_q_heads:
            logger.warning(
                "tensor_parallel_size (%d) > num_attention_heads (%d). "
                "Multiple ranks will share the same Q heads, wasting attention "
                "computation FLOPs. This may still be useful to shard the KV "
                "sequence across more DCP ranks for long-context workloads.",
                tp_size,
                num_q_heads,
            )

    _QWEN3_5_ARCHITECTURES = (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
    )
    # The Qwen3.5 serving defaults, from the TP=4 x 16 and TP=8 x 8 measurements on
    # trn2.48xlarge (decode batch [32], prefill chunk 8192 in buckets of 256, 2048,
    # 4096 and 8192, KV segment 8192).
    _QWEN3_5_MAX_NUM_SEQS = 32
    _QWEN3_5_MAX_NUM_BATCHED_TOKENS = 8192
    _QWEN3_5_PREFILL_BUCKETS = (256, 2048, 4096)
    _QWEN3_5_SNAPSHOT_ROWS = 129
    # The smallest default decode context bucket: the measured 16K configuration.
    # Each longer bucket doubles it. A decode step pays for its context bucket, so
    # one bucket at a long max_model_len makes every short request slow.
    _QWEN3_5_DECODE_CTX_FLOOR = 16384

    @classmethod
    def _qwen3_5_decode_ctx_buckets(cls, max_model_len: int) -> list[int]:
        """Return the default decode context buckets for ``max_model_len``.

        The buckets are 16384, 32768, ... below the top, and the top is the largest
        multiple of 128 below ``max_model_len``. The runner adds ``max_model_len``
        itself. Up to 16K this is the single measured bucket.

        Example:
            >>> NeuronPlatform._qwen3_5_decode_ctx_buckets(16384)
            [16256]
            >>> NeuronPlatform._qwen3_5_decode_ctx_buckets(65536)
            [16384, 32768, 65408]
            >>> NeuronPlatform._qwen3_5_decode_ctx_buckets(100)
            []
        """
        top = (max_model_len - 1) // 128 * 128
        if top < 128:
            return []
        buckets = []
        ctx = cls._QWEN3_5_DECODE_CTX_FLOOR
        while ctx < top:
            buckets.append(ctx)
            ctx *= 2
        return buckets + [top]

    @classmethod
    def _is_qwen3_5(cls, vllm_config) -> bool:
        """Return True when the model is a Qwen3.5-family hybrid (Qwen3.6/3.8-27B)."""
        model_config = vllm_config.model_config
        if model_config is None:
            return False
        architectures = getattr(model_config.hf_config, "architectures", None) or []
        return any(a in cls._QWEN3_5_ARCHITECTURES for a in architectures)

    @classmethod
    def _apply_qwen3_5_defaults(cls, vllm_config, neuron_config: dict) -> None:
        """Default the Qwen3.5 serving configuration to the measured one.

        A plain ``vllm serve <model> --tensor-parallel-size 4`` then needs no
        --additional-config. An explicit value always wins: a CLI flag, a
        ``--config`` file value or an `LLM()` kwarg for the batch limits, any
        bucket key for the buckets, and VLLM_NEURON_BACKEND_DELTANET_SNAPSHOT_ROWS
        for the snapshot rows.

        - ``max_num_seqs`` 32 and ``max_num_batched_tokens`` 8192. vLLM's defaults
          (256 sequences, 2048 tokens) would size a 256-row DeltaNet state and a
          256-row decode graph.
        - Buckets, each key that is not set: decode batch ``[max_num_seqs]`` (one
          decode graph per context bucket, so greedy output does not depend on
          the batch size); prefill 256, 2048, 4096 up to
          ``max_num_batched_tokens`` (256 takes the chunk tails); one KV segment
          of ``max_num_batched_tokens``; decode context buckets 16384, 32768, ...
          below the largest multiple of 128 below ``max_model_len``, and that
          multiple (``_qwen3_5_decode_ctx_buckets``).
        - ``deltanet_snapshot_rows``: 129 with prefix caching, which needs 2 or more
          rows for a correct cache hit, and 0 without it.
        - Language model only: the port does not load the vision tower, so the
          multimodal limits are 0 (``--language-model-only``).

        The config passes through this hook more than once, so the first pass
        marks the neuron_config and later passes keep its result.

        Args:
            vllm_config: The vLLM config.
            neuron_config: The shared ``additional_config["neuron_config"]`` dict.
        """
        if neuron_config.get("_qwen3_5_defaults_applied"):
            return
        neuron_config["_qwen3_5_defaults_applied"] = True
        scheduler_config = vllm_config.scheduler_config
        max_model_len = vllm_config.model_config.max_model_len

        if (
            not _explicitly_set("--max-num-seqs", "max_num_seqs")
            and scheduler_config.max_num_seqs > cls._QWEN3_5_MAX_NUM_SEQS
        ):
            scheduler_config.max_num_seqs = cls._QWEN3_5_MAX_NUM_SEQS
        if not _explicitly_set("--max-num-batched-tokens", "max_num_batched_tokens"):
            scheduler_config.max_num_batched_tokens = min(
                cls._QWEN3_5_MAX_NUM_BATCHED_TOKENS, max_model_len
            )

        bucket_keys = (
            "num_seqs_buckets",
            "num_batched_tokens_buckets",
            "kv_segment_size_buckets",
            "decode_context_length_buckets",
        )
        # Fill each key that is not set, so one explicit key keeps the others.
        from vllm_neuron.utils.bucket_utils import get_default_kv_segment_size_buckets

        max_tokens = scheduler_config.max_num_batched_tokens
        neuron_config.setdefault("num_seqs_buckets", [scheduler_config.max_num_seqs])
        neuron_config.setdefault(
            "num_batched_tokens_buckets",
            [b for b in cls._QWEN3_5_PREFILL_BUCKETS if b < max_tokens] + [max_tokens],
        )
        if "kv_segment_size_buckets" not in neuron_config:
            segments = get_default_kv_segment_size_buckets(max_tokens, max_model_len)
            if segments:
                neuron_config["kv_segment_size_buckets"] = segments
        if "decode_context_length_buckets" not in neuron_config:
            ctx_buckets = cls._qwen3_5_decode_ctx_buckets(max_model_len)
            if ctx_buckets:
                neuron_config["decode_context_length_buckets"] = ctx_buckets

        rows = envs.VLLM_NEURON_BACKEND_DELTANET_SNAPSHOT_ROWS
        if rows is None:
            prefix_caching = bool(
                getattr(vllm_config.cache_config, "enable_prefix_caching", False)
            )
            rows = cls._QWEN3_5_SNAPSHOT_ROWS if prefix_caching else 0
        neuron_config["deltanet_snapshot_rows"] = rows

        mm_config = vllm_config.model_config.multimodal_config
        if mm_config is not None and not mm_config.language_model_only:
            mm_config.language_model_only = True
            logger.info(
                "Qwen3.5 serves the language model only: multimodal inputs are off."
            )
        logger.info(
            "Qwen3.5 defaults: max_num_seqs=%d max_num_batched_tokens=%d buckets=%s "
            "deltanet_snapshot_rows=%d",
            scheduler_config.max_num_seqs,
            scheduler_config.max_num_batched_tokens,
            {k: neuron_config.get(k) for k in bucket_keys},
            rows,
        )

    @classmethod
    def _validate_hybrid_state_kv_transfer(cls, vllm_config) -> None:
        """Reject KV transfer for a model with linear attention layers.

        A linear attention (DeltaNet) layer keeps a recurrent state in model buffers,
        outside the paged KV cache, and no connector moves that state. A decode engine
        would then start from an empty state and answer wrongly, with no error.

        Args:
            vllm_config: The vLLM config of this engine.

        Raises:
            ValueError: KV transfer is configured and the model has linear attention
                layers.
        """
        if vllm_config.kv_transfer_config is None:
            return
        # The helper lives beside the state slot pool, which imports nothing from vLLM.
        from vllm_neuron.vllm.worker.deltanet_state_slots import (
            count_linear_attention_layers,
        )

        num_linear = count_linear_attention_layers(vllm_config.model_config)
        if num_linear > 0:
            raise ValueError(
                f"This model has {num_linear} linear attention layers. KV transfer does "
                "not move their recurrent state, so disaggregated serving would give "
                "wrong answers. Serve the model without --kv-transfer-config."
            )

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        return False

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        import torch

        torch.manual_seed(seed)

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm_neuron.parallel.neuron_communicator.NeuronDeviceCommunicator"

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum,
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        logger.info("Using NEURON custom attention backend.")
        return "vllm_neuron.vllm.attention.attn.NeuronAttentionBackend"

    @classmethod
    def get_nixl_supported_devices(cls) -> dict[str, tuple[str, ...]]:
        """
        Returns a mapping from device_type to a tuple of supported
        kv_buffer_device for nixl.
        """
        # "cuda" here means device. Neuron DI uses device-to-device
        # direct transfer.
        return {NeuronPlatform.device_type: {"cuda"}}

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        """
        Whether the platform supports hybrid KV cache with multiple cache groups.

        When True, models with mixed attention types (e.g., full attention and
        sliding window attention) will use separate KV cache groups, enabling
        memory optimization by freeing blocks outside the sliding window.

        Returns:
            True to enable hybrid KV cache support on Neuron.
        """
        return True

    @classmethod
    def device_count(cls) -> int:
        """
        Gets the visible device count. This returns the configured device count
        if set, otherwise falls back to the number of visible devices returned
        by the torch runtime.
        """
        if cls._device_count != -1:
            return cls._device_count

        runtime = torch.classes.neuron.Runtime()
        nc_count = runtime.get_nc_count()
        if nc_count == -1:
            raise RuntimeError(
                "Neuron runtime cannot be initialized; cannot determine the number of available NeuronCores"
            )
        return nc_count

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        pass

    @classmethod
    def set_device_count(cls, device_count: int) -> None:
        """
        Sets the visible device count.

        In the new vLLM Neuron backend, each worker thread has a single visible device,
        so the torch runtime can only see one device. This is a problem because
        vLLM expects that the device count returns the number of devices visible
        to a node, such as when initializing MultiprocExecutor for a multi-node
        server. To fix that issue, each worker thread sets the device count to
        the number of visible devices on the local node.
        """
        cls._device_count = device_count

    @classmethod
    def _auto_set_neuron_connector_module_path(cls, vllm_config) -> None:
        """Auto-inject kv_connector_module_path for NeuronNixlConnector.

        The factory needs module_path to locate the class in worker subprocesses.
        We set it here so users only need to specify kv_connector name. The
        children of a MultiConnector (for example NIXL next to CPU offloading on
        a DI prefill node) get the same redirect.
        """
        cls._resolve_neuron_kv_offloading_size(vllm_config)
        kv_config = vllm_config.kv_transfer_config
        if kv_config is None:
            return
        kv_config.kv_connector, kv_config.kv_connector_module_path = (
            cls._resolve_neuron_connector(
                kv_config.kv_connector,
                kv_config.kv_connector_module_path,
                kv_config.kv_connector_extra_config,
            )
        )
        if kv_config.kv_connector == "MultiConnector":
            for child in kv_config.kv_connector_extra_config.get("connectors", []):
                name, module_path = cls._resolve_neuron_connector(
                    child.get("kv_connector"),
                    child.get("kv_connector_module_path"),
                    child.setdefault("kv_connector_extra_config", {}),
                )
                child["kv_connector"] = name
                if module_path:
                    child["kv_connector_module_path"] = module_path
            # The API server rebuilds each child's stats by class name. The general
            # plugin registers the names too, but VLLM_PLUGINS=neuron (as CI sets it)
            # skips it, and this config resolution runs in the API server either way.
            from vllm_neuron.vllm.kv_connector import register_neuron_connectors

            register_neuron_connectors()
        cls._warn_if_failed_offload_loads_fail(kv_config)
        cls._check_offloading_host_memory_across_dp(vllm_config)

    @classmethod
    def _check_offloading_host_memory_across_dp(cls, vllm_config) -> None:
        """Refuse the CPU KV offloading of a host's data-parallel engines together.

        ``cpu_bytes_to_use`` applies to each data-parallel engine (upstream
        divides it by tensor x pipeline size only), and the engines of a dense
        model start as independent DP=1 engines whose own host check counts only
        their ranks: each reads the available memory before the others allocate.
        This runs once, in the process that launches them, before any engine
        starts: ``data_parallel_size_local`` engines need that many budgets.

        Example:
            >>> NeuronPlatform._check_offloading_host_memory_across_dp(vllm_config)  # doctest: +SKIP
        """
        parallel_config = getattr(vllm_config, "parallel_config", None)
        engines = getattr(parallel_config, "data_parallel_size_local", 1)
        extras = cls._offloading_extra_configs(
            getattr(vllm_config, "kv_transfer_config", None)
        )
        if not extras or not isinstance(engines, int) or engines <= 1:
            return
        # With several API servers, each one builds its own config while the
        # engines start and take memory. The launcher (rank -1) checks before that.
        api_count = getattr(parallel_config, "_api_process_count", 1)
        api_rank = getattr(parallel_config, "_api_process_rank", -1)
        if (
            isinstance(api_count, int)
            and isinstance(api_rank, int)
            and api_count > 1
            and api_rank >= 0
        ):
            return
        from vllm_neuron.vllm.kv_connector import neuron_offloading_connector as kvo

        budget = sum(int(extra.get("cpu_bytes_to_use") or 0) for extra in extras)
        fraction = min(
            float(
                extra.get(
                    "host_memory_safety_fraction",
                    kvo.DEFAULT_HOST_MEMORY_SAFETY_FRACTION,
                )
            )
            for extra in extras
        )
        available = kvo._cgroup_available_bytes()
        if not budget or fraction <= 0 or available is None:
            return
        need = engines * budget
        if need <= available * fraction:
            return
        gib = 1 << 30
        raise ValueError(
            f"CPU KV offloading: cpu_bytes_to_use ({budget / gib:.2f} GiB) applies to "
            f"each data-parallel engine, so the {engines} engines on this host need "
            f"{need / gib:.2f} GiB of host memory, but only {available / gib:.2f} GiB "
            f"is available; lower cpu_bytes_to_use to at most "
            f"{available * fraction / engines / gib:.2f} GiB, or set "
            "host_memory_safety_fraction=0 in kv_connector_extra_config to skip this "
            "check"
        )

    @staticmethod
    def _offloading_extra_configs(kv_config) -> list[dict]:
        """The ``kv_connector_extra_config`` of each Neuron offloading connector.

        Example:
            >>> NeuronPlatform._offloading_extra_configs(None)
            []
        """
        if kv_config is None:
            return []
        if kv_config.kv_connector == "NeuronOffloadingConnector":
            if kv_config.kv_connector_extra_config is None:
                kv_config.kv_connector_extra_config = {}
            return [kv_config.kv_connector_extra_config]
        if kv_config.kv_connector != "MultiConnector":
            return []
        return [
            child.setdefault("kv_connector_extra_config", {})
            for child in kv_config.kv_connector_extra_config.get("connectors", [])
            if child.get("kv_connector") == "NeuronOffloadingConnector"
        ]

    @classmethod
    def _resolve_neuron_offload_xfer_mode(cls, vllm_config) -> None:
        """Pick each offloading connector's copy mode once, for every process.

        ``xfer_mode`` in the connector's extra config is ``auto`` by default:
        ``async`` where its readback gate can hold, ``sync`` otherwise
        (``resolve_xfer_mode``). The result is written to
        ``xfer_mode`` in the extra config, which the scheduler and every worker read.
        """
        extras = cls._offloading_extra_configs(
            getattr(vllm_config, "kv_transfer_config", None)
        )
        if not extras:
            return
        from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import (
            resolve_xfer_mode,
        )

        for extra in extras:
            mode, reason = resolve_xfer_mode(vllm_config, extra)
            extra["xfer_mode"] = mode
            logger.info(
                "Neuron platform: CPU KV offloading copies in %s mode (%s). "
                'Set "xfer_mode" to "sync" or "async" in kv_connector_extra_config '
                "to choose it",
                mode,
                reason,
            )

    @staticmethod
    def _warn_if_failed_offload_loads_fail(kv_config) -> None:
        """Warn that a failed CPU offloading load fails its request under ``fail``.

        A failed load is a cache miss learned late, and ``recompute`` computes its
        tokens instead. The policy is the user's, and engine-wide (it also covers
        the receives of the other connectors of a MultiConnector), and
        KVTransferConfig does not record whether ``fail``, vLLM's default, was set
        explicitly, so it is kept. Only the configuration the platform builds for
        ``--kv-offloading-size`` gets ``recompute``
        (``_resolve_neuron_kv_offloading_size``).
        """
        if (
            not NeuronPlatform._offloading_extra_configs(kv_config)
            or kv_config.kv_load_failure_policy != "fail"
        ):
            return
        logger.warning(
            "Neuron platform: kv_load_failure_policy is 'fail' (vLLM's default), so "
            "a failed CPU KV offloading load fails its request. Set "
            '"kv_load_failure_policy": "recompute" in --kv-transfer-config to '
            "compute its tokens instead"
        )

    @staticmethod
    def _resolve_neuron_connector(
        name: str | None, module_path: str | None, extra: dict
    ) -> tuple[str | None, str | None]:
        """Return the Neuron connector name and module path for one connector.

        Also points a Neuron offloading connector's ``extra`` config at the
        Neuron spec, in place.
        """
        redirected = name in ("NixlConnector", "OffloadingConnector")
        if name == "NixlConnector":
            # The base connector cannot register Neuron's K/V-slab cache
            # layout (it assumes one packed region per layer); the Neuron
            # subclass registers two regions per layer. Redirect so every
            # nixl deployment gets the layout-aware connector.
            name = "NeuronNixlConnector"
            logger.info(
                "Neuron platform: redirecting kv_connector NixlConnector "
                "-> NeuronNixlConnector (Neuron K/V-slab cache layout)"
            )
        if name == "OffloadingConnector":
            # Same layout problem as NixlConnector above: the base offloading
            # worker canonicalizes one region per layer and asserts the leading
            # dim is num_blocks, which Neuron's (2, num_blocks, ...) K/V slabs
            # fail. The Neuron subclass registers two regions per layer and
            # copies with Tensor.copy_ instead of CUDA swap_blocks.
            name = "NeuronOffloadingConnector"
            logger.info(
                "Neuron platform: redirecting kv_connector OffloadingConnector "
                "-> NeuronOffloadingConnector (Neuron K/V-slab cache layout)"
            )
        # A module path that the user set names the upstream class. Once the name
        # is rewritten, that module has no class of the new name.
        if name in NEURON_CONNECTOR_MODULES and (redirected or not module_path):
            module_path = NEURON_CONNECTOR_MODULES[name]
        if name == "NeuronOffloadingConnector":
            if extra.get("spec_name") in (None, "CPUOffloadingSpec"):
                extra["spec_name"] = "NeuronCPUOffloadingSpec"
                extra["spec_module_path"] = NEURON_CONNECTOR_MODULES[name]
        return name, module_path

    @classmethod
    def _resolve_neuron_kv_offloading_size(cls, vllm_config) -> None:
        """Resolve ``--kv-offloading-size`` into the Neuron offloading connector.

        Upstream turns this flag into a kv_transfer_config in
        VllmConfig._post_init_kv_transfer_config, which runs AFTER
        check_and_update_config, so the redirect above would never see it and
        the two documented ways of asking for CPU offloading would behave
        differently. Resolve it here and clear the flag so upstream's post-init
        returns early and leaves the Neuron connector name in place: the flag
        has no other reader (verified against vLLM 0.32.0).

        LMCache and SimpleCPUOffloadConnector are left to upstream; neither is
        adapted for Neuron's cache layout, and the V2 policy routes them to V1.
        """
        import vllm.envs as vllm_envs

        cache_config = getattr(vllm_config, "cache_config", None)
        size_gib = getattr(cache_config, "kv_offloading_size", None)
        if size_gib is None:
            return
        backend = getattr(cache_config, "kv_offloading_backend", "native")
        if backend != "native" or vllm_envs.VLLM_USE_SIMPLE_KV_OFFLOAD:
            return

        from vllm.config import KVTransferConfig

        if vllm_config.kv_transfer_config is None:
            # The platform builds this configuration, so it picks the policy: a
            # failed load is a cache miss learned late, computed instead.
            vllm_config.kv_transfer_config = KVTransferConfig(
                kv_load_failure_policy="recompute"
            )
        kv_config = vllm_config.kv_transfer_config
        if kv_config.kv_connector not in (
            None,
            "OffloadingConnector",
            "NeuronOffloadingConnector",
        ):
            # Upstream replaces the connector, which on a DI node drops NIXL with no error.
            example = {
                "kv_connector": "MultiConnector",
                "kv_role": kv_config.kv_role,
                "kv_connector_extra_config": {
                    "connectors": [
                        {"kv_connector": kv_config.kv_connector, "...": "..."},
                        {
                            "kv_connector": "OffloadingConnector",
                            "kv_role": "kv_both",
                            "kv_connector_extra_config": {
                                "cpu_bytes_to_use": int(size_gib * (1 << 30))
                            },
                        },
                    ]
                },
            }
            raise ValueError(
                f"--kv-offloading-size would replace kv_connector "
                f"{kv_config.kv_connector!r}. To offload next to it, list both under a "
                f"MultiConnector in --kv-transfer-config: {json.dumps(example)}"
            )
        kv_config.kv_connector = "NeuronOffloadingConnector"
        kv_config.kv_role = "kv_both"
        kv_config.kv_connector_extra_config.setdefault(
            "cpu_bytes_to_use", int(size_gib * (1 << 30))
        )
        cache_config.kv_offloading_size = None
        logger.info(
            "Neuron platform: resolving --kv-offloading-size=%s GiB into "
            "NeuronOffloadingConnector (cpu_bytes_to_use=%d)",
            size_gib,
            kv_config.kv_connector_extra_config["cpu_bytes_to_use"],
        )

    @classmethod
    def _auto_set_neuron_ec_connector_module_path(cls, vllm_config) -> None:
        """Auto-inject ec_connector_module_path for NeuronNixlECConnector.

        The EC connector factory imports the class by module path in worker
        subprocesses (it is not in the built-in registry), so we set it here when
        the user selects the connector by name. No-op when no EC transfer is
        configured (the default monolith path).
        """
        ec_config = getattr(vllm_config, "ec_transfer_config", None)
        if ec_config is None:
            return
        if (
            ec_config.ec_connector == "NeuronNixlECConnector"
            and not ec_config.ec_connector_module_path
        ):
            ec_config.ec_connector_module_path = (
                "vllm_neuron.vllm.ec_connector.neuron_nixl_ec_connector"
            )

    @classmethod
    def _patch_termination_timeouts(cls) -> None:
        """Patch vLLM process termination to use a configurable timeout.

        Upstream vLLM has two hardcoded SIGTERM-to-SIGKILL timeout paths:

        1. ``v1/utils.py:shutdown()`` (5 s) — Main process kills the
           EngineCore process tree via ``kill_process_tree()``.
        2. ``MultiprocExecutor._ensure_worker_termination()`` (4 s) —
           EngineCore kills individual worker processes.

        When Neuron profiling is enabled (``NEURON_RT_INSPECT_ENABLE=1``),
        the runtime needs extra time after SIGTERM to flush profiling data
        to disk.  This method monkey-patches both paths so the timeout is
        controlled by ``VLLM_NEURON_WORKER_TERMINATION_TIMEOUT`` (default
        5 s, matching upstream).

        For path (1), ``v1/engine/utils.py`` does
        ``from vllm.v1.utils import shutdown`` which creates a module-level
        binding later captured by ``weakref.finalize``.  We must replace
        the name in **both** modules so the finalizer gets our version.
        """
        if cls._termination_timeout_patched:
            return
        cls._termination_timeout_patched = True

        timeout = envs.VLLM_NEURON_WORKER_TERMINATION_TIMEOUT

        if timeout == 5 and os.getenv("NEURON_RT_INSPECT_ENABLE") == "1":
            logger.warning(
                "Neuron profiling is enabled but VLLM_NEURON_WORKER_TERMINATION_TIMEOUT "
                "is at default (5s). Profile data may be incomplete. "
                "Consider setting VLLM_NEURON_WORKER_TERMINATION_TIMEOUT=60."
            )
            return

        if timeout == 5:
            return

        logger.info(
            "Patching vLLM termination timeouts to %ss (pid=%s)", timeout, os.getpid()
        )
        cls._patch_shutdown(timeout)
        cls._patch_ensure_worker_termination(timeout)

    @classmethod
    def _patch_shutdown(cls, neuron_timeout: int) -> None:
        """Patch ``v1.utils.shutdown`` (5 s → *timeout*)."""
        import vllm.v1.engine.utils as engine_utils
        import vllm.v1.utils as v1_utils
        from vllm.utils.system_utils import kill_process_tree

        def _shutdown(procs: list[BaseProcess], timeout: float | None = None) -> None:
            logger.info(
                "patched shutdown: pid=%s, timeout=%ss, %s proc(s)",
                os.getpid(),
                timeout,
                len(procs),
            )
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
            timeout = max(neuron_timeout, timeout) if timeout else neuron_timeout
            deadline = _time.monotonic() + timeout
            for proc in procs:
                remaining = deadline - _time.monotonic()
                if remaining <= 0:
                    break
                if proc.is_alive():
                    proc.join(remaining)

            for proc in procs:
                if proc.is_alive() and (pid := proc.pid) is not None:
                    logger.warning(
                        "%s (pid=%s) still alive after %ss — sending SIGKILL",
                        proc.name,
                        pid,
                        timeout,
                    )
                    kill_process_tree(pid)

        v1_utils.shutdown = _shutdown
        engine_utils.shutdown = _shutdown

    @classmethod
    def _patch_ensure_worker_termination(cls, timeout: int) -> None:
        """Patch ``MultiprocExecutor._ensure_worker_termination`` (4 s → *timeout*)."""
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        @staticmethod  # type: ignore[misc]
        def _ensure_worker_termination(worker_procs: list[BaseProcess]) -> None:
            active = [p for p in worker_procs if p.is_alive()]
            logger.info(
                "patched _ensure_worker_termination: pid=%s, timeout=%ss, %s worker(s)",
                os.getpid(),
                timeout,
                len(active),
            )
            for p in active:
                p.terminate()

            deadline = _time.monotonic() + timeout
            for p in active:
                remaining = deadline - _time.monotonic()
                if remaining <= 0:
                    break
                if p.is_alive():
                    p.join(remaining)

            still_alive = [p for p in active if p.is_alive()]
            if still_alive:
                for p in still_alive:
                    logger.warning(
                        "Worker %s (pid=%s) still alive after %ss — sending SIGKILL",
                        p.name,
                        p.pid,
                        timeout,
                    )
                    p.kill()

        MultiprocExecutor._ensure_worker_termination = _ensure_worker_termination

    @classmethod
    def device_id_to_physical_device_id(cls, device_id: int):
        """Map logical device ID to physical Neuron core ID."""
        if cls.device_control_env_var in os.environ:
            # Parse NEURON_VISIBLE_DEVICES range (e.g., "0-7")
            core_range = os.environ[cls.device_control_env_var]
            if "-" in core_range:
                start, end = map(int, core_range.split("-"))
                available_cores = list(range(start, end + 1))
            else:
                # Single core or comma-separated list
                available_cores = [int(c.strip()) for c in core_range.split(",")]
            logger.debug(
                "device id: %s, physical device id: %s",
                device_id,
                available_cores[device_id],
            )
            return available_cores[device_id]
        return device_id
