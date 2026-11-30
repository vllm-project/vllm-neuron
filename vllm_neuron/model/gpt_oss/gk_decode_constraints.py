# SPDX-License-Identifier: Apache-2.0
"""Requirements of the GPT-OSS decode giga-kernels (GK): c128_trn3_gen1, c512_trn3_gen1, c1024_trn3_gen1.

The c128_trn3_gen1 giga-kernel runs all decoder layers of a GPT-OSS 120B decode
step in one NKI kernel, for 128 concurrent decode sequences on the gen1 Trn3
UltraServer. It runs only in the configuration that it was validated for. This
module states that configuration in one check for each kernel, so that the
platform uses the same rules for two decisions:

1. Validate ``neuron_config.gk_decode = true`` from the user.
2. Select the giga-kernel automatically when ``gk_decode`` is not set.

The c512_trn3_gen1 giga-kernel (``neuron_config.gk_variant = "c512"``) runs 512
concurrent decode sequences. It has the same requirements, with three changes: the
global decode batch is 512, the KV cache must be the packed FP8 e4m3 cache, and
speculative decoding is off (c128_trn3_gen1 also accepts EAGLE3).
``c512_trn3_gen1_violations`` checks them.

The c1024_trn3_gen1 giga-kernel (``neuron_config.gk_variant = "c1024"``) has the
c512_trn3_gen1 requirements with a global decode batch of 1024, and
``c1024_trn3_gen1_violations`` checks them.

Example:
    >>> inputs = GkDecodeInputs(**{**C128_TRN3_GEN1_EXAMPLE, "data_parallel_size": 8})
    >>> c128_trn3_gen1_violations(inputs)  # doctest: +SKIP
    ['the data-parallel size is 8, and c128_trn3_gen1 needs 16', ...]
"""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = logging.getLogger(__name__)

# The model shape of GPT-OSS 120B, the only model that c128_trn3_gen1 supports.
# The model ID cannot identify the model, because a renamed or fine-tuned
# checkpoint has another ID. GPT-OSS 20B has the same hidden and intermediate
# sizes, but 32 experts and 24 layers.
C128_TRN3_GEN1_MODEL_SHAPE: dict[str, int] = {
    "hidden_size": 2880,
    "intermediate_size": 2880,
    "num_local_experts": 128,
    "num_experts_per_tok": 4,
    "num_hidden_layers": 36,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 64,
}

# The validated sharding and batch of the c128_trn3_gen1 decode server.
C128_TRN3_GEN1_TENSOR_PARALLEL_SIZE = 8
C128_TRN3_GEN1_DATA_PARALLEL_SIZE = 16
C128_TRN3_GEN1_EXPERT_PARALLEL_SIZE = 128
# The global decode batch: the num_seqs bucket of each DP rank times the DP size.
C128_TRN3_GEN1_GLOBAL_BATCH = 128
# The global decode batch of the c512_trn3_gen1 giga-kernel. Its sharding is the
# c128_trn3_gen1 sharding.
C512_TRN3_GEN1_GLOBAL_BATCH = 512
# The global decode batch of the c1024_trn3_gen1 giga-kernel. Its sharding is the
# c128_trn3_gen1 sharding.
C1024_TRN3_GEN1_GLOBAL_BATCH = 1024

# The QK-swap attention path of the kernel needs a prior context of at least
# this length. The non-swap path gives wrong values over a long context.
_MIN_PRIOR_CONTEXT = 1024
# The kernel splits the prior context into flash-attention tiles of this size.
_FA_TILE_SIZE = 8192
# The SBUF partition count, and the QK row-tile factor at d_head 64.
_P_MAX = 128
_QK_ROW_TILE_FACTOR = 2

_FP8_E4M3_CACHE_DTYPES = frozenset({"fp8", "fp8_e4m3"})
# The draft length that c128spec, the speculative-decoding form of the c128 kernel,
# was validated with: 1 + 3 tokens for each sequence of a verify step.
_EAGLE3_DRAFT_TOKENS = 3
_NAME = "c128_trn3_gen1"
_C512_NAME = "c512_trn3_gen1"
_C1024_NAME = "c1024_trn3_gen1"


@dataclass(frozen=True)
class GkDecodeInputs:
    """The resolved configuration values that the giga-kernel depends on.

    Use :func:`gk_decode_inputs_from_vllm_config` to read the values from a
    vLLM config. Each value is final: for example, ``block_size`` is the block
    size that the worker uses, and ``num_seqs_buckets`` is the bucket list
    after the default buckets apply.

    Example:
        >>> GkDecodeInputs(**C128_TRN3_GEN1_EXAMPLE).tensor_parallel_size
        8
    """

    model_shape: dict[str, int | None]
    quantization: str | None
    platform_target: str | None
    logical_nc_config: int
    kv_role: str | None
    cpu_mode: bool
    cpu_compile: bool
    nki_kernels_disabled: bool
    tensor_parallel_size: int
    data_parallel_size: int
    enable_expert_parallel: bool
    ep_degree: int
    attention_dp_size: int
    mlp_dp_size: int
    num_seqs_buckets: tuple[int, ...]
    speculative_method: str | None
    num_speculative_tokens: int
    mega_dma_order_schedule: bool
    v2_model_runner_requested: bool
    jump_forward_decoding: bool
    hybrid_kv_cache_manager: bool
    kv_cache_dtype: str
    model_dtype_bytes: int
    fp8_packed_kv: bool
    block_size: int
    max_model_len: int
    decode_context_length_buckets: tuple[int, ...] | None
    debug_logits: bool
    pooling: bool
    prompt_embeds: bool


# The inputs of the validated c128_trn3_gen1 decode server.
C128_TRN3_GEN1_EXAMPLE: dict[str, Any] = {
    "model_shape": dict(C128_TRN3_GEN1_MODEL_SHAPE),
    "quantization": "mxfp4",
    "platform_target": "trn3",
    "logical_nc_config": 1,
    "kv_role": "kv_consumer",
    "cpu_mode": False,
    "cpu_compile": False,
    "nki_kernels_disabled": False,
    "tensor_parallel_size": C128_TRN3_GEN1_TENSOR_PARALLEL_SIZE,
    "data_parallel_size": C128_TRN3_GEN1_DATA_PARALLEL_SIZE,
    "enable_expert_parallel": True,
    "ep_degree": C128_TRN3_GEN1_EXPERT_PARALLEL_SIZE,
    "attention_dp_size": 1,
    "mlp_dp_size": 1,
    "num_seqs_buckets": (
        C128_TRN3_GEN1_GLOBAL_BATCH // C128_TRN3_GEN1_DATA_PARALLEL_SIZE,
    ),
    "speculative_method": None,
    "num_speculative_tokens": 0,
    "mega_dma_order_schedule": False,
    "v2_model_runner_requested": False,
    "jump_forward_decoding": False,
    "hybrid_kv_cache_manager": True,
    "kv_cache_dtype": "fp8",
    "model_dtype_bytes": 2,
    "fp8_packed_kv": True,
    "block_size": 128,
    "max_model_len": 10240,
    "decode_context_length_buckets": None,
    "debug_logits": False,
    "pooling": False,
    "prompt_embeds": False,
}

# The inputs of the validated c512_trn3_gen1 decode server: 32 sequences for each
# DP rank.
C512_TRN3_GEN1_EXAMPLE: dict[str, Any] = {
    **C128_TRN3_GEN1_EXAMPLE,
    "model_shape": dict(C128_TRN3_GEN1_MODEL_SHAPE),
    "num_seqs_buckets": (
        C512_TRN3_GEN1_GLOBAL_BATCH // C128_TRN3_GEN1_DATA_PARALLEL_SIZE,
    ),
}

# The inputs of the validated c1024_trn3_gen1 decode server: 64 sequences for
# each DP rank.
C1024_TRN3_GEN1_EXAMPLE: dict[str, Any] = {
    **C128_TRN3_GEN1_EXAMPLE,
    "model_shape": dict(C128_TRN3_GEN1_MODEL_SHAPE),
    "num_seqs_buckets": (
        C1024_TRN3_GEN1_GLOBAL_BATCH // C128_TRN3_GEN1_DATA_PARALLEL_SIZE,
    ),
}


def gk_prior_context_length(max_model_len: int, block_size: int) -> int:
    """Return the prior context length that the giga-kernel attention reads.

    The decode block table holds ``ceil(max_model_len / block_size)`` blocks.

    Example:
        >>> gk_prior_context_length(10000, 128)
        10112
    """
    num_blocks = (max_model_len + block_size - 1) // block_size
    return num_blocks * block_size


def c128_trn3_gen1_violations(inputs: GkDecodeInputs) -> list[str]:
    """Return each c128_trn3_gen1 requirement that the configuration does not meet.

    Args:
        inputs: The resolved configuration values.

    Returns:
        list[str]: One reason for each failed requirement. An empty list means
        that the configuration can run the c128_trn3_gen1 giga-kernel.

    Example:
        >>> c128_trn3_gen1_violations(GkDecodeInputs(**C128_TRN3_GEN1_EXAMPLE))
        []
        >>> c128_trn3_gen1_violations(
        ...     GkDecodeInputs(**{**C128_TRN3_GEN1_EXAMPLE, "logical_nc_config": 2})
        ... )
        ['the LNC degree is 2, and c128_trn3_gen1 needs LNC 1']
    """
    return _violations(
        inputs, _NAME, C128_TRN3_GEN1_GLOBAL_BATCH, two_byte_kv=True, eagle3=True
    )


def c512_trn3_gen1_violations(inputs: GkDecodeInputs) -> list[str]:
    """Return each c512_trn3_gen1 requirement that the configuration does not meet.

    The requirements are the c128_trn3_gen1 requirements, with three changes. The
    global decode batch is 512. The KV cache must be the packed FP8 e4m3 cache,
    because the c512 kernel was validated only with that cache. Speculative
    decoding must be off, because c512 has no speculative-decoding kernel.

    Args:
        inputs: The resolved configuration values.

    Returns:
        list[str]: One reason for each failed requirement. An empty list means
        that the configuration can run the c512_trn3_gen1 giga-kernel.

    Example:
        >>> c512_trn3_gen1_violations(GkDecodeInputs(**C512_TRN3_GEN1_EXAMPLE))
        []
    """
    return _violations(
        inputs, _C512_NAME, C512_TRN3_GEN1_GLOBAL_BATCH, two_byte_kv=False, eagle3=False
    )


def c1024_trn3_gen1_violations(inputs: GkDecodeInputs) -> list[str]:
    """Return each c1024_trn3_gen1 requirement that the configuration does not meet.

    The requirements are the c512_trn3_gen1 requirements, with a global decode
    batch of 1024.

    Args:
        inputs: The resolved configuration values.

    Returns:
        list[str]: One reason for each failed requirement. An empty list means
        that the configuration can run the c1024_trn3_gen1 giga-kernel.

    Example:
        >>> c1024_trn3_gen1_violations(GkDecodeInputs(**C1024_TRN3_GEN1_EXAMPLE))
        []
    """
    return _violations(
        inputs,
        _C1024_NAME,
        C1024_TRN3_GEN1_GLOBAL_BATCH,
        two_byte_kv=False,
        eagle3=False,
    )


def _violations(
    inputs: GkDecodeInputs, name: str, batch: int, *, two_byte_kv: bool, eagle3: bool
) -> list[str]:
    """Return each requirement of the giga-kernel *name* that *inputs* do not meet.

    *batch* is the global decode batch of the kernel. With *two_byte_kv*, a
    2-byte KV cache also meets the KV cache requirement. With *eagle3*, EAGLE3
    speculative decoding in its validated setup also meets the speculative
    decoding requirement.
    """
    reasons: list[str] = []

    def need(ok: bool, reason: str) -> None:
        if not ok:
            reasons.append(reason)

    # Model, platform, and role.
    mismatched = [
        f"{key} is {inputs.model_shape.get(key)}, needs {value}"
        for key, value in C128_TRN3_GEN1_MODEL_SHAPE.items()
        if inputs.model_shape.get(key) != value
    ]
    need(
        not mismatched,
        f"the model is not GPT-OSS 120B ({'; '.join(mismatched)}), and {name} "
        "supports only GPT-OSS 120B",
    )
    need(
        inputs.quantization == "mxfp4",
        f"quantization is {inputs.quantization!r}, and {name} needs 'mxfp4'",
    )
    need(
        (inputs.platform_target or "").startswith("trn3"),
        f"the platform target is {inputs.platform_target!r}, and {name} needs trn3",
    )
    need(
        inputs.logical_nc_config == 1,
        f"the LNC degree is {inputs.logical_nc_config}, and {name} needs LNC 1",
    )
    need(
        inputs.kv_role == "kv_consumer",
        f"kv_role is {inputs.kv_role!r}, and {name} needs the decode server of a "
        "disaggregated deployment (kv_consumer)",
    )

    # Execution. The kernel has no torch fallback, and the CPU-compile path
    # does not build its weight stacks.
    need(not inputs.cpu_mode, f"CPU mode is on, and {name} needs a Neuron device")
    need(
        not inputs.cpu_compile,
        f"CPU compile is on, and the {name} model does not support CPU compile",
    )
    need(
        not inputs.nki_kernels_disabled,
        f"VLLM_NEURON_DISABLE_NKI_KERNELS is set, and {name} is an NKI kernel",
    )

    # Sharding.
    tp = C128_TRN3_GEN1_TENSOR_PARALLEL_SIZE
    dp = C128_TRN3_GEN1_DATA_PARALLEL_SIZE
    ep = C128_TRN3_GEN1_EXPERT_PARALLEL_SIZE
    need(
        inputs.tensor_parallel_size == tp,
        f"the tensor-parallel size is {inputs.tensor_parallel_size}, and {name} "
        f"needs {tp}",
    )
    need(
        inputs.data_parallel_size == dp,
        f"the data-parallel size is {inputs.data_parallel_size}, and {name} needs {dp}",
    )
    ep_now = inputs.ep_degree if inputs.enable_expert_parallel else "off"
    need(
        inputs.enable_expert_parallel and inputs.ep_degree == ep,
        f"the expert-parallel degree is {ep_now}, and {name} needs {ep} "
        "(--enable-expert-parallel)",
    )
    need(
        inputs.attention_dp_size == 1 and inputs.mlp_dp_size == 1,
        f"attention_dp_size is {inputs.attention_dp_size} and mlp_dp_size is "
        f"{inputs.mlp_dp_size}, and {name} needs 1 for both",
    )

    # Batch.
    in_dp = inputs.data_parallel_size
    global_batches = {b * in_dp for b in inputs.num_seqs_buckets}
    need(
        global_batches == {batch},
        f"the num_seqs buckets are {list(inputs.num_seqs_buckets)}, and {name} "
        f"needs each bucket times the data-parallel size to be {batch}. Set "
        f"num_seqs_buckets to [{batch // max(in_dp, 1)}]",
    )
    if eagle3:
        # c128spec, the speculative-decoding form of the c128 kernel, verifies
        # EAGLE3 drafts only.
        need(
            inputs.speculative_method in (None, "eagle3"),
            f"the speculative decoding method is {inputs.speculative_method!r}, and "
            f"{name} supports EAGLE3 only",
        )
        if inputs.speculative_method == "eagle3":
            # c128spec was validated only with 3 draft tokens and the packed FP8 KV
            # cache.
            need(
                inputs.num_speculative_tokens == _EAGLE3_DRAFT_TOKENS,
                f"num_speculative_tokens is {inputs.num_speculative_tokens}, and {name} "
                f"with EAGLE3 needs {_EAGLE3_DRAFT_TOKENS}",
            )
            need(
                inputs.fp8_packed_kv
                and inputs.kv_cache_dtype in _FP8_E4M3_CACHE_DTYPES,
                f"the KV cache dtype is {inputs.kv_cache_dtype!r} with fp8_packed_kv="
                f"{inputs.fp8_packed_kv}, and {name} with EAGLE3 needs a packed FP8 "
                "e4m3 KV cache (fp8_packed_kv)",
            )
            # The mega-decode DMA-order schedule matches only the non-speculative
            # decode graph. A graph that it does not match gets no bind and a
            # changed schedule, and it can give wrong tokens.
            need(
                not inputs.mega_dma_order_schedule,
                "a mega-decode DMA-order schedule is set "
                "(VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE or "
                f"VLLM_NEURON_MEGA_DMA_ORDER_DERIVE), and {name} with EAGLE3 does not "
                "support it",
            )
            # Only Model Runner V2 has the verify graph and the draft KV buffers of
            # c128spec. The runner policy reads gk_decode, so it runs after this
            # decision, and this rule reads the explicit VLLM_USE_V2_MODEL_RUNNER=1
            # in place of the runner that the policy selects. Without the variable,
            # the server keeps the per-layer EAGLE3 decode on its default runner.
            need(
                inputs.v2_model_runner_requested,
                f"VLLM_USE_V2_MODEL_RUNNER is not 1, and {name} with EAGLE3 runs only "
                "on Neuron Model Runner V2. Set VLLM_USE_V2_MODEL_RUNNER=1",
            )
    else:
        need(
            inputs.speculative_method is None,
            f"speculative decoding is on, and {name} does not support it",
        )
    # A jump-forward step gives each row 1 + max_jump_forward_tokens tokens, and
    # neither the decode kernel nor its c128spec form has a jump-forward graph.
    need(
        not inputs.jump_forward_decoding,
        f"jump-forward decoding is on (max_jump_forward_tokens > 0), and {name} "
        "does not support it",
    )

    # KV cache.
    need(
        inputs.hybrid_kv_cache_manager,
        f"the hybrid KV cache manager is off, and {name} needs it "
        "(--no-disable-hybrid-kv-cache-manager)",
    )
    packed = inputs.fp8_packed_kv
    two_byte = inputs.kv_cache_dtype == "bfloat16" or (
        inputs.kv_cache_dtype == "auto" and inputs.model_dtype_bytes == 2
    )
    fp8_packed = packed and inputs.kv_cache_dtype in _FP8_E4M3_CACHE_DTYPES
    if two_byte_kv:
        need(
            (two_byte and not packed) or fp8_packed,
            f"the KV cache dtype is {inputs.kv_cache_dtype!r} with fp8_packed_kv="
            f"{packed}, and {name} needs a 2-byte KV cache or a packed FP8 e4m3 KV "
            "cache (fp8_packed_kv)",
        )
    else:
        need(
            fp8_packed,
            f"the KV cache dtype is {inputs.kv_cache_dtype!r} with fp8_packed_kv="
            f"{packed}, and {name} needs a packed FP8 e4m3 KV cache (fp8_packed_kv)",
        )

    # Context length.
    need(
        inputs.decode_context_length_buckets is None,
        f"decode_context_length_buckets is set, and {name} does not support it",
    )
    s_prior = gk_prior_context_length(inputs.max_model_len, inputs.block_size)
    evict_unit = _P_MAX * _QK_ROW_TILE_FACTOR * (2 if packed else 1)
    last_tile = s_prior % _FA_TILE_SIZE if s_prior > _FA_TILE_SIZE else s_prior
    need(
        s_prior >= _MIN_PRIOR_CONTEXT and last_tile % evict_unit == 0,
        f"the decode context is {s_prior} tokens (max_model_len "
        f"{inputs.max_model_len}, block size {inputs.block_size}), and {name} "
        f"needs at least {_MIN_PRIOR_CONTEXT} tokens, with the last "
        f"{_FA_TILE_SIZE}-token tile a multiple of {evict_unit}",
    )
    need(
        not packed or inputs.block_size % 2 == 0,
        f"the block size is {inputs.block_size}, and {name} needs an even block "
        "size with fp8_packed_kv",
    )

    # Features.
    need(
        not inputs.debug_logits,
        f"debug_logits_dir is set, and {name} does not support it",
    )
    need(
        not inputs.pooling,
        f"the model runs as a pooling model, and {name} does not support it",
    )
    need(
        not inputs.prompt_embeds,
        f"prompt embeds are on, and {name} does not support them",
    )
    return reasons


def _hybrid_kv_cache_manager_on(vllm_config: "VllmConfig") -> bool:
    """Return whether vLLM will run the hybrid KV cache manager.

    vLLM resolves ``disable_hybrid_kv_cache_manager`` after the platform hook.
    An explicit value wins. Without one, vLLM turns the manager off for a KV
    connector that does not support it.
    """
    disable = getattr(
        vllm_config.scheduler_config, "disable_hybrid_kv_cache_manager", None
    )
    if disable is not None:
        return not disable
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        return True
    try:
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        return bool(KVConnectorFactory.supports_hma_config(kv_transfer_config))
    except (ImportError, AttributeError, KeyError, ValueError) as error:
        # An unknown connector cannot prove HMA support. Log the cause, so a
        # "hybrid KV cache manager is off" reason has an explanation.
        logger.debug(
            "[gk_decode] Cannot find whether the KV connector supports the "
            "hybrid KV cache manager, so treat it as off: %r",
            error,
        )
        return False


def gk_decode_inputs_from_vllm_config(
    vllm_config: "VllmConfig",
    *,
    platform_target: str | None,
    logical_nc_config: int,
    block_size: int,
) -> GkDecodeInputs:
    """Read the inputs of the giga-kernel requirements from a vLLM config.

    Args:
        vllm_config: The vLLM config.
        platform_target: The platform target, for example "trn3".
        logical_nc_config: The LNC degree of this process.
        block_size: The KV block size that the worker uses.

    Returns:
        GkDecodeInputs: The resolved values.

    Example:
        >>> inputs = gk_decode_inputs_from_vllm_config(  # doctest: +SKIP
        ...     vllm_config, platform_target="trn3", logical_nc_config=1, block_size=128
        ... )
    """
    import vllm.envs as vllm_envs

    from vllm_neuron import envs
    from vllm_neuron.utils.bucket_utils import get_default_num_seqs_buckets

    neuron_config = (vllm_config.additional_config or {}).get("neuron_config") or {}
    parallel_config = vllm_config.parallel_config
    scheduler_config = vllm_config.scheduler_config
    cache_config = vllm_config.cache_config
    model_config = vllm_config.model_config
    kv_transfer_config = vllm_config.kv_transfer_config
    spec_config = vllm_config.speculative_config

    tp = int(parallel_config.tensor_parallel_size)
    dp = int(parallel_config.data_parallel_size)
    enable_ep = bool(parallel_config.enable_expert_parallel)
    # Mirror resolve_ep_degree: with EP on, the default of 1 spans every rank.
    ep_degree = int(neuron_config.get("ep_degree") or 1)
    if enable_ep and ep_degree == 1:
        ep_degree = tp * dp

    max_num_seqs = int(scheduler_config.max_num_seqs)
    buckets = neuron_config.get("num_seqs_buckets") or get_default_num_seqs_buckets(
        max_num_seqs
    )
    ctx_buckets = neuron_config.get("decode_context_length_buckets")
    # Jump-forward decoding is on only with structured outputs and without
    # speculative decoding. NeuronConfig and the platform turn it off otherwise,
    # after this check runs.
    max_jump_forward_tokens = neuron_config.get("max_jump_forward_tokens") or 0
    jump_forward_decoding = (
        bool(neuron_config.get("enable_structured_outputs"))
        and isinstance(max_jump_forward_tokens, int)
        and max_jump_forward_tokens > 0
        and spec_config is None
    )
    model_dtype = getattr(model_config, "dtype", None)
    hf_config = getattr(model_config, "hf_config", None)

    return GkDecodeInputs(
        model_shape={
            key: getattr(hf_config, key, None) for key in C128_TRN3_GEN1_MODEL_SHAPE
        },
        quantization=neuron_config.get("quantization"),
        platform_target=platform_target,
        logical_nc_config=logical_nc_config,
        kv_role=kv_transfer_config.kv_role if kv_transfer_config is not None else None,
        cpu_mode=bool(envs.VLLM_NEURON_CPU_MODE),
        cpu_compile=bool(envs.VLLM_NEURON_CPU_COMPILE),
        nki_kernels_disabled=bool(envs.VLLM_NEURON_DISABLE_NKI_KERNELS),
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        enable_expert_parallel=enable_ep,
        ep_degree=ep_degree,
        attention_dp_size=int(neuron_config.get("attention_dp_size") or 1),
        mlp_dp_size=int(neuron_config.get("mlp_dp_size") or 1),
        num_seqs_buckets=tuple(int(b) for b in buckets),
        speculative_method=(
            None
            if spec_config is None
            else str(getattr(spec_config, "method", "unknown"))
        ),
        num_speculative_tokens=int(
            getattr(spec_config, "num_speculative_tokens", None) or 0
        ),
        mega_dma_order_schedule=bool(
            envs.VLLM_NEURON_MEGA_DMA_ORDER_DERIVE
            or (envs.VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE or "").strip()
        ),
        v2_model_runner_requested=bool(vllm_envs.VLLM_USE_V2_MODEL_RUNNER),
        jump_forward_decoding=jump_forward_decoding,
        hybrid_kv_cache_manager=_hybrid_kv_cache_manager_on(vllm_config),
        kv_cache_dtype=str(cache_config.cache_dtype),
        model_dtype_bytes=int(getattr(model_dtype, "itemsize", 0) or 0),
        fp8_packed_kv=bool(neuron_config.get("fp8_packed_kv")),
        block_size=int(block_size),
        max_model_len=int(model_config.max_model_len),
        decode_context_length_buckets=(
            tuple(int(b) for b in ctx_buckets) if ctx_buckets is not None else None
        ),
        debug_logits=neuron_config.get("debug_logits_dir") is not None,
        pooling=getattr(model_config, "runner_type", None) == "pooling",
        prompt_embeds=bool(getattr(model_config, "enable_prompt_embeds", False)),
    )
