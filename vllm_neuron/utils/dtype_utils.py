# SPDX-License-Identifier: Apache-2.0
import logging
import os
from typing import Any

import torch
from vllm.config import ModelConfig

logger = logging.getLogger(__name__)

QUANTIZED_KV_CACHE_DTYPES = ["fp8", "fp8_e4m3"]
_SUPPORTED_KV_CACHE_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "fp8": torch.float8_e4m3fn,
    "fp8_e4m3": torch.float8_e4m3fn,
}

# TRN2 uses e4m3 (with inf), max finite = 240.
# TRN3 uses e4m3fn (no inf), max finite = 448.
_FP8_E4M3_MAX = 240.0
_FP8_E4M3FN_MAX = 448.0


def _resolve_fp8_clamp_max() -> float:
    from libtorch_neuronx_lite.compile.platform import get_platform_target

    try:
        target = get_platform_target()
    except RuntimeError:
        # No platform override and no NRT (bare CPU run).
        # CPU supports finite FP8 dtypes, so use the e4m3fn max.
        if os.environ.get("VLLM_NEURON_CPU_MODE") == "1":
            return _FP8_E4M3FN_MAX
        raise

    if target.startswith("trn3"):
        return _FP8_E4M3FN_MAX
    else:
        return _FP8_E4M3_MAX


# Resolved once at import time so it's a constant during torch.compile tracing.
FP8_CLAMP_MAX: float = _resolve_fp8_clamp_max()

# NKI parses UNSAFE_FP8FNCAST as true for these values.
_NKI_TRUE_VALUES = ("y", "yes", "t", "true", "on", "1")


def resolve_nki_fp8_e4m3fn_dtype() -> Any:
    """Return the NKI dtype that NKI binds to a ``torch.float8_e4m3fn`` operand.

    Give this dtype to each kernel argument that sets the type of an FP8 buffer
    that the kernel writes into a ``torch.float8_e4m3fn`` operand. NKI binds the
    operand as legacy ``nl.float8_e4m3`` when ``UNSAFE_FP8FNCAST`` is true, on
    all targets. Otherwise, NKI binds it as OCP ``nl.float8_e4m3fn``. A buffer
    with the other FP8 type makes neuronx-cc reject the graph with
    ``NCC_EOCP001``.

    Returns:
        ``nl.float8_e4m3`` if ``UNSAFE_FP8FNCAST`` is true, else
        ``nl.float8_e4m3fn``.

    Example:
        >>> import os
        >>> import nki.language as nl
        >>> os.environ["UNSAFE_FP8FNCAST"] = "1"
        >>> resolve_nki_fp8_e4m3fn_dtype() == nl.float8_e4m3
        True
    """
    import nki.language as nl

    unsafe = os.environ.get("UNSAFE_FP8FNCAST", "").strip().lower()
    return nl.float8_e4m3 if unsafe in _NKI_TRUE_VALUES else nl.float8_e4m3fn


def kv_cache_dtype_str_to_dtype(
    kv_cache_dtype: str, model_config: ModelConfig
) -> torch.dtype:
    """Convert a KV cache dtype string to a torch dtype.

    Unlike upstream vLLM which maps FP8 types to torch.uint8, this uses
    native torch FP8 dtypes (e.g. torch.float8_e4m3fn) so that standard
    PyTorch operations correctly interpret the tensor values. Once all FP8
    KV cache operations are being done within kernels, we can use the upstream
    vLLM one.

    Args:
        kv_cache_dtype: Dtype string (e.g. "auto", "fp8_e4m3", "bfloat16").
            "auto" resolves to the model's configured dtype.
        model_config: Model configuration to read dtype from when "auto".

    Returns:
        The corresponding torch.dtype.

    Raises:
        ValueError: If kv_cache_dtype is not supported on Neuron.
    """
    if kv_cache_dtype == "auto":
        return model_config.dtype

    if kv_cache_dtype not in _SUPPORTED_KV_CACHE_DTYPES:
        raise ValueError(
            f"Unsupported kv_cache_dtype '{kv_cache_dtype}' on Neuron. "
            f"Supported values: 'auto', {sorted(_SUPPORTED_KV_CACHE_DTYPES.keys())}"
        )

    return _SUPPORTED_KV_CACHE_DTYPES[kv_cache_dtype]


# Key suffixes that other checkpoint tools use for KV cache scales. The FP8 KV
# loaders do not read these keys.
_UNREAD_KV_SCALE_SUFFIXES = (
    "self_attn.kv_scale",
    "self_attn.k_proj.k_scale",
    "self_attn.v_proj.v_scale",
)


def warn_missing_kv_cache_scales(
    missing_keys: list[str], num_layers: int, tensor_names: set[str]
) -> None:
    """Log a warning when the checkpoint has no KV cache scale for some layers.

    The FP8 KV loaders read per-tensor scales from
    ``model.layers.<i>.self_attn.k_scale`` and ``model.layers.<i>.self_attn.v_scale``.
    A missing scale becomes 1.0, and FP8 KV cache accuracy is then usually low.
    If the checkpoint has scales with a different key name, the warning names
    the key name.

    Args:
        missing_keys: The scale keys that are not in the checkpoint.
        num_layers: The number of decoder layers in the model.
        tensor_names: All tensor names in the checkpoint.

    Example:
        >>> warn_missing_kv_cache_scales(
        ...     ["model.layers.0.self_attn.k_scale"], 32, checkpoint.get_tensor_names()
        ... )
    """
    if not missing_keys:
        return
    unread = sorted(
        {s for s in _UNREAD_KV_SCALE_SUFFIXES for n in tensor_names if n.endswith(s)}
    )
    hint = (
        f" The checkpoint has scales with the key names {unread}. "
        f"The loader does not read these key names."
        if unread
        else ""
    )
    logger.warning(
        "FP8 KV cache: the checkpoint has no scale for %d of %d KV cache scales "
        "(%d layers, first missing: %s). The loader uses scale 1.0, and accuracy "
        "can be low.%s Use a checkpoint with self_attn.k_scale and "
        "self_attn.v_scale, for example from llm-compressor.",
        len(missing_keys),
        2 * num_layers,
        num_layers,
        missing_keys[0],
        hint,
    )


def validate_fp8_segmented_supported(kv_is_fp8: bool, fp8_packed: bool) -> None:
    """Reject the FP8 KV configs segmented prefill cannot read.

    ``attention_segmented_cte`` cannot read a non-packed FP8 K cache. Its
    ``load_kv_cache`` casts/transposes K on load and asserts up front that a
    dtype-mismatched (FP8 cache vs BF16 SBUF) K cache is only legal with
    ``k_pre_transposed`` or ``fp8_packed`` ("FP8 KV cache (dtype mismatch)
    requires k_pre_transposed=True"); the vLLM wrapper passes neither for a
    standard-layout cache, so the assert fires. (On older kernels the same
    config instead surfaced as a ``dma_transpose`` 2-byte-dtype error in the
    transpose-on-load step — same root cause, different symptom.) Non-packed
    FP8 is only valid for full prefill, where ``flash_attention`` reads dense
    bf16 K/V. Models call this at the top of their segmented-prefill branch so
    the unsupported combination fails fast with a clear message instead of a
    cryptic NKI kernel abort downstream. (Models with no packed-FP8 KV path,
    e.g. llama3, pass ``fp8_packed=False`` so any FP8 KV cache raises.)
    """
    if kv_is_fp8 and not fp8_packed:
        raise NotImplementedError(
            "FP8 segmented prefill requires a packed KV cache; "
            "attention_segmented_cte cannot read a non-packed FP8 K cache. "
            "Non-packed FP8 is supported for full prefill only."
        )
