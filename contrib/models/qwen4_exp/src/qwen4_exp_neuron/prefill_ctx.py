# SPDX-License-Identifier: Apache-2.0
"""Prefill context buckets for Qwen4-Exp on Model Runner V2 (long context, host side only).

On by default; ``QWEN4_EXP_PREFILL_CTX_V2=0`` turns it off. The feature acts only when ``max_model_len > 32,768``, with
data / decode-context / prefill-context parallel size 1. Below that, nothing is installed. This module chooses the
buckets; the wrappers of the V2 runner and worker are in platform_compat.py (``install_prefill_ctx``).

The V2 runner builds every full-attention block table of a prefill step at the full ``max_model_len`` width
(``build_kernel_block_rows(width=None if is_prefill ...)``). With QSA attention the cost of a prefill chunk follows
that width, not the request's context: at max_model_len 81,920 every prefill step scores, masks and attends 81,920
positions in each full-attention layer.

For a prefill step, the kernel block rows of each attention group (not the recurrent-state groups and not the
sliding-window groups) get the width of the smallest context bucket that holds every position that the step and its
MTP draft can read: max(num_computed + query_len) + 2k + 1, and at least the padded query (warm-up builds T only at
buckets >= T). A step that needs more than the largest bucket keeps the full table. The slot mappings (KV writes) and
the recurrent metadata are built from the untrimmed rows, as in decode, so only the read window changes; the dropped
columns can only hold positions past every query of the step. Warm-up / trace build each (T, kv_segment_size) prefill
target at every bucket >= T as well as at the full width.

Buckets: 8,192 and 20,480 (those below max_model_len). ``QWEN4_EXP_PREFILL_CTX_BUCKETS="2048,8192,32768"`` changes the
list (each bucket adds prefill graphs: device HBM is tight with MTP). The model's traced code is unchanged: the trim
only changes the block-table width that the existing graphs are traced with.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

MIN_MAX_MODEL_LEN = 32768  # enabled only above this
CTX_BUCKETS = (8192, 20480)

STATS_V2: dict = {"trimmed": 0, "full": 0, "by_ctx": {}, "warmup": [], "rows_trimmed": 0}
_V2_STEP_CTX: list = [None]  # (runner, ctx) while _assemble_model_input builds a trimmed prefill input
_V2_INSTALLED: list[int] = []


def requested() -> bool:
    """True unless ``QWEN4_EXP_PREFILL_CTX_V2=0`` is set (on by default)."""
    return os.environ.get("QWEN4_EXP_PREFILL_CTX_V2", "1") != "0"


def buckets_v2(max_model_len: int | None) -> list[int]:
    """Buckets for the V2 runner: QWEN4_EXP_PREFILL_CTX_BUCKETS (comma list) or CTX_BUCKETS, below max_model_len."""
    if not max_model_len or max_model_len <= MIN_MAX_MODEL_LEN:
        return []
    raw = os.environ.get("QWEN4_EXP_PREFILL_CTX_BUCKETS", "").strip()
    src = sorted({int(x) for x in raw.split(",") if x.strip()}) if raw else list(CTX_BUCKETS)
    return [b for b in src if b < max_model_len]


def headroom(num_speculative_tokens: int) -> int:
    """Positions past the step that the same step can write: the MTP draft after a prefill chunk."""
    return 2 * num_speculative_tokens + 1


def pick(buckets: list[int], needed: int, query_len: int) -> int | None:
    """Smallest bucket that holds ``needed`` positions and the padded query (warm-up compiles ``T`` at ``ctx >= T``)."""
    for b in buckets:
        if b >= needed and b >= query_len:
            return b
    return None


def _num_spec(runner) -> int:
    n = getattr(runner, "_num_spec_tokens", None)
    if n is not None:
        return int(n)
    sc = getattr(runner, "speculative_config", None)
    return int(sc.num_speculative_tokens) if sc is not None else 0


def _with_ctx(runner, ctx, fn, *args, **kwargs):
    runner._q4x_prefill_ctx = ctx
    try:
        return fn(*args, **kwargs)
    finally:
        runner._q4x_prefill_ctx = None


def _subset(buckets, ctx):
    return [(t, kv) for t, kv in buckets if t <= ctx]


def _v2_skip_group(runner, g: int) -> bool:
    """Recurrent-state groups and sliding-window groups keep their tables (only attention reads are trimmed)."""
    try:
        from vllm.v1.kv_cache_interface import MambaSpec

        groups = getattr(runner._kv_cache_config, "kv_cache_groups", ())
        if groups and isinstance(groups[g].kv_cache_spec, MambaSpec):
            return True
    except Exception:
        return True
    swa = getattr(runner, "_swa_num_blocks", None)
    return bool(swa is not None and g < len(swa) and swa[g] is not None)


def _v2_log(prefix: str) -> None:
    s = STATS_V2
    logger.info("[qwen4_exp] prefill ctx V2 %s: trimmed %d, full %d, by ctx %s, trimmed rows %d, warm-up targets %d",
                prefix, s["trimmed"], s["full"], dict(sorted(s["by_ctx"].items())), s["rows_trimmed"], len(s["warmup"]))


def maybe_install(vllm_config=None) -> list[int]:
    """Install the runner / worker wrappers (``platform_compat.install_prefill_ctx``) if QWEN4_EXP_PREFILL_CTX_V2 is on
    and the serving config qualifies; returns the buckets ([] = off).

    The model factory calls this while the runner builds the model. The runner reads ``_q4x_prefill_ctx_buckets``
    from its class, so the wrappers act on every runner of this process (one model per process).
    """
    if not requested():
        return []
    if _V2_INSTALLED:
        return list(_V2_INSTALLED)
    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config

            vllm_config = get_current_vllm_config()
        except Exception:  # no vLLM config in scope (model built outside the runner): off
            return []
    mml = getattr(getattr(vllm_config, "model_config", None), "max_model_len", None)
    buckets = buckets_v2(mml)
    if not buckets:
        return []
    pc = getattr(vllm_config, "parallel_config", None)
    sizes = {k: int(getattr(pc, k, 1) or 1) for k in (
        "data_parallel_size", "decode_context_parallel_size", "prefill_context_parallel_size")}
    if any(v > 1 for v in sizes.values()):
        logger.info("[qwen4_exp] prefill context buckets are off at %s: the bucket is not synchronized across ranks.",
                    sizes)
        return []
    from .platform_compat import install_prefill_ctx

    install_prefill_ctx(buckets)  # the runner / worker wrappers (checks the vllm-neuron targets first)
    _V2_INSTALLED.extend(buckets)
    logger.info("[qwen4_exp] prefill context buckets V2 %s (max_model_len %d)", buckets, mml)
    return list(buckets)
