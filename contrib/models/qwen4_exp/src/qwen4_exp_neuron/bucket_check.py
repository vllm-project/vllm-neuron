# SPDX-License-Identifier: Apache-2.0
"""Refuse the prefill buckets that vllm-neuron's blockwise MoE mapping gets wrong (vllm-project/vllm-neuron#338).

Why: ``vllm_neuron.functional.moe.moe_blockwise.build_blockwise_mapping`` (the routed-expert token mapping of every MoE
prefill step of this model) takes ``f_len = min(128, T // 16)`` and offsets each expert's rows by
``block_size // f_len``. For a step of T tokens with T < 2048, T % 16 == 0 and T / 16 not a power of two (for example
1,536 or 1,792), ``f_len`` does not divide the block size (128), and the kernel flow either fails at trace
(``NCC_INKI016``) or, with no error, puts tokens in other experts' blocks. Which of the two depends on T, the local
expert count and top_k: at TP 8, Qwen4-35B-A3B fails at 1,536 and 1,792, and Qwen3.8-Flash-Next gives wrong MoE
outputs. Every other T is correct: 16 * 2^k below 2048 and multiples of 2048 run the kernel with an exact offset, the
other T run the torch flow. A prefill step has the length of its bucket (prefill_sp keeps the MoE on all n tokens).

What changes: ``NeuronModelRunnerV2.load_model`` (the runner of this hybrid model). Before the original runs, when the served architecture is one of this package's, the runner's prefill buckets are checked and a
bad bucket raises ValueError (before the weights are loaded and before any graph is compiled). Other models and the
traced code are not touched: the graphs and the NEFF keys are unchanged.

The check applies only while the installed ``build_blockwise_mapping`` module still has both lines of #338. When
either line changed, one log line says the check is off.
"""

from __future__ import annotations

import functools
import inspect
import logging

log = logging.getLogger(__name__)

ISSUE = "https://github.com/vllm-project/vllm-neuron/issues/338"
_F_LEN_LINE = "f_len = min(128, total_tokens // 16)"
_OFFSET_LINE = "(block_size // f_len)"
_RUNNER = "vllm_neuron.vllm.worker.neuron_model_runner_v2"
_INSTALLED: list[bool] = []


def bad_buckets(buckets) -> list[int]:
    """The buckets T with T < 2048, T % 16 == 0 and T / 16 not a power of two."""
    out = []
    for t in buckets:
        t = int(t)
        q = t // 16
        if 16 <= t < 2048 and t % 16 == 0 and q & (q - 1):
            out.append(t)
    return out


def affected(source: str | None = None) -> bool:
    """True when the blockwise mapping module has both lines of #338 (``source``: that module's text, for tests)."""
    if source is None:
        from vllm_neuron.functional.moe import moe_blockwise

        source = inspect.getsource(moe_blockwise)
    return _F_LEN_LINE in source and _OFFSET_LINE in source


def check(buckets, architectures, ours, source: str | None = None) -> None:
    """Raise ValueError when ``architectures`` has one of ``ours`` and ``buckets`` has a bad bucket."""
    if not set(architectures or ()) & set(ours):
        return
    bad = bad_buckets(buckets)
    if not bad:
        return
    if not affected(source):
        log.warning("bucket_check: build_blockwise_mapping changed (%s), prefill buckets %s not refused", ISSUE, bad)
        return
    raise ValueError(
        f"qwen4_exp: prefill bucket(s) {bad} of num_batched_tokens_buckets {list(buckets)} are not supported. For a "
        f"prefill step of T < 2048 tokens with T / 16 not a power of two, vllm-neuron's build_blockwise_mapping fails "
        f"at trace or maps the MoE tokens to the wrong experts without an error ({ISSUE}). Use buckets of 16 * 2^k "
        f"tokens below 2048 (for example 128, 256, 512, 1024) and multiples of 2048, also for --max-num-batched-tokens "
        f"(it is the last default bucket).")


def _buckets_of(runner):
    buckets = getattr(runner, "num_batched_tokens_buckets", None)
    if buckets is None:
        buckets = getattr(getattr(runner, "neuron_config", None), "num_batched_tokens_buckets", None)
    return list(buckets or ())


def _wrap(cls, ours) -> None:
    original = cls.load_model
    if getattr(original, "_qwen4_exp_bucket_check", False):
        return

    @functools.wraps(original)
    def load_model(self, *args, **kwargs):
        archs = getattr(getattr(getattr(self, "vllm_config", None), "model_config", None), "architectures", None)
        check(_buckets_of(self), archs, ours)
        return original(self, *args, **kwargs)

    load_model._qwen4_exp_bucket_check = True
    cls.load_model = load_model


def install(ours) -> None:
    """Wrap ``NeuronModelRunnerV2.load_model`` once per process. ``ours``: this package's architecture names."""
    if _INSTALLED:
        return
    import importlib

    cls = getattr(importlib.import_module(_RUNNER), "NeuronModelRunnerV2", None)
    if cls is None or not callable(getattr(cls, "load_model", None)):
        raise RuntimeError(f"qwen4_exp bucket_check: {_RUNNER}.NeuronModelRunnerV2.load_model not found")
    _wrap(cls, tuple(ours))
    _INSTALLED.append(True)
