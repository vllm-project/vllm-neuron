# SPDX-License-Identifier: Apache-2.0
"""MTP: prefill warm-up rows with their own block IDs (host only).

``NeuronModelRunnerV2._build_prefill_synthetic_inputs`` puts the synthetic request in slot 0, which holds no blocks.
So its kernel block rows are all PAD (-1) (``build_kernel_block_rows``) and its KV writes go to the null block 0
(``build_slot_mapping`` reads the zero-padded raw rows). With MTP the draft graph of the same bucket then runs its
K - 1 one-token steps at the positions after the chunk: ``mtp.compute_slot_mapping`` maps them to -1 (the block id is
the sentinel), so both steps are padding rows. On the attention_tkg decode path (qsa_decode_tkg) a padding row gets an
all -1 kernel table whose output is not used in the target; in the draft graph it IS used: it feeds the next draft
token's argmax, whose index then addresses the logits, and the warm-up faults (NRT_EXEC_OOB). A serving prefill row
always holds the blocks of its positions; only the warm-up row does not.

The runner's own decode warm-up already avoids this (``_build_decode_synthetic_inputs`` runs inside
``request_state.synthetic_block_rows``). This module does the same for the prefill warm-up: while ``warmup_prefill``
runs, ``_build_prefill_synthetic_inputs`` is called inside ``synthetic_block_rows(slot 0, num_kv_blocks)``. The rows
are restored on exit, as for decode. Values only: shapes, dtypes and every traced graph are unchanged.

On by default; ``QWEN4_EXP_MTP_WARMUP_BLOCKS=0`` turns it off (read at import). Only the warm-up path is touched (a
flag set by ``warmup_prefill``); graph extraction / capture keep the original inputs.
"""

from __future__ import annotations

import functools
import os
import threading

import numpy as np

ENABLED = os.environ.get("QWEN4_EXP_MTP_WARMUP_BLOCKS", "1") != "0"
_STATE = threading.local()
_ORIG: dict = {}


def _in_warmup() -> bool:
    return getattr(_STATE, "depth", 0) > 0


def wrap_runner_class(cls) -> None:
    """Wrap ``cls.warmup_prefill`` (flag) and ``cls._build_prefill_synthetic_inputs`` (block rows). Idempotent; the
    order relative to platform_compat's own ``warmup_prefill`` wrapper does not matter: the flag is set around every
    call of whichever is outermost."""
    if getattr(cls._build_prefill_synthetic_inputs, "_qwen4_exp_warmup_blocks", False):
        return
    orig_build = cls._build_prefill_synthetic_inputs
    orig_warm = cls.warmup_prefill

    @functools.wraps(orig_warm)
    def warmup_prefill(self, *a, **k):
        _STATE.depth = getattr(_STATE, "depth", 0) + 1
        try:
            return orig_warm(self, *a, **k)
        finally:
            _STATE.depth -= 1

    @functools.wraps(orig_build)
    def _build_prefill_synthetic_inputs(self, bucket_size=None, kv_segment_size=None, device=None):
        cfg = getattr(self, "_kv_cache_config", None)
        if not _in_warmup() or cfg is None:
            return orig_build(self, bucket_size, kv_segment_size, device)
        with self.request_state.synthetic_block_rows(np.zeros(1, dtype=np.int32), cfg.num_blocks):
            return orig_build(self, bucket_size, kv_segment_size, device)

    warmup_prefill._qwen4_exp_warmup_blocks = True
    _build_prefill_synthetic_inputs._qwen4_exp_warmup_blocks = True
    _ORIG[(cls, "warmup_prefill")] = orig_warm
    _ORIG[(cls, "_build_prefill_synthetic_inputs")] = orig_build
    cls.warmup_prefill = warmup_prefill
    cls._build_prefill_synthetic_inputs = _build_prefill_synthetic_inputs


def install() -> bool:
    """Wrap the V2 runner class when the switch is on (idempotent)."""
    if not ENABLED:
        return False
    from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2

    wrap_runner_class(NeuronModelRunnerV2)
    return True
