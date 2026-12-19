# SPDX-License-Identifier: Apache-2.0
"""Regression tests for resumed preempted requests in NeuronModelRunner.

When a decoding request is preempted and resumed with chunked prefill,
``num_tokens = num_prompt_tokens + len(output_token_ids)`` exceeds
``num_prompt_tokens``. For resumed chunks past ``num_prompt_tokens``:

1. ``_get_partial_prefill_req_ids`` must compare against ``num_tokens`` so
   intermediate resumed chunks discard their sampled tokens (avoiding
   ``AsyncScheduler`` ``num_output_placeholders`` underflow).
2. ``_create_padded_inputs`` must pad when ``num_scheduled_tokens_padded >
   num_scheduled_tokens`` even after ``num_computed_tokens >= num_prompt_tokens``
   (avoiding unpadded tensors like 610 hitting ``fail_on_recompile``).
3. ``_is_decode_row`` must require ``num_computed >= num_tokens - 1`` so a
   resumed prefill chunk past ``num_prompt_tokens`` is not misclassified as
   decode.
"""

from types import SimpleNamespace

import numpy as np
import torch

from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner


def _make_runner(req_specs):
    """Build a minimal NeuronModelRunner stub."""
    runner = object.__new__(NeuronModelRunner)
    requests = {}
    req_ids = []
    req_id_to_index = {}
    num_computed_tokens_cpu = []
    for idx, (req_id, num_prompt, num_output, num_computed) in enumerate(req_specs):
        requests[req_id] = SimpleNamespace(
            num_prompt_tokens=num_prompt,
            num_tokens=num_prompt + num_output,
            num_computed_tokens=num_computed,
        )
        req_ids.append(req_id)
        req_id_to_index[req_id] = idx
        num_computed_tokens_cpu.append(num_computed)
    runner.requests = requests
    runner.input_batch = SimpleNamespace(
        req_ids=req_ids,
        req_id_to_index=req_id_to_index,
        num_computed_tokens_cpu=num_computed_tokens_cpu,
    )
    return runner


def test_normal_prefill_chunks():
    runner = _make_runner(
        [
            ("mid", 4096, 0, 0),
            ("final", 4096, 0, 2048),
        ]
    )
    sched = SimpleNamespace(num_scheduled_tokens={"mid": 2048, "final": 2048})
    partial = runner._get_partial_prefill_req_ids(sched, ["mid", "final"])
    assert partial == {"mid"}


def test_resumed_preempted_prefill_past_prompt_tokens_is_discarded():
    """Exact C24 crash case 1: resumed chunk past num_prompt_tokens but < num_tokens."""
    runner = _make_runner(
        [
            ("resumed_mid", 96000, 2500, 96000),
            ("resumed_final", 96000, 2500, 98048),
        ]
    )
    sched = SimpleNamespace(
        num_scheduled_tokens={"resumed_mid": 2048, "resumed_final": 452}
    )
    partial = runner._get_partial_prefill_req_ids(
        sched, ["resumed_mid", "resumed_final"]
    )
    assert partial == {"resumed_mid"}


def test_decode_sync_and_async_not_discarded():
    runner = _make_runner(
        [
            ("sync_dec", 1000, 50, 1049),
            ("async_dec", 1000, 50, 1050),
        ]
    )
    sched = SimpleNamespace(num_scheduled_tokens={"sync_dec": 1, "async_dec": 1})
    partial = runner._get_partial_prefill_req_ids(sched, ["sync_dec", "async_dec"])
    assert partial == set()


def test_resumed_preempted_chunk_gets_padded_to_bucket():
    """Exact C24 crash case 2: 610-token resumed tail past num_prompt_tokens pads to 1024."""
    runner = _make_runner([("resumed_tail", 96000, 2658, 98048)])
    sched = SimpleNamespace(
        num_scheduled_tokens={"resumed_tail": 610},
        num_scheduled_tokens_padded={"resumed_tail": 1024},
    )
    input_ids = torch.arange(610, dtype=torch.int32)
    positions = torch.arange(98048, 98048 + 610, dtype=torch.long)
    padded_ids, padded_pos, _, pad_map = runner._create_padded_inputs(
        input_ids,
        positions,
        sched,
        ["resumed_tail"],
        np.array([1024]),
    )
    assert padded_ids.shape == (1024,)
    assert padded_pos.shape == (1024,)
    assert pad_map == {"resumed_tail": 414}


def test_is_decode_row_false_for_resumed_prefill_past_prompt():
    runner = _make_runner(
        [
            ("resumed_tail", 96000, 2658, 98048),
            ("sync_dec", 1000, 50, 1049),
            ("async_dec", 1000, 50, 1050),
        ]
    )
    assert runner._is_decode_row(0) is False
    assert runner._is_decode_row(1) is True
    assert runner._is_decode_row(2) is True
