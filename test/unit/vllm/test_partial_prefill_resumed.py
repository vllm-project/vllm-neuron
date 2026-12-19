# SPDX-License-Identifier: Apache-2.0
"""Regression tests for _get_partial_prefill_req_ids on resumed preempted requests.

When a decoding request is preempted and resumed with chunked prefill,
``num_tokens = num_prompt_tokens + len(output_token_ids)`` exceeds
``num_prompt_tokens``. Intermediate resumed chunks past ``num_prompt_tokens``
still satisfy ``num_computed + num_scheduled < num_tokens`` and MUST be
treated as partial prefills so their sampled tokens are discarded (matching
``Scheduler._update_after_schedule``'s ``is_prefill_chunk`` check and upstream
``GPUModelRunner``). Otherwise ``AsyncScheduler._update_request_with_output``
underflows ``request.num_output_placeholders`` and crashes EngineCore.
"""

from types import SimpleNamespace

from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner


def _make_runner(req_specs):
    """Build a minimal NeuronModelRunner stub for _get_partial_prefill_req_ids."""
    runner = object.__new__(NeuronModelRunner)
    requests = {}
    req_id_to_index = {}
    num_computed_tokens_cpu = []
    for idx, (req_id, num_prompt, num_output, num_computed) in enumerate(req_specs):
        requests[req_id] = SimpleNamespace(
            num_prompt_tokens=num_prompt,
            num_tokens=num_prompt + num_output,
        )
        req_id_to_index[req_id] = idx
        num_computed_tokens_cpu.append(num_computed)
    runner.requests = requests
    runner.input_batch = SimpleNamespace(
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
    """Exact C24 crash case: resumed chunk past num_prompt_tokens but < num_tokens."""
    runner = _make_runner(
        [
            # Prompt 96000, generated 2500 before preemption -> num_tokens = 98500.
            # Prefix hit 96000 + chunk 2048 = 98048 < 98500 -> MUST discard.
            ("resumed_mid", 96000, 2500, 96000),
            # Final resumed chunk: 98048 + 452 == 98500 -> MUST emit.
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
