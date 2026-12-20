# SPDX-License-Identifier: Apache-2.0
"""Regression tests for async speculative decoding correctness fixes in NeuronModelRunner."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner


def _make_minimal_runner(max_num_reqs: int = 8, num_spec: int = 7) -> NeuronModelRunner:
    r = NeuronModelRunner.__new__(NeuronModelRunner)
    r.max_num_reqs = max_num_reqs
    r.speculative_config = SimpleNamespace(num_speculative_tokens=num_spec)
    r.async_execution_buffer = {}
    r.use_async_scheduling = True
    r.device = torch.device("cpu")
    r.requests = {}
    r._async_spec_transition_full_draft_cache = {}
    r._draft_token_ids = None
    r._prefill_draft_tokens_cpu = None
    return r


def test_get_valid_sampled_token_count_uses_per_slot_prev_drafts():
    """Variable draft counts must return 1 + d_i per slot so _update_states does not jump positions."""
    r = _make_minimal_runner(max_num_reqs=6, num_spec=7)
    r.async_execution_buffer["prev_num_draft_tokens_list"] = [2, 1, 0, 2]
    counts = r._get_valid_sampled_token_count()
    assert counts == [3, 2, 1, 3, 8, 8]


def test_get_valid_sampled_token_count_fallback_when_unset():
    """Without prev_num_draft_tokens_list, falls back to [1 + num_spec] * max_num_reqs."""
    r = _make_minimal_runner(max_num_reqs=4, num_spec=5)
    assert r._get_valid_sampled_token_count() == [6, 6, 6, 6]


def test_prefill_transition_cache_prefers_cpu_materialized_drafts():
    """_cache_async_spec_transition_drafts consumes _prefill_draft_tokens_cpu and clears it."""
    r = _make_minimal_runner(max_num_reqs=4, num_spec=3)
    r._uses_async_spec_transition_cache = lambda: True
    r._draft_token_ids = torch.full((2, 4), 99, dtype=torch.int32)
    r._prefill_draft_tokens_cpu = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32
    )

    r._cache_async_spec_transition_drafts(["req-a", "req-b"])

    assert r._prefill_draft_tokens_cpu is None
    assert torch.equal(
        r._async_spec_transition_full_draft_cache["req-a"],
        torch.tensor([10, 11, 12, 13], dtype=torch.int32),
    )
    assert torch.equal(
        r._async_spec_transition_full_draft_cache["req-b"],
        torch.tensor([20, 21, 22, 23], dtype=torch.int32),
    )


def test_get_cached_transition_draft_pieces_slices_variable_draft_counts():
    """Cached transition drafts slice cleanly to 1 + d_i per request."""
    r = _make_minimal_runner(max_num_reqs=4, num_spec=3)
    r._async_spec_transition_full_draft_cache = {
        "req-a": torch.tensor([10, 11, 12, 13], dtype=torch.int32),
        "req-b": torch.tensor([20, 21, 22, 23], dtype=torch.int32),
    }
    res = r._get_cached_transition_draft_pieces(["req-a", "req-b"], [2, 0])
    assert res is not None
    full_flat, drafts_flat = res
    assert full_flat.tolist() == [10, 11, 12, 20]
    assert drafts_flat.tolist() == [11, 12]
