# SPDX-License-Identifier: Apache-2.0
"""Unit tests for logprobs under async scheduling in NeuronModelRunner.

Under async scheduling, on-device sampling defers materialization of
``sampled_token_ids`` to ``AsyncNeuronModelRunnerOutput.get_output()``.
When a request asks for logprobs (``max_num_logprobs is not None``) and
the model returns ``_on_device_logits``, ``get_output()`` must materialize
those logits and populate ``model_runner_output.logprobs`` using the actual
sampled token IDs; when no request asks for logprobs, ``_on_device_logits``
must not be touched.

    pytest test/unit/vllm/test_async_logprobs.py
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.sample.sampler import Sampler

from vllm_neuron.vllm.worker import neuron_model_runner as nmr


class _SpyTensor:
    """Tensor wrapper that records whether ``.to("cpu")`` or ``.cpu()`` was called."""

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor
        self.to_cpu_calls = 0

    @property
    def shape(self):
        return self._t.shape

    @property
    def ndim(self):
        return self._t.ndim

    def to(self, *args, **kwargs):
        if args and str(args[0]) == "cpu" or kwargs.get("device") == "cpu":
            self.to_cpu_calls += 1
        return self._t.to(*args, **kwargs)

    def cpu(self):
        self.to_cpu_calls += 1
        return self._t.cpu()


def _make_runner(logprobs_mode: str = "raw_logprobs"):
    recorded = []

    def _update(sampled_token_ids, snapshot_req_ids=None):
        recorded.append((sampled_token_ids, snapshot_req_ids))

    runner = SimpleNamespace(
        sampler=Sampler(logprobs_mode=logprobs_mode),
        _update_batch_state_with_samples=_update,
        recorded=recorded,
    )
    return runner


def _make_output(req_ids: list[str], sampled_tensor: torch.Tensor) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
        sampled_token_ids=sampled_tensor,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[None] * len(req_ids),
    )


def test_async_logprobs_populated_for_actual_sampled_tokens():
    # Pick non-argmax sampled tokens to verify logprobs use the actual
    # on-device sampled token IDs rather than re-sampling on CPU.
    logits = torch.tensor(
        [
            [5.0, 1.0, 2.0, -1.0, 0.5],  # argmax=0, sampled=2
            [-2.0, 4.0, 0.0, 3.0, 1.0],  # argmax=1, sampled=3
        ],
        dtype=torch.float32,
    )
    sampled = torch.tensor([2, 3], dtype=torch.int32)
    req_ids = ["r0", "r1"]
    runner = _make_runner("raw_logprobs")
    mro = _make_output(req_ids, sampled)

    async_out = nmr.AsyncNeuronModelRunnerOutput(
        model_runner_output=mro,
        model_runner=runner,
        on_device_logits=logits,
        max_num_logprobs=3,
    )
    out = async_out.get_output()

    assert out.sampled_token_ids == [[2], [3]]
    assert out.logprobs is not None

    with torch.compiler.set_stance("force_eager"):
        expected_lp = Sampler.compute_logprobs(logits)
        expected = Sampler.gather_logprobs(
            expected_lp, 3, token_ids=torch.tensor([2, 3], dtype=torch.int64)
        ).tolists()
    assert out.logprobs.logprob_token_ids.tolist() == expected.logprob_token_ids.tolist()
    assert out.logprobs.sampled_token_ranks.tolist() == expected.sampled_token_ranks.tolist()
    for got_row, exp_row in zip(
        out.logprobs.logprobs.tolist(), expected.logprobs.tolist()
    ):
        assert got_row == pytest.approx(exp_row, abs=1e-5)

    # Second call (idempotent) keeps the computed logprobs.
    out2 = async_out.get_output()
    assert out2.logprobs is out.logprobs


def test_async_logprobs_zero_returns_chosen_token_only():
    logits = torch.tensor([[1.0, 3.0, 0.0, -1.0]], dtype=torch.float32)
    sampled = torch.tensor([0], dtype=torch.int32)
    runner = _make_runner("raw_logprobs")
    mro = _make_output(["r0"], sampled)

    async_out = nmr.AsyncNeuronModelRunnerOutput(
        model_runner_output=mro,
        model_runner=runner,
        on_device_logits=logits,
        max_num_logprobs=0,
    )
    out = async_out.get_output()

    assert out.logprobs is not None
    assert out.logprobs.logprob_token_ids == [[0]]
    assert len(out.logprobs.logprobs[0]) == 1
    assert out.logprobs.sampled_token_ranks == [2]


def test_async_logprobs_none_does_not_materialize_logits():
    logits = _SpyTensor(torch.zeros((2, 5), dtype=torch.float32))
    sampled = torch.tensor([1, 2], dtype=torch.int32)
    runner = _make_runner("raw_logprobs")
    mro = _make_output(["r0", "r1"], sampled)

    async_out = nmr.AsyncNeuronModelRunnerOutput(
        model_runner_output=mro,
        model_runner=runner,
        on_device_logits=logits,
        max_num_logprobs=None,
    )
    out = async_out.get_output()

    assert out.logprobs is None
    assert logits.to_cpu_calls == 0


def test_async_logprobs_slices_padded_batch_and_3d_logits():
    # Batch padded from 1 real request to 4 rows, with [bs, 1, vocab] shape.
    logits = torch.randn((4, 1, 8), dtype=torch.float32)
    sampled = torch.tensor([5, 0, 0, 0], dtype=torch.int32)
    runner = _make_runner("raw_logprobs")
    mro = _make_output(["r0"], sampled)

    async_out = nmr.AsyncNeuronModelRunnerOutput(
        model_runner_output=mro,
        model_runner=runner,
        on_device_logits=logits,
        max_num_logprobs=2,
    )
    out = async_out.get_output()

    assert out.logprobs is not None
    assert len(out.logprobs.logprob_token_ids) == 1
    assert out.logprobs.logprob_token_ids[0][0] == 5
    assert len(out.logprobs.logprob_token_ids[0]) == 3


def test_async_logprobs_raw_logits_mode():
    logits = torch.tensor([[2.0, 5.0, -1.0, 0.0]], dtype=torch.bfloat16)
    sampled = torch.tensor([1], dtype=torch.int32)
    runner = _make_runner("raw_logits")
    mro = _make_output(["r0"], sampled)

    async_out = nmr.AsyncNeuronModelRunnerOutput(
        model_runner_output=mro,
        model_runner=runner,
        on_device_logits=logits,
        max_num_logprobs=2,
    )
    out = async_out.get_output()

    assert out.logprobs is not None
    assert out.logprobs.logprobs[0][0] == pytest.approx(5.0, abs=1e-3)


def test_async_logprobs_all_partial_prefill_returns_none():
    logits = _SpyTensor(torch.zeros((1, 5), dtype=torch.float32))
    sampled = torch.tensor([1], dtype=torch.int32)
    runner = _make_runner("raw_logprobs")
    mro = _make_output(["r0"], sampled)

    async_out = nmr.AsyncNeuronModelRunnerOutput(
        model_runner_output=mro,
        model_runner=runner,
        partial_prefill_req_ids={"r0"},
        on_device_logits=logits,
        max_num_logprobs=2,
    )
    out = async_out.get_output()

    assert out.sampled_token_ids == [[]]
    assert out.logprobs is None
    assert logits.to_cpu_calls == 0


def test_async_logprobs_skip_emit_returns_none():
    logits = _SpyTensor(torch.zeros((1, 5), dtype=torch.float32))
    sampled = torch.tensor([1], dtype=torch.int32)
    runner = _make_runner("raw_logprobs")
    mro = _make_output(["r0"], sampled)

    async_out = nmr.AsyncNeuronModelRunnerOutput(
        model_runner_output=mro,
        model_runner=runner,
        on_device_logits=logits,
        max_num_logprobs=2,
    )
    async_out._skip_emit = True
    out = async_out.get_output()

    assert out.sampled_token_ids == [[]]
    assert out.logprobs is None
    assert logits.to_cpu_calls == 0
