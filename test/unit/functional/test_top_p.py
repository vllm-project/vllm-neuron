# SPDX-License-Identifier: Apache-2.0
"""The top-p cut of the on-device sampler keeps the same tokens as vLLM."""

import pytest
import torch
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_neuron.functional.sampling import _top_p_filter


def kept(probs, p):
    return (_top_p_filter(probs, torch.tensor(p).unsqueeze(-1)) > 0).tolist()


@pytest.mark.parametrize(
    "probs, p, want",
    [
        # The token that crosses p stays.
        ([0.4, 0.3, 0.2, 0.1], 0.8, 3),
        ([0.5, 0.45, 0.05], 0.9, 2),
        # The mass before the third token is exactly p, so it goes.
        ([0.5, 0.25, 0.25], 0.75, 2),
        # One token alone has more than p.
        ([0.95, 0.03, 0.02], 0.9, 1),
        # Edge values of p.
        ([0.5, 0.3, 0.2], 0.0, 1),
        ([0.5, 0.3, 0.2], 1.0, 3),
    ],
)
def test_number_of_kept_tokens(probs, p, want):
    row = kept(torch.tensor([probs]), [p])[0]
    assert row == [i < want for i in range(len(probs))]


def test_each_row_uses_its_own_p():
    probs = torch.tensor([[0.4, 0.3, 0.2, 0.1]]).repeat(3, 1)
    assert [sum(row) for row in kept(probs, [0.3, 0.5, 0.95])] == [1, 2, 4]


def test_result_sums_to_one():
    out = _top_p_filter(torch.tensor([[0.5, 0.45, 0.05]]), torch.tensor([[0.9]]))
    torch.testing.assert_close(out, torch.tensor([[0.5, 0.45, 0.0]]) / 0.95)


@pytest.mark.parametrize("scale", [0.5, 2.0, 6.0])
def test_same_tokens_as_vllm(scale):
    generator = torch.Generator().manual_seed(0)
    logits = scale * torch.randn(256, 64, generator=generator)
    p = 0.05 + 0.9 * torch.rand(256, generator=generator)
    order = logits.sort(-1, descending=True)
    want = apply_top_k_top_p_pytorch(logits.clone(), None, p).gather(-1, order.indices)
    got = _top_p_filter(order.values.softmax(-1), p.unsqueeze(-1))
    assert torch.equal(got > 0, want > -float("inf"))
    torch.testing.assert_close(got, want.softmax(-1), atol=1e-5, rtol=1e-4)
