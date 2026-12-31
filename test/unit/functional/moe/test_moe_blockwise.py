# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.functional.moe import moe_blockwise


@pytest.mark.parametrize("tokens", [1024, 2048])
def test_aligned_flatten_rows_remain_eligible(monkeypatch, tokens):
    monkeypatch.setattr(moe_blockwise, "can_run_kernel", lambda _: True)
    assert moe_blockwise._can_use_indexed_flatten_kernel(
        T=tokens, tensor=torch.empty(tokens, 2), f_len=tokens // 16, block_size=128
    )


@pytest.mark.parametrize("tokens", [1536, 1792])
def test_unaligned_flatten_rows_use_torch(monkeypatch, tokens):
    # Make the CPU eligible for dispatch, but never launch an NKI kernel.
    monkeypatch.setattr(moe_blockwise, "can_run_kernel", lambda _: True)
    monkeypatch.setattr(moe_blockwise, "get_logical_nc_config", lambda: 2)

    def unexpected_kernel(**kwargs):
        pytest.fail("indexed_flatten rows do not divide the expert block")

    monkeypatch.setattr(
        moe_blockwise, "_build_blockwise_mapping_kernel", unexpected_kernel
    )
    affinities = torch.zeros(tokens, 2)
    affinities[::2, 0] = 1
    affinities[1::2, 1] = 1
    _, token_ids, experts, _ = moe_blockwise.build_blockwise_mapping(
        expert_affinities=affinities,
        num_local_experts=2,
        num_experts_per_token=1,
        block_size=128,
        moe_group=SimpleNamespace(
            rank_in_group_tensor=torch.zeros(1, dtype=torch.int32)
        ),
    )
    for expert in range(2):
        ids = token_ids.view(-1, 128)[experts == expert].flatten()
        assert ids[ids >= 0].tolist() == list(range(expert, tokens, 2))
