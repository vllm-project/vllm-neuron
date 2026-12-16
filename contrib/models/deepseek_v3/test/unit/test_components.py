# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-V3 MoE block against the HF ``DeepseekV3MoE`` block, on CPU ranks.

The tiny checkpoint has the router geometry of the pinned checkpoint
(``TINY_MOE_OVERRIDES`` in ``test/deepseek_v3_test_utils.py``): 8 of 64
routed experts for each token, chosen from the 4 best of 8 expert groups, a
sigmoid score, the fp32 correction bias for the choice, the normalization of
the top-k weights and the routed scaling factor. Each of 4 CPU ranks builds
the model of ``src/`` on the meta device and loads the MoE block of layer 1,
so each rank holds 16 routed experts (EP over the TP group) and a quarter of
the shared experts. The tests check, for 512 random tokens:

1. The router: every rank picks the same 8 experts for each token as the HF
   router (``DeepseekV3TopkRouter``), with the same weights. Both routers
   compute in fp32 from the same BF16 input, so the choice is the same. The
   tokens pick experts of every rank, and the group limit changes the choice
   of some tokens (their 8 best experts by biased score span more than 4
   groups).
2. The block output after the TP all-reduce passes the three-way check
   against the HF block in FP32 and in BF16.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/deepseek_v3/test/unit -v
"""

import functools
import importlib.util
import pathlib
import sys

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.utils.executor import MPExecutor


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_deepseek_v3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("deepseek_v3_test_utils")
_local_src.load("model")

LAYER = 1
NUM_TOKENS = 512
NUM_EXPERTS = utils.TINY_MOE_OVERRIDES["n_routed_experts"]
TOP_K = utils.TINY_MOE_OVERRIDES["num_experts_per_tok"]


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Set VLLM_NEURON_CPU_MODE=1 for the DeepSeek-V3 unit tests.")


@pytest.fixture(scope="module")
def moe_checkpoint(tmp_path_factory):
    return utils.write_tiny_checkpoint(
        str(tmp_path_factory.mktemp("deepseek_v3_tiny_moe")),
        overrides=utils.TINY_MOE_OVERRIDES,
    )


@pytest.fixture(scope="module")
def executor(moe_checkpoint):
    return MPExecutor(
        world_size=utils.TINY_TP,
        model_load=functools.partial(utils.tiny_moe_load, moe_checkpoint, LAYER, "cpu"),
        device="cpu",
    )


@pytest.fixture(scope="module")
def tokens():
    g = torch.Generator().manual_seed(42)
    hidden = utils.TINY_CONFIG["hidden_size"]
    return torch.randn(NUM_TOKENS, hidden, generator=g).to(torch.bfloat16)


def test_router_matches_hf(executor, moe_checkpoint, tokens):
    executor.dispatch("route", tokens)
    outputs = executor.collect(timeout=600)

    hf = utils.hf_moe(moe_checkpoint, LAYER, torch.bfloat16)
    with torch.no_grad():
        _, hf_weights, hf_ids = hf.gate(tokens)
    assert hf_weights.dtype == torch.float32
    # The dense weights hold the HF top-k weights at the chosen experts and
    # zero at every other expert.
    expected = torch.zeros(NUM_TOKENS, NUM_EXPERTS)
    expected.scatter_(1, hf_ids.to(torch.long), hf_weights)
    hf_ids = hf_ids.to(torch.long).sort(dim=-1).values

    for rank, (weights, ids) in enumerate(outputs):
        assert weights.shape == (NUM_TOKENS, NUM_EXPERTS), f"rank {rank}"
        assert weights.dtype == torch.float32, f"rank {rank}"
        torch.testing.assert_close(
            ids.to(torch.long).sort(dim=-1).values, hf_ids, rtol=0, atol=0
        )
        torch.testing.assert_close(weights, expected)
    # The tokens pick experts of every rank (rank r holds 16 experts from 16r).
    local = NUM_EXPERTS // utils.TINY_TP
    assert sorted((hf_ids.unique() // local).unique().tolist()) == list(
        range(utils.TINY_TP)
    )
    # Without the group limit, some tokens would pick other experts.
    with torch.no_grad():
        logits = tokens.float() @ hf.gate.weight.float().T
        biased = logits.sigmoid() + hf.gate.e_score_correction_bias.float()
    ungrouped = biased.topk(TOP_K, dim=-1).indices.sort(dim=-1).values
    changed = (ungrouped != hf_ids).any(dim=-1).sum().item()
    assert changed > 0, "the group limit changed no choice; the test is too weak"


def test_moe_block_matches_hf(executor, moe_checkpoint, tokens):
    executor.dispatch("moe", tokens)
    outputs = executor.collect(timeout=600)
    for rank in range(1, utils.TINY_TP):
        torch.testing.assert_close(outputs[rank], outputs[0], rtol=0, atol=0)

    references = {}
    for dtype in (torch.float32, torch.bfloat16):
        hf = utils.hf_moe(moe_checkpoint, LAYER, dtype)
        with torch.no_grad():
            references[dtype] = hf(tokens.to(dtype).unsqueeze(0))[0].float()
    assert_close_three_way(
        references[torch.float32],
        references[torch.bfloat16],
        outputs[0],
        "deepseek_v3_tiny_moe_block",
    )
