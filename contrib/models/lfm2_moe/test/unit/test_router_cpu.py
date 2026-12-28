# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests for the LFM2-MoE router and the expert combine.

The references are the HF ``Lfm2MoeSparseMoeBlock`` of transformers (router
and experts) and a float64 transcription of its router:
``sigmoid(logits)``, top-k on ``scores + expert_bias``, gather the unbiased
scores, then divide by their sum. The expert bias changes only the selection.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/lfm2_moe/test/unit/test_router_cpu.py -v
"""

import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_lfm2_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

H, E, TOP_K = 2048, 32, 4


def _route_reference(hidden, gate_weight, expert_bias):
    logits = hidden.double() @ gate_weight.double().t()
    scores = logits.sigmoid()
    _, idx = torch.topk(scores + expert_bias.double(), k=TOP_K, dim=-1)
    w = scores.gather(1, idx)
    return w / (w.sum(-1, keepdim=True) + 1e-20), idx


def test_route_matches_reference():
    lfm2_moe_route = _local_src.load("model").lfm2_moe_route

    torch.manual_seed(42)
    # fp32 inputs keep the float64 reference free of bf16 near-ties.
    hidden = torch.randn(64, H)
    gate = torch.randn(E, H) * 0.02
    # A strong bias forces a selection that differs from top-k of the scores.
    bias = torch.randn(E, dtype=torch.float32) * 0.5

    w, idx = lfm2_moe_route(hidden, gate, bias, TOP_K, True, 1.0)
    ref_w, ref_idx = _route_reference(hidden, gate, bias)

    assert w.shape == (64, TOP_K) and idx.shape == (64, TOP_K)
    # Compare the selected sets. The top-k order does not change the output.
    assert torch.equal(idx.sort(-1).values, ref_idx.sort(-1).values)
    order = idx.argsort(-1)
    ref_order = ref_idx.argsort(-1)
    torch.testing.assert_close(
        w.gather(1, order).double(),
        ref_w.gather(1, ref_order),
        rtol=1e-5,
        atol=1e-5,
    )
    ones = torch.ones(64, dtype=torch.float64)
    torch.testing.assert_close(w.double().sum(-1), ones, atol=1e-4, rtol=0)

    # The bias changes the selection for some tokens.
    unbiased = (hidden.double() @ gate.double().t()).sigmoid()
    _, unbiased_idx = torch.topk(unbiased, TOP_K)
    assert not torch.equal(unbiased_idx.sort(-1).values, ref_idx.sort(-1).values)


def test_dense_and_local_affinities_combine_matches_reference():
    """dense_affinities + local_experts_torch over all EP ranks equal the MoE sum."""
    model = _local_src.load("model")

    torch.manual_seed(42)
    t, e_l, inter = 4, 2, 64
    ranks = E // e_l
    hidden = torch.randn(t, H, dtype=torch.float64)
    gate = torch.randn(E, H, dtype=torch.float64) * 0.02
    bias = torch.randn(E, dtype=torch.float32) * 0.1
    w1 = torch.randn(E, inter, H, dtype=torch.float64) * 0.02
    w3 = torch.randn(E, inter, H, dtype=torch.float64) * 0.02
    w2 = torch.randn(E, H, inter, dtype=torch.float64) * 0.02

    ref_w, ref_idx = _route_reference(hidden, gate, bias)
    ref = torch.zeros(t, H, dtype=torch.float64)
    for tok in range(t):
        for k in range(TOP_K):
            e = int(ref_idx[tok, k])
            h = hidden[tok]
            ref[tok] += ref_w[tok, k] * (w2[e] @ (F.silu(w1[e] @ h) * (w3[e] @ h)))

    weights, idx = model.lfm2_moe_route(hidden, gate, bias, TOP_K, True, 1.0)
    dense = model.dense_affinities(weights, idx, E, torch.float64)
    out = torch.zeros_like(ref)
    for r in range(ranks):
        ids = list(range(r * e_l, (r + 1) * e_l))
        gate_up = torch.stack(
            [torch.stack([w1[e].t(), w3[e].t()], dim=1) for e in ids]
        )  # [E_L, H, 2, I]
        down = torch.stack([w2[e].t() for e in ids])  # [E_L, I, H]
        out += model.local_experts_torch(hidden, gate_up, down, dense[:, ids])
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-8)


def test_moe_math_matches_hf_sparse_moe_block():
    """Router and experts match the HF Lfm2MoeSparseMoeBlock (float64)."""
    from transformers import Lfm2MoeConfig
    from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeSparseMoeBlock

    model = _local_src.load("model")

    torch.manual_seed(42)
    hidden_size, inter, num_experts, top_k = 128, 64, 8, 2
    cfg = Lfm2MoeConfig(
        hidden_size=hidden_size,
        moe_intermediate_size=inter,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        norm_topk_prob=True,
        use_expert_bias=True,
        routed_scaling_factor=1.0,
    )
    hf = Lfm2MoeSparseMoeBlock(cfg).double().eval()
    with torch.no_grad():
        hf.gate.weight.copy_(torch.randn(num_experts, hidden_size) * 0.2)
        hf.experts.gate_up_proj.copy_(
            torch.randn(num_experts, 2 * inter, hidden_size) * 0.05
        )
        hf.experts.down_proj.copy_(torch.randn(num_experts, hidden_size, inter) * 0.05)
        hf.expert_bias.copy_(torch.randn(num_experts) * 0.3)

    hidden = torch.randn(6, hidden_size, dtype=torch.float64)
    with torch.no_grad():
        ref = hf(hidden.unsqueeze(0))[0]

    weights, idx = model.lfm2_moe_route(
        hidden, hf.gate.weight, hf.expert_bias, top_k, True, 1.0
    )
    dense = model.dense_affinities(weights, idx, num_experts, torch.float64)
    gate_w, up_w = hf.experts.gate_up_proj.chunk(2, dim=1)  # [E, I, H] each
    gate_up = torch.stack([gate_w.transpose(1, 2), up_w.transpose(1, 2)], dim=2)
    down = hf.experts.down_proj.transpose(1, 2)  # [E, I, H]
    got = model.local_experts_torch(hidden, gate_up, down, dense)
    # local_experts_torch accumulates the experts in FP32.
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-7)
