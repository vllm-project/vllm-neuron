# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""ERNIE 4.5 MoE CPU tests: model math against the transformers modules.

The references are the modules of ``transformers.models.ernie4_5_moe``, not
formulas written for this test:

- RMSNorm: ``Ernie4_5_MoeRMSNorm``.
- Interleaved RoPE: ``Ernie4_5_MoeRotaryEmbedding`` and
  ``apply_rotary_pos_emb``. The model permutes Q and K to the half-split
  layout of the Neuron kernels. The test checks that the rotated values and
  the Q.K scores do not change, at positions up to 4095 (the 4,096-token model
  length of the integration test).
- Router: ``Ernie4_5_MoeTopKRouter`` (FP32 softmax, the correction bias on
  the selection only, renormalized weights) against ``selection_bias_router``
  (``src/selection_bias_router.py``, the torch path that CPU mode runs) with
  the 3-part BF16 split of the FP32 router weight, at the real geometry
  (hidden size 2560, 64 experts, top-6).
- Routed and shared experts: ``Ernie4_5_MoeSparseMoeBlock`` against the sum
  of the 4 TP partial sums of the packed expert weights.

The last test checks the prefill KV cache write with padding slots (-1).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ernie4_5_moe/test/unit/test_reference_math.py -v
"""

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_ernie4_5_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

TP_SIZE = 4


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


def _hf_config(**overrides):
    from transformers import Ernie4_5_MoeConfig

    cfg = Ernie4_5_MoeConfig()
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_rmsnorm_matches_hf():
    from transformers.models.ernie4_5_moe.modeling_ernie4_5_moe import (
        Ernie4_5_MoeRMSNorm,
    )

    model = _local_src.load("model")
    hidden = 2560
    weight = (1.0 + 0.1 * torch.randn(hidden)).to(torch.bfloat16)
    x = torch.randn(16, hidden).to(torch.bfloat16)

    ours = model.Ernie45RMSNorm(hidden, 1e-5, torch.bfloat16)
    ref = Ernie4_5_MoeRMSNorm(hidden, eps=1e-5).to(torch.bfloat16)
    with torch.no_grad():
        ours.weight.copy_(weight)
        ref.weight.copy_(weight)
    torch.testing.assert_close(ours(x), ref(x), rtol=0, atol=0)


def test_rope_permutation_matches_hf_interleaved_rope():
    from transformers.models.ernie4_5_moe.modeling_ernie4_5_moe import (
        Ernie4_5_MoeRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    model = _local_src.load("model")
    cfg = _local_src.load("config").Ernie45MoeConfig()
    head_dim = cfg.head_dim
    positions = torch.tensor([0, 1, 7, 255, 1023, 1024, 2047, 2048, 4095])
    n_pos = len(positions)
    q = torch.randn(1, 5, n_pos, head_dim)
    k = torch.randn(1, 1, n_pos, head_dim)

    hf_rope = Ernie4_5_MoeRotaryEmbedding(_hf_config())
    cos_hf, sin_hf = hf_rope(q, positions[None, :])
    q_hf, k_hf = apply_rotary_pos_emb(q, k, cos_hf, sin_hf)

    # The model's tables in the half-split layout, and rotate-half RoPE on the
    # permuted channels, as the fused-RoPE kernels compute it.
    cos, sin = model.Ernie45RotaryEmbedding(cfg)(
        positions, device=torch.device("cpu"), dtype=torch.float32
    )
    perm = model.half_split_permutation(head_dim)
    assert perm.tolist() == list(range(0, head_dim, 2)) + list(range(1, head_dim, 2))

    def half_split_rope(x):
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + rotated * sin

    q_ours = half_split_rope(q[..., perm])
    k_ours = half_split_rope(k[..., perm])
    torch.testing.assert_close(q_ours, q_hf[..., perm], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_ours, k_hf[..., perm], rtol=1e-5, atol=1e-5)

    # Q and K use the same permutation, so the attention scores are the same
    # as the scores of the HF layout.
    scores_hf = q_hf @ k_hf.transpose(-1, -2)
    scores_ours = q_ours @ k_ours.transpose(-1, -2)
    torch.testing.assert_close(scores_ours, scores_hf, rtol=1e-4, atol=1e-3)


def test_router_matches_hf():
    from transformers.models.ernie4_5_moe.modeling_ernie4_5_moe import (
        Ernie4_5_MoeTopKRouter,
    )

    router = _local_src.load("selection_bias_router")
    model = _local_src.load("model")
    hf_cfg = _hf_config()
    num_tokens, hidden, n_exp, top_k = 256, 2560, 64, 6
    h = (torch.rand(num_tokens, hidden) * 2 - 1).to(torch.bfloat16)
    w_router = torch.randn(n_exp, hidden) * 0.02
    # A large bias changes the selection, so the test sees a bias that leaks
    # into the weights.
    bias = torch.randn(n_exp) * 0.05

    hf_router = Ernie4_5_MoeTopKRouter(hf_cfg)
    with torch.no_grad():
        hf_router.weight.copy_(w_router)
        hf_router.moe_statics.e_score_correction_bias.copy_(bias[None, :])
    # FP32 hidden states with BF16 values: HF then returns FP32 weights.
    logits_hf, weights_hf, idx_hf = hf_router(h.float())

    parts = model.split_router_weight_kernel([w_router], rank=0)
    aff, idx, logits = router.selection_bias_router(
        h, parts, bias, top_k, hf_cfg.moe_norm_min, model.ROUTER_WEIGHT_PARTS, True
    )
    assert aff.dtype == torch.float32 and aff.shape == (num_tokens, n_exp)
    assert idx.dtype == torch.int32 and idx.shape == (num_tokens, top_k)
    torch.testing.assert_close(logits, logits_hf, rtol=1e-5, atol=1e-6)

    # The selection must match HF for every token whose top-k margin is
    # larger than the logit error.
    probs = torch.softmax(logits_hf, dim=-1) + bias
    top = torch.topk(probs, top_k + 1, dim=-1).values
    clear = (top[:, top_k - 1] - top[:, top_k]) > 1e-6
    assert clear.float().mean() > 0.9
    assert torch.equal(idx.long()[clear].sort(-1).values, idx_hf[clear].sort(-1).values)
    dense_hf = torch.zeros(num_tokens, n_exp).scatter(-1, idx_hf, weights_hf)
    torch.testing.assert_close(aff[clear], dense_hf[clear], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        aff.sum(-1), torch.ones(num_tokens), rtol=1e-5, atol=1e-5
    )

    # Without the bias, the selection is different for some tokens.
    _, idx_nobias = torch.topk(torch.softmax(logits_hf, -1), top_k, -1)
    assert not torch.equal(idx_nobias.sort(-1).values, idx_hf.sort(-1).values)


def test_sparse_moe_block_matches_hf_across_tp_shards():
    from transformers.models.ernie4_5_moe.modeling_ernie4_5_moe import (
        Ernie4_5_MoeSparseMoeBlock,
    )

    router = _local_src.load("selection_bias_router")
    model = _local_src.load("model")
    hidden, n_exp, top_k, moe_inter = 1024, 16, 4, 256
    hf_cfg = _hf_config(
        hidden_size=hidden,
        moe_num_experts=n_exp,
        moe_k=top_k,
        moe_intermediate_size=moe_inter,
        moe_num_shared_experts=2,
    )
    block = Ernie4_5_MoeSparseMoeBlock(copy.deepcopy(hf_cfg)).float()
    with torch.no_grad():
        for param in block.parameters():
            param.copy_(torch.randn_like(param) * 0.05)
    x = (torch.rand(64, hidden) * 2 - 1).to(torch.bfloat16).float()
    with torch.no_grad():
        ref = block(x[None]).reshape(64, hidden)

    # The hub layout of the experts: per-expert gate, up ([I, H]) and down
    # ([H, I]) weights.
    gate_up = block.experts.gate_up_proj.detach()
    gates = [gate_up[e, :moe_inter] for e in range(n_exp)]
    ups = [gate_up[e, moe_inter:] for e in range(n_exp)]
    downs = [block.experts.down_proj.detach()[e] for e in range(n_exp)]
    shared = block.shared_experts

    parts = model.split_router_weight_kernel([block.gate.weight.detach()], rank=0)
    bias = block.gate.moe_statics.e_score_correction_bias.detach().reshape(-1)
    aff, _ = router.selection_bias_router(
        x.to(torch.bfloat16),
        parts,
        bias,
        top_k,
        hf_cfg.moe_norm_min,
        model.ROUTER_WEIGHT_PARTS,
    )

    i_r = moe_inter // TP_SIZE
    s_r = 2 * moe_inter // TP_SIZE
    out = torch.zeros(64, hidden)
    for rank in range(TP_SIZE):
        gu = model.pack_expert_gate_up(gates + ups, rank, TP_SIZE, n_exp, i_r)
        dn = model.pack_expert_down(downs, rank, TP_SIZE, i_r)
        out += model.torch_routed_experts(x, gu, dn, aff)
        rows = slice(rank * s_r, (rank + 1) * s_r)
        g = shared.gate_proj.weight.detach()[rows]
        u = shared.up_proj.weight.detach()[rows]
        d = shared.down_proj.weight.detach()[:, rows]
        out += (F.silu(x @ g.T) * (x @ u.T)) @ d.T
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_prefill_kv_write_sends_padding_to_null_block():
    """A padding slot (-1) must not write into the last KV block.

    ``slot // block_size`` maps -1 to block -1, the last block, which then
    holds the K/V of a padding token. The model maps the slots through
    ``paged_slot_indices``, which sends -1 to the null block (block 0).
    """
    model = _local_src.load("model")
    num_blocks, nkh, block_size, head_dim, real, pad = 4, 2, 8, 16, 12, 4
    attn = SimpleNamespace(
        k_cache=torch.zeros(num_blocks, nkh, block_size, head_dim),
        v_cache=torch.zeros(num_blocks, nkh, block_size, head_dim),
        num_key_value_heads_per_rank=nkh,
        head_dim=head_dim,
    )
    k = torch.randn(nkh, real + pad, head_dim)
    v = torch.randn(nkh, real + pad, head_dim)
    # The real tokens go to blocks 1 and 2. Block 3 stays free.
    slots = torch.cat(
        [torch.arange(block_size, block_size + real), torch.full((pad,), -1)]
    )
    model.Ernie45Attention._write_kv_cache(attn, k, v, slots, block_size)

    assert not attn.k_cache[3].any(), "a padding token wrote into the last block"
    assert not attn.v_cache[3].any(), "a padding token wrote into the last block"
    for t in range(real):
        block, pos = divmod(block_size + t, block_size)
        torch.testing.assert_close(attn.k_cache[block, :, pos], k[:, t])
        torch.testing.assert_close(attn.v_cache[block, :, pos], v[:, t])
