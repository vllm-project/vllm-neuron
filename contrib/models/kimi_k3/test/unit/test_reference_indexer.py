# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer of the streaming reference (``kimi_k3_test_utils``) against brute force.

``index_logits`` / ``index_select`` / ``ReferenceDSAIndexer.project`` and the
attention mask that ``attach_indexer`` installs are checked on small random
tensors against plain Python loops over queries, keys and heads. CPU only;
needs neither a checkpoint nor ``src/``.
"""

import math
import sys
from pathlib import Path
from typing import ClassVar

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kimi_k3_test_utils as ref


def _brute_logits(q, k, w, past):
    """``L[m, n] = sum_h relu(q[m, h] . k[n]) * w[m, h]`` for visible ``n``, else -inf."""
    m_count, heads, dim = q.shape
    out = torch.full((m_count, k.shape[0]), float("-inf"), dtype=torch.float64)
    for m in range(m_count):
        for n in range(k.shape[0]):
            if n > past + m:
                continue
            total = 0.0
            for h in range(heads):
                dot = sum(float(q[m, h, d]) * float(k[n, d]) for d in range(dim))
                total += max(dot, 0.0) * float(w[m, h])
            out[m, n] = total
    return out


def _brute_select(logits, topk):
    sel = torch.zeros(logits.shape, dtype=torch.bool)
    for m in range(logits.shape[0]):
        visible = [n for n in range(logits.shape[1]) if math.isfinite(float(logits[m, n]))]
        keep = sorted(visible, key=lambda n: -float(logits[m, n]))[:topk]
        sel[m, keep] = True
    return sel


@pytest.mark.parametrize("past, m_count, topk", [(0, 12, 5), (0, 12, 64), (9, 3, 4), (20, 1, 7)])
def test_logits_and_selection_match_brute_force(past, m_count, topk):
    gen = torch.Generator().manual_seed(past * 100 + m_count + topk)
    heads, dim = 3, 8
    q = torch.randn(m_count, heads, dim, generator=gen, dtype=torch.float64)
    k = torch.randn(past + m_count, dim, generator=gen, dtype=torch.float64)
    w = torch.randn(m_count, heads, generator=gen, dtype=torch.float64)
    got = ref.index_logits(q, k, w.float(), past)
    want = _brute_logits(q, k, w.float(), past)
    finite = torch.isfinite(want)
    assert torch.equal(torch.isfinite(got), finite)
    torch.testing.assert_close(got[finite].double(), want[finite], rtol=1e-5, atol=1e-5)
    sel = ref.index_select(got, topk)
    assert torch.equal(sel, _brute_select(want, topk))
    visible = finite.sum(-1)
    assert torch.equal(sel.sum(-1), torch.clamp(visible, max=topk))
    assert not bool((sel & ~finite).any())


def test_selection_is_strictly_sparse_beyond_topk():
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(40, 2, 4, generator=gen)
    k = torch.randn(40, 4, generator=gen)
    w = torch.rand(40, 2, generator=gen)
    sel = ref.index_select(ref.index_logits(q, k, w, 0), 16)
    stats = ref.DSAStats()
    stats.add(sel, 1 + torch.arange(40), 16)
    assert stats.sparse_rows == 40 - 16
    assert stats.max_selected_sparse == 16 and stats.min_dropped_sparse == 1


def test_project_matches_formulas():
    torch.manual_seed(0)
    hidden, q_lora_rank, heads, dim, eps = 16, 12, 4, 8, 1e-5
    idx = ref.ReferenceDSAIndexer(hidden, q_lora_rank, heads, dim, topk=4, eps=eps)
    with torch.no_grad():
        idx.k_norm.weight.normal_()
        idx.k_norm.bias.normal_()
    h = torch.randn(5, hidden)
    q_lora = torch.randn(5, q_lora_rank)
    q, k, w = idx.project(h, q_lora)
    with torch.no_grad():
        assert torch.equal(q, (q_lora @ idx.wq_b.weight.t()).view(5, heads, dim))
        x = h @ idx.wk.weight.t()
        mean = x.mean(-1, keepdim=True)
        var = ((x - mean) ** 2).mean(-1, keepdim=True)
        want_k = (x - mean) / torch.sqrt(var + eps) * idx.k_norm.weight + idx.k_norm.bias
        torch.testing.assert_close(k, want_k, rtol=1e-5, atol=1e-5)
        want_w = (h @ idx.weights_proj.weight.t()) * heads**-0.5 * dim**-0.5
        torch.testing.assert_close(w, want_w, rtol=1e-6, atol=1e-6)


def test_bf16_head_gate_rounds_before_the_softmax_scale():
    torch.manual_seed(1)
    idx = ref.ReferenceDSAIndexer(16, 12, 4, 8, topk=4, eps=1e-5).to(torch.bfloat16)
    h = torch.randn(3, 16, dtype=torch.bfloat16)
    _, _, w = idx.project(h, torch.randn(3, 12, dtype=torch.bfloat16))
    gate = (h @ idx.weights_proj.weight.t()) * 4**-0.5  # bf16 product
    assert w.dtype == torch.float32
    assert torch.equal(w, gate.float() * 8**-0.5)


class _Attn(torch.nn.Module):
    """Stand-in for KimiMLAAttention: records the mask it receives."""

    def __init__(self, hidden, q_lora_rank):
        super().__init__()
        self.layer_idx = 0
        self.q_a_proj = torch.nn.Linear(hidden, q_lora_rank, bias=False)
        self.q_a_layernorm = torch.nn.Identity()
        self.seen = []

    def forward(self, hidden_states=None, attention_mask=None, past_key_values=None, **kwargs):
        self.seen.append(attention_mask)
        return hidden_states


class _Cache:
    pass


class _Cfg:
    hidden_size, q_lora_rank, rms_norm_eps = 16, 12, 1e-5
    dsa_config: ClassVar[dict] = {"index_num_heads": 2, "index_head_dim": 8, "index_topk": 3,
                  "index_rope_dim": 0, "index_k_norm_type": "layernorm", "index_topk_freq": 1}


def test_hook_masks_attention_to_selection_with_cached_keys():
    torch.manual_seed(2)
    attn = _Attn(16, 12)
    ref.attach_indexer(attn, _Cfg)
    cache = _Cache()
    h = torch.randn(1, 6, 16)
    nxt = torch.randn(1, 1, 16)
    with torch.no_grad():
        attn(hidden_states=h, attention_mask=ref.causal_mask(h.dtype, 0, 6), past_key_values=cache,
             cache_position=torch.arange(6))
        attn(hidden_states=nxt, attention_mask=None, past_key_values=cache,
             cache_position=torch.tensor([6]))
        full = torch.cat([h, nxt], dim=1)[0]
        q, k, w = attn.indexer.project(full, attn.q_a_proj(full))
        want = _brute_select(_brute_logits(q.double(), k.double(), w, 0), 3)
    blocked = torch.finfo(torch.float32).min
    assert torch.equal(attn.seen[0][0, 0] == 0, want[:6, :6])
    assert torch.equal(attn.seen[1][0, 0] == 0, want[6:, :7])
    assert bool((attn.seen[0][0, 0][~want[:6, :6]] == blocked).all())
    assert cache.dsa_stats.sparse_rows == 4 and cache.dsa_stats.max_selected_sparse == 3
