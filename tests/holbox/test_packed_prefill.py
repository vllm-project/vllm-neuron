# SPDX-License-Identifier: Apache-2.0
"""Packed prefill: per-prompt attention bounds and pooling indices. CPU only.

Uses the fork's own torch fallback of ``flash_attention`` (the reference the NKI
attention_cte kernel is checked against), loaded with the Neuron-only imports
stubbed, so no hardware or vLLM install is needed.
"""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    """Import one file by path, without leaving __pycache__ in the package tree."""
    old, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = old


pp = _load("packed_prefill", REPO / "vllm_neuron/utils/packed_prefill.py")


@pytest.fixture
def flash_attention(monkeypatch):
    """``vllm_neuron.functional.attention.attention_cte.flash_attention`` on CPU."""
    stubs = {
        "nki": {"jit": lambda *a, **k: (lambda f: f)},
        "nkilib": {}, "nkilib.core": {}, "nkilib.core.attention": {},
        "nkilib.core.attention.attention_cte": {"attention_cte": object()},
        "libtorch_neuronx_lite": {}, "libtorch_neuronx_lite.nki": {},
        "libtorch_neuronx_lite.nki.nki_hop": {"wrap_nki": lambda f: f},
        "vllm_neuron": {}, "vllm_neuron.utils": {},
        "vllm_neuron.utils.neuron_utils": {"can_run_kernel": lambda v: False},
    }
    for name, attrs in stubs.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    mod = _load("attention_cte_cpu", REPO / "vllm_neuron/functional/attention/attention_cte.py")
    return mod.flash_attention


def test_bounds_follow_each_prompt_and_tail_padding():
    bmin, bmax = pp.packed_attention_bounds([3, 2], total_tokens=6)
    assert bmin.tolist() == [0, 0, 0, 3, 3, 5]
    assert bmax.tolist() == [3, 3, 3, 5, 5, 6]
    assert bmin.dtype == np.int32


def test_bounds_reject_overfull_step():
    with pytest.raises(ValueError):
        pp.packed_attention_bounds([100, 50], total_tokens=128)


def test_pooling_indices_when_padding_sits_in_the_middle():
    """Padding given to the first prompt must not shift the second prompt's index."""
    first, last = pp.packed_pooling_indices([4, 2], [3, 2])
    assert first.tolist() == [0, 4]
    assert last.tolist() == [2, 5]


def _attend(flash_attention, q, k, v, bounds=None):
    """Same call and layouts as Qwen3 forward_prefill: q, k [B, D, T], v [B, T, D]."""
    kw = {}
    if bounds is not None:
        heads, t = q.shape[0], q.shape[2]
        kw = {name: torch.from_numpy(b).view(1, t, 1).expand(heads, t, 1).contiguous()
              for name, b in zip(("bound_min", "bound_max"), bounds)}
    return flash_attention(q, k, v, scale=0.125, tp_q=False, tp_out=True, **kw)


def test_packed_attention_with_bounds_equals_one_prompt_at_a_time(flash_attention):
    # Illustrative sizes: prompt A has 5 tokens, prompt B 3 tokens + 2 padding.
    torch.manual_seed(0)
    heads, d, lens, padded = 2, 8, [5, 3], [5, 5]
    t = sum(padded)
    q, k = torch.randn(heads, d, t), torch.randn(heads, d, t)
    v = torch.randn(heads, t, d)

    packed = _attend(flash_attention, q, k, v, pp.packed_attention_bounds(padded, t))
    plain = _attend(flash_attention, q, k, v)

    for start, n in zip([0, 5], lens):
        sl = slice(start, start + n)
        alone = _attend(flash_attention, q[:, :, sl], k[:, :, sl], v[:, sl, :])
        torch.testing.assert_close(packed[:, :, sl], alone)
    # Without bounds, prompt B attends to prompt A: the bug the bounds fix.
    assert not torch.allclose(plain[:, :, 5:8], packed[:, :, 5:8])
    torch.testing.assert_close(plain[:, :, :5], packed[:, :, :5])  # A is first: unaffected
