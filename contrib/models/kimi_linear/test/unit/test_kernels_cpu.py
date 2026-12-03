# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the KDA recurrence and the dense MLA attention wrappers.

1. ``test_kda_torch_matches_hf``: the torch KDA recurrence of ``src/kda.py``
   matches the transformers KDA functions (``recurrent_kimi_delta_attention``
   and the chunked ``chunk_kimi_delta_attention``) in FP32, with a start state.
2. ``test_kda_kernel_matches_torch``: the NKI kernel of
   ``src/kernels/kda_recurrent.py`` in the NKI simulator matches the torch
   recurrence for a prefill shape (one request, 20 tokens) and a decode shape
   (8 sequences, one token).
3. ``test_mla_torch_ignores_unread_rows``: the dense MLA attention of
   ``src/mla.py`` gives the same result when the cache rows after the last
   real token hold NaN, and when a query row starts after position 0.
4. ``test_mla_kernel_matches_torch``: the nkilib dense MLA kernel in the NKI
   simulator matches the torch path for a prefill and a decode shape.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/kimi_linear/test/unit/test_kernels_cpu.py -v
"""

import os

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_module

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)


@pytest.fixture
def nki_simulator(monkeypatch):
    """Run the NKI kernels in the simulator for one test."""
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv(
        "NEURON_PLATFORM_TARGET_OVERRIDE",
        os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2"),
    )


def _kda_inputs(n: int, t: int, d: int, seed: int):
    """Return normed q and k, v, a negative log decay g, beta and a start state."""
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(n, t, d, generator=gen)
    k = torch.randn(n, t, d, generator=gen)
    q = q / q.norm(dim=-1, keepdim=True)
    k = k / k.norm(dim=-1, keepdim=True)
    v = torch.randn(n, t, d, generator=gen)
    g = -torch.rand(n, t, d, generator=gen) * 2.0
    beta = torch.rand(n, t, generator=gen)
    state = torch.randn(n, d, d, generator=gen) * 0.1
    return q, k, v, g, beta, state


@pytest.mark.parametrize("tokens", [1, 37])
def test_kda_torch_matches_hf(tokens: int):
    """The torch recurrence equals the transformers KDA functions in FP32."""
    from transformers.models.kimi_linear import modeling_kimi_linear as hf

    kda = src_module("kda")
    heads, d = 3, 16
    q, k, v, g, beta, state = _kda_inputs(heads, tokens, d, seed=tokens)
    # src/kda.py takes the query scale from the caller. HF applies it inside.
    out, new_state = kda.kda_recurrent_torch(q * d**-0.5, k, v, g, beta, state)

    # HF takes [B, T, H, D] and a [B, H, D, D] start state.
    hf_q, hf_k, hf_v, hf_g = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v, g))
    hf_beta = beta.transpose(0, 1).unsqueeze(0)
    for fn in (hf.recurrent_kimi_delta_attention, hf.chunk_kimi_delta_attention):
        ref_out, ref_state = fn(
            hf_q,
            hf_k,
            hf_v,
            g=hf_g,
            beta=hf_beta,
            initial_state=state.unsqueeze(0),
            output_final_state=True,
        )
        ref_out = ref_out[0].transpose(0, 1)
        torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(new_state, ref_state[0], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("n, tokens", [(2, 20), (8, 1)], ids=["prefill", "decode"])
def test_kda_kernel_matches_torch(nki_simulator, n: int, tokens: int):
    """The NKI KDA kernel in the simulator equals the torch recurrence."""
    kda = src_module("kda")
    q, k, v, g, beta, state = _kda_inputs(n, tokens, 32, seed=n + tokens)
    q = q * 32**-0.5
    assert kda._can_use_nki_kda_recurrent(q, v)
    out, new_state = kda.kda_recurrent(q, k, v, g, beta, state)
    ref_out, ref_state = kda.kda_recurrent_torch(q, k, v, g, beta, state)
    torch.testing.assert_close(out, ref_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(new_state, ref_state, atol=1e-4, rtol=1e-4)


def _mla_inputs(s: int, h: int, latent: int, rope: int, s_kv: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    q_lift = torch.randn(s, h, latent, generator=gen) * 0.05
    q_pe = torch.randn(s, h, rope, generator=gen) * 0.2
    c_kv = torch.randn(s_kv, latent, generator=gen)
    k_pe = torch.randn(s_kv, rope, generator=gen)
    return q_lift, q_pe, c_kv, k_pe


@pytest.mark.parametrize("prior", [0, 9])
def test_mla_torch_ignores_unread_rows(prior: int):
    """Rows after the last real token do not change the output, even when NaN."""
    mla = src_module("mla")
    s, s_kv = 6, 32
    q_lift, q_pe, c_kv, k_pe = _mla_inputs(s, 2, 24, 8, s_kv, seed=prior)
    scale = 0.3
    prior_t = torch.tensor([[prior]], dtype=torch.int32)
    # The last 2 query rows are pad rows: the request has 4 real tokens.
    last = torch.tensor([prior + 3])
    clean = mla.mla_dense_attention(q_lift, q_pe, c_kv, k_pe, scale, prior_t, last)

    dirty_kv, dirty_pe = c_kv.clone(), k_pe.clone()
    dirty_kv[prior + 4 :] = float("nan")
    dirty_pe[prior + 4 :] = float("nan")
    dirty = mla.mla_dense_attention(
        q_lift, q_pe, dirty_kv, dirty_pe, scale, prior_t, last
    )
    assert torch.isfinite(dirty).all()
    torch.testing.assert_close(dirty, clean)

    # The real query rows attend to the keys at or before their position.
    for row in range(4):
        pos = prior + row
        scores = (
            torch.einsum("hl,jl->hj", q_lift[row], c_kv[: pos + 1])
            + torch.einsum("hr,jr->hj", q_pe[row], k_pe[: pos + 1])
        ) * scale
        expected = torch.softmax(scores, dim=-1) @ c_kv[: pos + 1]
        torch.testing.assert_close(clean[row], expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "s, prior, valid", [(8, 0, 6), (1, 100, 1)], ids=["prefill", "decode"]
)
def test_mla_kernel_matches_torch(nki_simulator, s: int, prior: int, valid: int):
    """The nkilib dense MLA kernel in the simulator equals the torch path in BF16."""
    mla = src_module("mla")
    q_lift, q_pe, c_kv, k_pe = _mla_inputs(s, 2, 512, 64, 128, seed=s)
    q_lift, q_pe, c_kv, k_pe = (
        x.to(torch.bfloat16) for x in (q_lift, q_pe, c_kv, k_pe)
    )
    scale = 192**-0.5
    prior_t = torch.tensor([[prior]], dtype=torch.int32)
    last = torch.tensor([prior + valid - 1])
    assert mla._can_use_nki_mla_attention(q_lift, q_pe, c_kv)
    out = mla.mla_dense_attention(q_lift, q_pe, c_kv, k_pe, scale, prior_t, last)
    c_ref, k_ref = mla._zero_unread_rows(c_kv, k_pe, last)
    ref = mla.mla_dense_attention_torch(q_lift, q_pe, c_ref, k_ref, scale, prior_t)
    assert out.shape == ref.shape
    torch.testing.assert_close(
        out[:valid].float(), ref[:valid].float(), atol=2e-2, rtol=2e-2
    )
