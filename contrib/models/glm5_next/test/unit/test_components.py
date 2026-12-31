# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Component tests of the GLM-5.3-Flash building blocks against the HF functions (CPU).

The functions of ``src/model.py`` are compared with the transformers
``glm5_next`` modeling code on random inputs:

1. The KDA recurrence: the chunked form against the HF token-by-token
   recurrence and the HF chunked form, with random and with correlated keys,
   the one-token step, and the stability of the chunk inverse.
2. The short convolution of the KDA layers against the HF causal conv, for a
   prefill that starts from a saved state, for a decode step, and for pad
   tokens, which must not change the state.
3. The mHC hyper-connection, the gated output norm of the KDA layers and the
   sigmoid router against the HF modules.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/glm5_next/test/unit/test_components.py -v
"""

import pytest
import torch

from _local_src import src_module
from glm5_next_test_utils import TINY_TEXT_OVERRIDES, hf_text_config


def _model():
    return src_module("model")


def _kda_inputs(L: int, H: int = 3, Dk: int = 16, Dv: int = 8):
    torch.manual_seed(42)
    q = torch.randn(1, L, H, Dk)
    k = torch.randn(1, L, H, Dk)
    v = torch.randn(1, L, H, Dv)
    g = -5.0 * torch.sigmoid(torch.randn(1, L, H, Dk))
    beta = torch.sigmoid(torch.randn(1, L, H))
    state = torch.randn(1, H, Dk, Dv)
    return q, k, v, g, beta, state


def _normed_qk(q: torch.Tensor, k: torch.Tensor):
    m = _model()
    return m.l2norm(q) * (q.shape[-1] ** -0.5), m.l2norm(k)


# =============================================================================
# 1. KDA recurrence
# =============================================================================


@pytest.mark.parametrize("seq_len", [1, 64, 150])
def test_kda_chunked_matches_hf_recurrence(seq_len: int):
    """The chunked KDA equals the HF token-by-token recurrence."""
    from transformers.models.glm5_next.modeling_glm5_next import (
        recurrent_kimi_delta_attention,
    )

    q, k, v, g, beta, state = _kda_inputs(seq_len)
    ref_out, ref_state = recurrent_kimi_delta_attention(
        q, k, v, g, beta, state.clone(), True, use_qk_l2norm_in_kernel=True
    )
    nq, nk = _normed_qk(q, k)
    out, new_state = _model().kda_chunked(nq, nk, v, g, beta, state.clone())
    torch.testing.assert_close(out, ref_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(new_state, ref_state, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("seq_len", [64, 150])
def test_kda_chunked_correlated_keys_matches_hf_recurrence(seq_len: int):
    """The chunked KDA equals the HF recurrence for keys of one shared direction.

    Real text gives correlated keys, a slow decay and a beta near 1. Random keys
    are almost orthogonal and do not test the stability of the chunk inverse.
    """
    from transformers.models.glm5_next.modeling_glm5_next import (
        recurrent_kimi_delta_attention,
    )

    q, k, v, _, _, state = _kda_inputs(seq_len)
    torch.manual_seed(42)
    k = torch.randn(1, 1, k.shape[2], k.shape[3]) + 0.1 * k
    g = -5.0 * torch.sigmoid(torch.randn_like(q) - 6.0)
    beta = torch.sigmoid(torch.randn(1, seq_len, q.shape[2]) + 4.0)
    ref_out, ref_state = recurrent_kimi_delta_attention(
        q, k, v, g, beta, state.clone(), True, use_qk_l2norm_in_kernel=True
    )
    nq, nk = _normed_qk(q, k)
    out, new_state = _model().kda_chunked(nq, nk, v, g, beta, state.clone())
    assert torch.isfinite(out).all() and torch.isfinite(new_state).all()
    torch.testing.assert_close(out, ref_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(new_state, ref_state, atol=1e-4, rtol=1e-4)


def test_kda_chunked_matches_hf_chunked():
    """The chunked KDA equals the HF chunked KDA from an initial state."""
    from transformers.models.glm5_next.modeling_glm5_next import (
        chunk_kimi_delta_attention,
    )

    q, k, v, g, beta, state = _kda_inputs(100)
    ref_out, ref_state = chunk_kimi_delta_attention(
        q,
        k,
        v,
        g,
        beta,
        initial_state=state.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    nq, nk = _normed_qk(q, k)
    out, new_state = _model().kda_chunked(nq, nk, v, g, beta, state.clone())
    torch.testing.assert_close(out, ref_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(new_state, ref_state, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("n", [1, 48, 64])
def test_unit_lower_inverse_is_stable(n: int):
    """Invert KDA chunk matrices of identical and of correlated keys in FP32.

    The KDA chunk matrix is ``M[i, j] = -beta_i * (k_i . k_j)`` for ``j < i``.
    Identical keys and ``beta = 1`` give ``M[i, j] = -1``, the worst case for
    a power series.
    """
    m = _model()
    torch.manual_seed(42)
    lower = torch.tril(torch.ones(n, n, dtype=torch.bool), -1)
    worst = torch.where(lower, -torch.ones(n, n), torch.zeros(n, n))
    keys = m.l2norm(torch.randn(2, n, 8) + 2.0)
    beta = torch.sigmoid(torch.randn(2, n, 1))
    gram = -(beta * keys) @ keys.transpose(-1, -2)
    correlated = torch.where(lower, gram, torch.zeros_like(gram))
    for mat in (worst, correlated):
        expected = torch.linalg.inv(torch.eye(n, dtype=torch.float64) - mat.double())
        actual = m._unit_lower_inverse(mat)
        assert actual.shape == mat.shape
        torch.testing.assert_close(actual.double(), expected, atol=1e-4, rtol=1e-4)


def test_kda_recurrent_step_matches_hf_recurrence():
    """Repeated one-token KDA steps equal the HF recurrence."""
    from transformers.models.glm5_next.modeling_glm5_next import (
        recurrent_kimi_delta_attention,
    )

    q, k, v, g, beta, state = _kda_inputs(5)
    ref_out, ref_state = recurrent_kimi_delta_attention(
        q, k, v, g, beta, state.clone(), True, use_qk_l2norm_in_kernel=True
    )
    nq, nk = _normed_qk(q, k)
    s = state.clone()
    outs = []
    for t in range(q.shape[1]):
        o, s = _model().kda_recurrent_step(
            nq[:, t], nk[:, t], v[:, t], g[:, t], beta[:, t], s
        )
        outs.append(o)
    torch.testing.assert_close(torch.stack(outs, 1), ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s, ref_state, atol=1e-5, rtol=1e-5)


# =============================================================================
# 2. Short convolution
# =============================================================================


def _conv_inputs(L: int, C: int = 12, K: int = 4):
    torch.manual_seed(7)
    x = torch.randn(2, L, C)
    state = torch.randn(2, C, K - 1)
    weight = torch.randn(C, K)
    return x, state, weight


def test_short_conv_prefill_matches_hf():
    """A prefill from a saved state equals the HF causal conv over the window."""
    from transformers.models.glm5_next.modeling_glm5_next import causal_conv1d_fn

    x, state, weight = _conv_inputs(9)
    num_real = torch.tensor([9, 6])
    out, new_state = _model().short_conv(x, state, weight, num_real)
    for row in range(2):
        n = int(num_real[row])
        window = torch.cat([state[row], x[row, :n].T], dim=-1)  # [C, K - 1 + n]
        ref = causal_conv1d_fn(window[None], weight, activation="silu")[0]
        torch.testing.assert_close(out[row, :n].T, ref[:, -n:], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(new_state[row], window[:, -3:], atol=0, rtol=0)


def test_short_conv_decode_matches_hf_update():
    """A one-token step equals the HF conv update. A pad row keeps its state."""
    from transformers.models.glm5_next.modeling_glm5_next import causal_conv1d_update

    x, state, weight = _conv_inputs(1)
    num_real = torch.tensor([1, 0])
    out, new_state = _model().short_conv(x, state, weight, num_real)
    ref_state = state[:1].clone()
    ref = causal_conv1d_update(
        x[:1].transpose(1, 2), ref_state, weight, activation="silu"
    )
    torch.testing.assert_close(out[:1].transpose(1, 2), ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(new_state[:1], ref_state, atol=0, rtol=0)
    torch.testing.assert_close(new_state[1], state[1], atol=0, rtol=0)


# =============================================================================
# 3. mHC, gated norm and router
# =============================================================================


def test_hyper_connection_matches_hf():
    """The mHC weights and the collapsed input equal the HF hyper-connection."""
    from transformers.models.glm5_next.modeling_glm5_next import (
        Glm5NextTextHyperConnection,
    )

    torch.manual_seed(42)
    cfg = hf_text_config(TINY_TEXT_OVERRIDES)
    hf_hc = Glm5NextTextHyperConnection(cfg)
    with torch.no_grad():
        hf_hc.fn.normal_(0.0, 0.05)
        hf_hc.base.normal_(0.0, 0.5)
        hf_hc.scale.copy_(1.0 + 0.1 * torch.randn(3))
    streams = torch.randn(7, cfg.hc_mult, cfg.hidden_size)

    with torch.no_grad():
        ref_post, ref_comb, ref_x = hf_hc(streams.unsqueeze(0))
        post, comb, x = _model().hyper_connection(
            streams,
            hf_hc.fn,
            hf_hc.base,
            hf_hc.scale,
            cfg.hc_mult,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_norm_eps,
        )
    torch.testing.assert_close(post, ref_post[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(comb, ref_comb[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x, ref_x[0], atol=1e-6, rtol=1e-6)


def test_hyper_connection_keeps_the_stream_dtype():
    """BF16 streams give FP32 mixing weights and a BF16 block input and output."""
    m = _model()
    torch.manual_seed(42)
    hc, hidden = 4, 32
    mix = (2 + hc) * hc
    streams = torch.randn(5, hc, hidden).bfloat16()
    args = (
        (torch.randn(mix, hc * hidden) * 0.05).bfloat16(),
        (torch.randn(mix) * 0.5).bfloat16(),
        torch.ones(3).bfloat16(),
        hc,
        20,
        1e-6,
        1e-5,
    )
    post, comb, x = m.hyper_connection(streams, *args)
    assert post.dtype == torch.float32 and comb.dtype == torch.float32
    assert x.dtype == torch.bfloat16
    out = m.hyper_connection_expand(post, comb, x, streams)
    assert out.dtype == torch.bfloat16 and out.shape == streams.shape


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gated_rms_norm_matches_hf(dtype):
    """The gated output norm equals the HF ``Glm5NextTextRMSNormGated``."""
    from transformers.models.glm5_next.modeling_glm5_next import (
        Glm5NextTextRMSNormGated,
    )

    torch.manual_seed(3)
    hf_norm = Glm5NextTextRMSNormGated(32, eps=1e-5)
    with torch.no_grad():
        hf_norm.weight.copy_(1.0 + 0.1 * torch.randn(32))
    # The HF model holds the norm weight in the model dtype.
    hf_norm = hf_norm.to(dtype)
    x = torch.randn(6, 2, 32).to(dtype)
    gate = torch.randn(6, 2, 32).to(dtype)
    with torch.no_grad():
        ref = hf_norm(x, gate)
    out = _model().gated_rms_norm(x, gate, hf_norm.weight, 1e-5)
    assert out.dtype == dtype
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


def test_router_matches_hf():
    """The dense routing weights equal the top-k weights of the HF router."""
    from transformers.models.glm5_next.modeling_glm5_next import (
        Glm5NextTextTopkRouter,
    )

    torch.manual_seed(5)
    cfg = hf_text_config(TINY_TEXT_OVERRIDES)
    router = Glm5NextTextTopkRouter(cfg)
    with torch.no_grad():
        router.weight.normal_(0.0, 0.5)
        router.e_score_correction_bias.normal_(0.0, 0.1)
    x = torch.randn(9, cfg.hidden_size)
    with torch.no_grad():
        _, weights, indices = router(x)
    expected = torch.zeros(9, cfg.n_routed_experts).scatter(1, indices, weights)
    dense = _model().route_tokens(
        x,
        router.weight,
        router.e_score_correction_bias,
        cfg.num_experts_per_tok,
        cfg.n_group,
        cfg.topk_group,
        cfg.norm_topk_prob,
        cfg.routed_scaling_factor,
    )
    torch.testing.assert_close(dense, expected, atol=1e-6, rtol=1e-6)
