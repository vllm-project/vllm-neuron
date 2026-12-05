# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernel tests in the NKI CPU simulator (no Neuron device).

``NKI_SIMULATOR=1`` in CPU mode makes ``can_run_kernel`` accept a CPU tensor,
and the NKI wrapper then runs the kernel in the NKI CPU simulator. The tests
run with ``NEURON_PLATFORM_TARGET_OVERRIDE=trn2`` at the per-rank shapes of
the 7B model at TP 8, at LNC 1 (the device configuration) and at LNC 2 (the
kernels shard their heads or channel tiles over the launch grid):

- ``mamba2_ssd_prefill`` on the SSD prefill kernel: 14 heads of 64, a state
  of 64, 200 tokens (padded to two 128-token chunks), from a non-zero state.
- ``mamba2_ssd_decode`` on the SSD decode kernel: 4 sequences, FP32 state.
- ``mamba2_conv1d_prefill`` and ``mamba2_conv1d_decode`` on the nkilib
  ``depthwise_conv1d_implicit_gemm`` kernel: 1024 channels, 4 taps.
- ``causal_prefill_attention`` on nkilib ``attention_cte`` with the padded
  256-dim head: 4 heads, 256 tokens.

The SSD and conv results are checked against token-by-token FP64 references
(``zamba2_test_utils``), and the torch path of each function against the same
reference. The simulator checks the kernel code and its numerics. It does not
check the compiled Neuron program or its performance.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/zamba2/test/unit/test_kernels_simulator.py -v
"""

import pytest
import torch

from _local_src import src_module
from zamba2_test_utils import conv_reference, ssd_reference

H, P, N = 14, 64, 64
CONV_CHANNELS, TAPS = 1024, 4


def _use_kernel(monkeypatch, enabled: bool) -> None:
    """Turn the NKI simulator on (kernel path) or off (torch path)."""
    if enabled:
        monkeypatch.setenv("NKI_SIMULATOR", "1")
    else:
        monkeypatch.delenv("NKI_SIMULATOR", raising=False)


@pytest.fixture(params=["1", "2"], ids=["lnc1", "lnc2"])
def lnc(request, monkeypatch):
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", request.param)
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    return request.param


def _assert_close(actual, expected, rtol, name):
    err = (actual.double() - expected.double()).abs().max()
    bound = rtol * expected.double().abs().max()
    assert err <= bound, f"{name}: max error {err:.3e} > {bound:.3e}"


def _ssd_inputs(T: int, batch: int | None = None):
    gen = torch.Generator().manual_seed(0)
    lead = (T,) if batch is None else (batch,)
    x = torch.randn(*lead, H * P, generator=gen)
    dt = torch.rand(*lead, H, generator=gen) * 0.2
    A = -torch.rand(H, generator=gen) * 4.0 - 0.1
    B = torch.randn(*lead, N, generator=gen)
    C = torch.randn(*lead, N, generator=gen)
    D = torch.rand(H, generator=gen) + 0.5
    state = torch.randn(H, N, P, generator=gen)
    return x, dt, A, B, C, D, state


def test_ssd_prefill_kernel(monkeypatch, lnc):
    ssm = src_module("mamba2_ssm")
    x, dt, A, B, C, D, state = _ssd_inputs(200)
    # Two padding tokens at the end: dt = 0 keeps the state.
    dt[198:] = 0.0
    y_ref, final_ref = ssd_reference(x, dt, A, B, C, D, state)

    _use_kernel(monkeypatch, True)
    assert ssm._can_use_ssd_kernel(x, H, N)
    y, final = ssm.mamba2_ssd_prefill(x, dt, A, B, C, D, init_state=state)
    _use_kernel(monkeypatch, False)
    y_torch, final_torch = ssm.mamba2_ssd_prefill(x, dt, A, B, C, D, init_state=state)

    assert y.shape == (200, H * P) and final.shape == (H, N, P)
    for got, want, name in (
        (y, y_ref, "kernel y"),
        (final, final_ref, "kernel state"),
        (y_torch, y_ref, "torch y"),
        (final_torch, final_ref, "torch state"),
    ):
        _assert_close(got, want, 1e-4, name)


def test_ssd_decode_kernel(monkeypatch, lnc):
    ssm = src_module("mamba2_ssm")
    batch = 4
    x, dt, A, B, C, D, _ = _ssd_inputs(0, batch=batch)
    gen = torch.Generator().manual_seed(1)
    state = torch.randn(batch, H * N * P, generator=gen)
    want_y, want_s = [], []
    for b in range(batch):
        y_b, s_b = ssd_reference(
            x[b : b + 1],
            dt[b : b + 1],
            A,
            B[b : b + 1],
            C[b : b + 1],
            D,
            state[b].view(H, N, P),
        )
        want_y.append(y_b[0])
        want_s.append(s_b.reshape(-1))
    want_y = torch.stack(want_y)
    want_s = torch.stack(want_s)

    _use_kernel(monkeypatch, True)
    assert ssm._can_use_ssd_kernel(x, H, N)
    y, s = ssm.mamba2_ssd_decode(state, x, dt, A, B, C, D)
    _use_kernel(monkeypatch, False)
    y_torch, s_torch = ssm.mamba2_ssd_decode(state, x, dt, A, B, C, D)
    assert s.dtype == torch.float32
    for got, want, name in (
        (y, want_y, "kernel y"),
        (s, want_s, "kernel state"),
        (y_torch, want_y, "torch y"),
        (s_torch, want_s, "torch state"),
    ):
        _assert_close(got, want, 1e-5, name)


def test_conv1d_kernels(monkeypatch, lnc):
    ssm = src_module("mamba2_ssm")
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(200, CONV_CHANNELS, generator=gen).to(torch.bfloat16)
    weight = (torch.randn(CONV_CHANNELS, TAPS, generator=gen) * 0.3).to(torch.bfloat16)
    bias = (torch.randn(CONV_CHANNELS, generator=gen) * 0.3).to(torch.bfloat16)
    want = conv_reference(x, weight, bias)

    _use_kernel(monkeypatch, True)
    assert ssm._can_use_conv1d_kernel(torch.zeros(1, CONV_CHANNELS, TAPS), TAPS)
    out = ssm.mamba2_conv1d_prefill(x, weight, bias)
    _use_kernel(monkeypatch, False)
    out_torch = ssm.mamba2_conv1d_prefill(x, weight, bias)
    assert out.dtype == torch.bfloat16 and out.shape == x.shape
    # The output rounds to BF16 once.
    _assert_close(out, want, 2.0**-7, "kernel prefill")
    _assert_close(out_torch, want, 2.0**-7, "torch prefill")

    # Decode: 4 sequences, each with a window of the 3 earlier inputs.
    batch = 4
    conv_state = torch.randn(batch, CONV_CHANNELS, TAPS - 1, generator=gen).to(
        torch.bfloat16
    )
    new = torch.randn(batch, CONV_CHANNELS, generator=gen).to(torch.bfloat16)
    want_dec = torch.stack(
        [
            conv_reference(new[b : b + 1], weight, bias, conv_state[b])[0]
            for b in range(4)
        ]
    )
    _use_kernel(monkeypatch, True)
    out_dec, state_dec = ssm.mamba2_conv1d_decode(new, conv_state, weight, bias)
    _use_kernel(monkeypatch, False)
    out_dec_torch, _ = ssm.mamba2_conv1d_decode(new, conv_state, weight, bias)
    _assert_close(out_dec, want_dec, 2.0**-7, "kernel decode")
    _assert_close(out_dec_torch, want_dec, 2.0**-7, "torch decode")
    assert torch.equal(state_dec[:, :, :-1], conv_state[:, :, 1:])
    assert torch.equal(state_dec[:, :, -1], new)


def test_wide_head_attention_kernel(monkeypatch, lnc):
    attention = src_module("attention")
    gen = torch.Generator().manual_seed(3)
    heads, T, d = 4, 256, 224
    scale = (d / 2) ** -0.5

    def padded(t):  # [heads, T, 224] -> [heads, T, 256], halves as in the model
        out = torch.zeros(heads, T, 256)
        out[..., :112] = t[..., :112]
        out[..., 128:240] = t[..., 112:]
        return out.to(torch.bfloat16)

    q = torch.randn(heads, T, d, generator=gen)
    k = torch.randn(heads, T, d, generator=gen)
    v = torch.randn(heads, T, d, generator=gen)
    qb, kb, vb = padded(q), padded(k), padded(v)
    want = torch.nn.functional.scaled_dot_product_attention(
        qb.float(), kb.float(), vb.float(), is_causal=True, scale=scale
    )  # [heads, T, 256]

    _use_kernel(monkeypatch, True)
    assert attention.can_use_wide_head_kernel(vb)
    out = attention.causal_prefill_attention(
        qb.transpose(1, 2), kb.transpose(1, 2), vb, scale
    )
    _use_kernel(monkeypatch, False)
    out_torch = attention.causal_prefill_attention(
        qb.transpose(1, 2), kb.transpose(1, 2), vb, scale
    )
    assert out.shape == (heads, 256, T)
    for got, name in ((out, "kernel"), (out_torch, "torch")):
        got = got.transpose(1, 2).float()
        # The pad dimensions stay zero, and BF16 inputs bound the error.
        assert not got[..., 112:128].any() and not got[..., 240:].any(), name
        _assert_close(got, want, 2.0**-6, name)
