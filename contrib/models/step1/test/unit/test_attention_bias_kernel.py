# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tests of ``src/attention_bias_kernel.py`` in CPU mode.

Step1 sends its square-root ALiBi bias through ``flash_attention_with_bias``.
These tests check:

- the PyTorch fallback against SDPA with a float attention mask, for the
  prefill layout and for the decode layout, in FP32 and BF16.
- that the bias is added after the scale, against the plugin's
  ``NF.flash_attention`` with a causal mask.
- the kernel eligibility rules of the bias path. The test replaces
  ``can_run_kernel`` so that the shape rules run on CPU. The NKI kernel itself
  runs only on Neuron devices (the integration test).
- the query group packing of the kernel path. A stand-in kernel writes NaN
  into the first query tile (rows 0-127) of each kernel batch item, so the
  test fails if a real query row goes there. The stand-in also records the
  kernel grid, which must be the LNC degree of the process.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/step1/test/unit/test_attention_bias_kernel.py -v
"""

import pytest
import torch
import torch.nn.functional as F

from _local_src import src_module

RANDOM_SEED = 42
MASK_VALUE = -30000.0


@pytest.fixture(autouse=True)
def set_random_seed():
    torch.manual_seed(RANDOM_SEED)


@pytest.fixture
def kernel_mod():
    return src_module("attention_bias_kernel")


def _sqrt_alibi(num_heads: int, sq: int, sk: int, q_offset: int) -> torch.Tensor:
    """Return a causal square-root ALiBi bias ``[num_heads, sq, sk]`` in FP32.

    Query row ``i`` is at position ``i + q_offset``. A masked entry is -inf.
    """
    slopes = 2.0 ** (-8.0 * torch.arange(1, num_heads + 1) / num_heads)
    i = torch.arange(sq).view(-1, 1) + q_offset
    j = torch.arange(sk).view(1, -1)
    dist = (i - j).float()
    bias = -slopes.view(-1, 1, 1) * dist.clamp(min=0).sqrt()
    return bias.masked_fill((dist < 0).unsqueeze(0), float("-inf"))


def _sdpa(q, k, v, bias):
    """Reference: SDPA with a float mask. q/k/v are ``[B, S, D]``."""
    return F.scaled_dot_product_attention(
        q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), attn_mask=bias.unsqueeze(1)
    ).squeeze(1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seq_len", [128, 256])
def test_prefill_layout_matches_sdpa(kernel_mod, dtype, seq_len):
    """Q/K as ``[B, D, S]``, output as ``[B, D, S]``, the bias holds the mask."""
    B, D = 3, 64
    q = torch.randn(B, seq_len, D)
    k = torch.randn(B, seq_len, D)
    v = torch.randn(B, seq_len, D)
    bias = _sqrt_alibi(B, seq_len, seq_len, 0)
    expected = _sdpa(q, k, v, bias)

    # The model gives a finite mask value, because the kernel needs one.
    finite_bias = bias.clamp(min=MASK_VALUE).to(dtype)
    out = kernel_mod.flash_attention_with_bias(
        q.transpose(1, 2).to(dtype),
        k.transpose(1, 2).to(dtype),
        v.to(dtype),
        position_bias=finite_bias,
        tp_q=False,
        tp_out=True,
    )
    assert out.shape == (B, D, seq_len)
    assert out.dtype == dtype
    tol = 1e-5 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(
        out.transpose(1, 2).float(), expected, rtol=tol, atol=tol
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_layout_matches_sdpa(kernel_mod, dtype):
    """Three decode rows (one per head) at position 160, context 256, pad to 128."""
    B, D, s_ctx, rows, q_rows, pos = 2, 64, 256, 3, 128, 160
    q = torch.randn(B, rows, D)
    k = torch.randn(B, s_ctx, D)
    v = torch.randn(B, s_ctx, D)
    bias = _sqrt_alibi(rows, 1, s_ctx, pos).squeeze(1)  # [rows, s_ctx]
    bias = bias.unsqueeze(0).expand(B, -1, -1)
    expected = _sdpa(q, k, v, bias)

    q_pad = F.pad(q.transpose(1, 2), (0, q_rows - rows))  # [B, D, q_rows]
    bias_pad = F.pad(bias.clamp(min=MASK_VALUE), (0, 0, 0, q_rows - rows))
    out = kernel_mod.flash_attention_with_bias(
        q_pad.to(dtype),
        k.transpose(1, 2).to(dtype),
        v.to(dtype),
        position_bias=bias_pad.to(dtype),
        tp_q=False,
        tp_out=True,
    )
    assert out.shape == (B, D, q_rows)
    tol = 1e-5 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(
        out[:, :, :rows].transpose(1, 2).float(), expected, rtol=tol, atol=tol
    )


def test_bias_is_added_after_the_scale(kernel_mod):
    """A causal bias of 0 and the mask value gives the plugin's causal attention.

    A constant bias of 2 on one key changes the scores of that key by exactly 2.
    """
    import vllm_neuron.functional as NF

    B, S, D = 2, 128, 64
    q = torch.randn(B, D, S)
    k = torch.randn(B, D, S)
    v = torch.randn(B, S, D)
    base = NF.flash_attention(q, k, v, causal_mask=True, tp_q=False, tp_out=True)
    causal = torch.triu(torch.full((S, S), MASK_VALUE), diagonal=1)
    out = kernel_mod.flash_attention_with_bias(
        q, k, v, position_bias=causal.expand(B, S, S).contiguous()
    )
    torch.testing.assert_close(out, base, rtol=1e-5, atol=1e-5)

    shift = torch.zeros(B, S, S)
    shift[:, :, 0] = 2.0
    scale = D**-0.5
    out = kernel_mod.flash_attention_with_bias(q, k, v, position_bias=shift)
    scores = torch.einsum("bdq,bdk->bqk", q, k) * scale + shift
    expected = torch.einsum("bqk,bkd->bdq", scores.softmax(-1), v)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

    # An explicit scale is used as given.
    out = kernel_mod.flash_attention_with_bias(
        q, k, v, position_bias=torch.zeros(B, S, S), scale=0.5
    )
    scores = torch.einsum("bdq,bdk->bqk", q, k) * 0.5
    expected = torch.einsum("bqk,bkd->bdq", scores.softmax(-1), v)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


class TestKernelEligibility:
    """The shape rules of the bias path. ``can_run_kernel`` is replaced."""

    @pytest.fixture(autouse=True)
    def kernel_allowed(self, monkeypatch, kernel_mod):
        monkeypatch.setattr(kernel_mod, "can_run_kernel", lambda v: True)

    def _qv(self, B=6, S=256, D=64, s_k=None):
        return torch.empty(B, D, S), torch.empty(B, s_k or S, D)

    def test_valid_bias(self, kernel_mod):
        q, v = self._qv()
        bias = torch.empty(6, 256, 256)
        assert kernel_mod._can_use_bias_kernel(q, v, bias, tp_q=False)
        # The [B, S, D] query layout.
        assert kernel_mod._can_use_bias_kernel(
            torch.empty(6, 256, 64), v, bias, tp_q=True
        )
        # A decode shape: one 128-row group per (request, KV head).
        q, v = self._qv(B=4, S=128, s_k=2048)
        assert kernel_mod._can_use_bias_kernel(
            q, v, torch.empty(4, 128, 2048), tp_q=False
        )

    @pytest.mark.parametrize(
        "bias_shape, q_len, s_k",
        [
            ((6, 256), 256, 256),  # 2D bias
            ((6, 192, 192), 192, 192),  # query length is not a multiple of 128
            ((3, 256, 256), 256, 256),  # batch mismatch
            ((6, 128, 256), 256, 256),  # query length mismatch
            ((6, 256, 128), 256, 256),  # key length mismatch
        ],
    )
    def test_invalid_bias(self, kernel_mod, bias_shape, q_len, s_k):
        q, v = self._qv(S=q_len, s_k=s_k)
        assert not kernel_mod._can_use_bias_kernel(
            q, v, torch.empty(bias_shape), tp_q=False
        )

    def test_kernel_limits(self, kernel_mod):
        """Head dim, and the packed batch ``B * S / 128`` within MAX_BS."""
        q, v = self._qv(D=kernel_mod.MAX_HEAD_DIM + 1)
        assert not kernel_mod._can_use_bias_kernel(
            q, v, torch.empty(6, 256, 256), tp_q=False
        )
        groups = 4
        batch = kernel_mod.MAX_BS // groups
        q, v = self._qv(B=batch, S=groups * 128)
        bias = torch.empty(batch, groups * 128, groups * 128)
        assert kernel_mod._can_use_bias_kernel(q, v, bias, tp_q=False)
        q, v = self._qv(B=batch + 1, S=groups * 128)
        bias = torch.empty(batch + 1, groups * 128, groups * 128)
        assert not kernel_mod._can_use_bias_kernel(q, v, bias, tp_q=False)

    def test_disable_switch_wins(self, kernel_mod, monkeypatch):
        monkeypatch.setattr(kernel_mod, "can_run_kernel", lambda v: False)
        q, v = self._qv()
        assert not kernel_mod._can_use_bias_kernel(
            q, v, torch.empty(6, 256, 256), tp_q=False
        )


class _FakeKernel:
    """A stand-in for ``wrap_nki(jitted_attention_cte)``.

    ``fake[grid](**kwargs)`` records the grid and the arguments. It computes
    the PyTorch reference, but it writes NaN into the first query tile (rows
    0-127) of each batch item, so a real query row in that tile makes the test
    fail.
    """

    def __init__(self, kernel_mod):
        self.kernel_mod = kernel_mod
        self.grids = []
        self.calls = []

    def __getitem__(self, grid):
        self.grids.append(grid)
        return self._run

    def _run(self, **kw):
        self.calls.append(kw)
        assert kw["scale"] == 1.0 and kw["causal_mask"] is False
        assert kw["position_bias"].dtype == torch.bfloat16
        out = self.kernel_mod._torch_biased_attention(
            q=kw["q"],
            k=kw["k"],
            v=kw["v"],
            scale=kw["scale"],
            position_bias=kw["position_bias"].float(),
            tp_q=kw["tp_q"],
            tp_out=kw["tp_out"],
        ).clone()
        tile = self.kernel_mod.BIAS_Q_TILE
        if kw["tp_out"]:
            out[:, :, :tile] = float("nan")
        else:
            out[:, :tile, :] = float("nan")
        return out


class TestKernelGroupPacking:
    """The kernel path keeps every real query row out of the first query tile."""

    @pytest.fixture
    def fake(self, monkeypatch, kernel_mod):
        fake = _FakeKernel(kernel_mod)
        monkeypatch.setattr(kernel_mod, "can_run_kernel", lambda v: True)
        monkeypatch.setattr(kernel_mod, "wrap_nki", lambda fn: fake)
        return fake

    @pytest.mark.parametrize("tp_q, tp_out", [(False, True), (True, False)])
    def test_prefill_gqa(self, kernel_mod, fake, tp_q, tp_out):
        """Six query heads on two KV heads, two query groups for each head."""
        Bq, Bkv, S, D = 6, 2, 256, 64
        q = torch.randn(Bq, S, D)
        k = torch.randn(Bkv, S, D)
        v = torch.randn(Bkv, S, D)
        # The kernel path sends a BF16 bias. Give the reference the same values.
        bias = _sqrt_alibi(Bq, S, S, 0).clamp(min=MASK_VALUE)
        bias = bias.to(torch.bfloat16).float()
        expected = _sdpa(q, k.repeat_interleave(3, 0), v.repeat_interleave(3, 0), bias)

        out = kernel_mod.flash_attention_with_bias(
            q if tp_q else q.transpose(1, 2),
            k.transpose(1, 2),
            v,
            position_bias=bias,
            tp_q=tp_q,
            tp_out=tp_out,
        )
        assert len(fake.calls) == 1
        assert fake.calls[0]["q"].shape[0] == Bq * (S // 128)
        assert fake.calls[0]["position_bias"].shape == (Bq * (S // 128), 256, S)
        out = out.transpose(1, 2) if tp_out else out
        assert out.shape == (Bq, S, D)
        torch.testing.assert_close(out.float(), expected, rtol=1e-4, atol=1e-4)

    def test_decode_layout(self, kernel_mod, fake):
        """One query group: the valid rows go to rows 128 and up."""
        B, D, s_ctx, rows, q_rows, pos = 2, 64, 256, 3, 128, 160
        q = torch.randn(B, rows, D)
        k = torch.randn(B, s_ctx, D)
        v = torch.randn(B, s_ctx, D)
        bias = _sqrt_alibi(rows, 1, s_ctx, pos).squeeze(1).clamp(min=MASK_VALUE)
        bias = bias.to(torch.bfloat16).float().unsqueeze(0).expand(B, -1, -1)
        expected = _sdpa(q, k, v, bias)

        q_pad = F.pad(q.transpose(1, 2), (0, q_rows - rows))
        bias_pad = F.pad(bias, (0, 0, 0, q_rows - rows))
        out = kernel_mod.flash_attention_with_bias(
            q_pad,
            k.transpose(1, 2),
            v,
            position_bias=bias_pad,
            tp_q=False,
            tp_out=True,
        )
        assert len(fake.calls) == 1
        assert fake.calls[0]["q"].shape == (B, D, 256)
        assert out.shape == (B, D, q_rows)
        torch.testing.assert_close(
            out[:, :, :rows].transpose(1, 2).float(), expected, rtol=1e-4, atol=1e-4
        )

    @pytest.mark.parametrize("lnc", [1, 2])
    def test_kernel_grid_is_the_lnc_degree(self, kernel_mod, fake, monkeypatch, lnc):
        """The kernel runs on the logical NeuronCore degree of the process."""
        monkeypatch.setattr(kernel_mod, "get_logical_nc_config", lambda: lnc)
        B, S, D = 2, 128, 64
        kernel_mod.flash_attention_with_bias(
            torch.randn(B, D, S),
            torch.randn(B, D, S),
            torch.randn(B, S, D),
            position_bias=torch.zeros(B, S, S),
        )
        assert fake.grids == [lnc]
