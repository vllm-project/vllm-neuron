# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tests of the FP32-output projections and the vocabulary helpers (CPU).

1. ``test_o_proj_fp32_out_fallback``: the torch path of ``o_proj_fp32_out``
   gives the FP32 product of a BNdS attention output, without a BF16 rounding,
   and rejects a 3D input.
2. ``test_mlp_fp32_out_fallback``: the torch path of ``mlp_fp32_out`` gives the
   FP32 down projection of the SiLU-gated MLP.
3. ``test_mlp_fp32_out_kernel_gate``: the kernel gate sends a CPU tensor and a
   hidden size that is not a multiple of 128 to the torch path.
4. ``test_fp32_kernels_in_simulator``: in the NKI simulator, both functions
   take the kernel path, at a decode token count and at a prefill token
   count. The output projection kernel gives the FP32 product with no BF16
   rounding, and the MLP kernel agrees with an FP32 reference.
5. ``test_padded_vocab``: the vocabulary padding of the ``lm_head`` shards and
   the -inf mask of the padded columns.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/granite4_vision/test/unit/test_fp32_projections.py -v
"""

import pytest
import torch

from _local_src import src_module


def test_o_proj_fp32_out_fallback():
    """The FP32 product of a BNdS attention output, with no BF16 rounding."""
    o_proj_fp32_out = src_module("fp32_projections").o_proj_fp32_out
    torch.manual_seed(42)
    # 5 heads of 64, the per-rank attention output of TP 8.
    B, N, D, S, H = 2, 5, 64, 3, 256
    attn = torch.randn(B, N, D, S, dtype=torch.bfloat16)
    weight = torch.randn(N * D, H, dtype=torch.bfloat16)

    out = o_proj_fp32_out(attn, weight)
    assert out.dtype == torch.float32
    assert out.shape == (B, S, H)
    x = attn.permute(0, 3, 1, 2).reshape(B, S, N * D).double()
    ref = x @ weight.double()
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-3)
    # A BF16 result would differ from the FP32 one by about one BF16 ULP.
    assert not torch.equal(out, out.to(torch.bfloat16).float())

    with pytest.raises(ValueError, match="4D"):
        o_proj_fp32_out(attn.reshape(B, N * D, S), weight)


def test_mlp_fp32_out_fallback():
    """The FP32 down projection of ``silu(x @ gate) * (x @ up)``."""
    mlp_fp32_out = src_module("fp32_projections").mlp_fp32_out
    torch.manual_seed(42)
    T, H, inter = 3, 256, 512
    x = torch.randn(T, H, dtype=torch.bfloat16)
    gate = torch.randn(H, inter, dtype=torch.bfloat16) * 0.05
    up = torch.randn(H, inter, dtype=torch.bfloat16) * 0.05
    down = torch.randn(inter, H, dtype=torch.bfloat16) * 0.05

    out = mlp_fp32_out(x, gate, up, down)
    assert out.dtype == torch.float32
    assert out.shape == (T, H)
    act = torch.nn.functional.silu(x @ gate) * (x @ up)
    ref = act.double() @ down.double()
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-4)


def test_mlp_fp32_out_kernel_gate():
    """A CPU tensor and a hidden size off the 128 grid take the torch path."""
    can_use = src_module("fp32_projections").can_use_mlp_cte_kernel
    assert not can_use(torch.zeros(4, 2048), torch.zeros(2048, 256))
    assert not can_use(torch.zeros(4, 200), torch.zeros(200, 256))


@pytest.mark.parametrize("num_tokens", [1, 4, 128])
def test_fp32_kernels_in_simulator(monkeypatch, num_tokens):
    """The kernels give FP32 results at decode and prefill token counts."""
    from nkilib.core.utils.common_types import OProjAttentionLayout, QuantizationType

    from vllm_neuron.functional.attention.o_proj import _can_use_kernel

    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    fp32_projections = src_module("fp32_projections")
    torch.manual_seed(42)

    # Output projection of a BNdS attention output: 5 heads of 64, as on each
    # rank at TP 8.
    attn = torch.randn(1, 5, 64, num_tokens, dtype=torch.bfloat16)
    weight = torch.randn(320, 640, dtype=torch.bfloat16) * 0.05
    assert _can_use_kernel(
        attn, weight, QuantizationType.NONE, OProjAttentionLayout.BNdS
    )
    out = fp32_projections.o_proj_fp32_out(attn, weight)
    assert out.dtype == torch.float32
    ref = attn.permute(0, 3, 1, 2).reshape(1, num_tokens, 320).double()
    ref = ref @ weight.double()
    print(f"o_proj T={num_tokens}: max error {(out.double() - ref).abs().max():.3e}")
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-4)
    assert not torch.equal(out, out.to(torch.bfloat16).float())

    # MLP. The kernel has BF16 operands, so the bound is 2% of the largest
    # output; the measured error is about 0.3%.
    x = torch.randn(num_tokens, 640, dtype=torch.bfloat16)
    gate = torch.randn(640, 512, dtype=torch.bfloat16) * 0.05
    up = torch.randn(640, 512, dtype=torch.bfloat16) * 0.05
    down = torch.randn(512, 640, dtype=torch.bfloat16) * 0.05
    assert fp32_projections.can_use_mlp_cte_kernel(x, gate)
    out = fp32_projections.mlp_fp32_out(x, gate, up, down)
    assert out.dtype == torch.float32
    assert out.shape == (num_tokens, 640)
    xd = x.double()
    act = torch.nn.functional.silu(xd @ gate.double()) * (xd @ up.double())
    ref = act @ down.double()
    err = (out.double() - ref).abs().max().item()
    scale = ref.abs().max().item()
    print(f"mlp T={num_tokens}: max error {err:.3e}, max |ref| {scale:.3e}")
    assert err <= 0.02 * scale


def test_padded_vocab():
    """The vocabulary pads to whole shards, and the pad columns get -inf."""
    model_mod = src_module("model")
    # The 100,352 ids divide by the TP 8 of the integration test: no padding.
    assert model_mod.padded_vocab_size(100352, 8) == 100352
    assert model_mod.padded_vocab_size(100352, 40) == 100360

    # The last of 40 shards of 100360 columns holds 2509 columns, of which the
    # last 8 are padding.
    shard = 100360 // 40
    logits = torch.zeros(2, shard)
    out = model_mod.mask_padded_vocab(logits, 100352, torch.tensor(39))
    assert torch.isinf(out[:, -8:]).all()
    assert torch.isfinite(out[:, : shard - 8]).all()
    out = model_mod.mask_padded_vocab(logits, 100352, 0)
    assert torch.isfinite(out).all()
