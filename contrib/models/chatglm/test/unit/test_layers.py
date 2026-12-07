# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Component tests for ChatGLM in CPU mode: weight layout, RoPE and decode linear.

The tests check:
  1. ``select_qkv_rows`` at TP 1, 2, 4, 8 and 16 on the ChatGLM3-6B geometry:
     each rank gets its Q heads and the KV group of those heads, and the Q/K
     rows are in the order of ``chatglm_test_utils.rotate_half_row_order``.
  2. The RoPE of the model (rotate_half on the permuted head with the cos/sin
     tables of ``ChatGLMRotaryEmbedding``) equals the interleaved partial
     RoPE of the reference followed by the same row order, in FP32, and gives
     the same attention scores. In BF16 the two agree to the BF16 rounding.
  3. ``linear_fp32_acc``: the CPU path adds the bias and the column scale in
     FP32 and rounds once; the FP32 output keeps the TP partial in FP32; the
     NKI kernel is not admitted on CPU; the kernel module imports.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/chatglm/test/unit/test_layers.py -v
"""

import pytest
import torch

import chatglm_reference as R
import chatglm_test_utils as U
from _local_src import src_module

HEADS, GROUPS, HEAD_DIM, HIDDEN = 32, 2, 128, 64


@pytest.mark.parametrize("world_size", [1, 2, 4, 8, 16])
def test_select_qkv_rows_shards_and_permutes(world_size):
    """Each rank holds its Q heads and the KV group of those heads."""
    model = src_module("model")
    rows = (HEADS + 2 * GROUPS) * HEAD_DIM
    weight = torch.randn(rows, HIDDEN)
    order = torch.tensor(U.rotate_half_row_order(HEAD_DIM))
    nh = HEADS // world_size
    for rank in range(world_size):
        out = model.select_qkv_rows(
            weight, rank, HEADS, GROUPS, HEAD_DIM, HEAD_DIM // 2, world_size
        )
        groups = (
            [rank // (world_size // GROUPS)]
            if world_size >= GROUPS
            else list(
                range(rank * GROUPS // world_size, (rank + 1) * GROUPS // world_size)
            )
        )
        # Every Q head of the rank uses one of the rank's KV groups.
        for j in range(nh):
            assert (rank * nh + j) // (HEADS // GROUPS) in groups

        def head(start, h):
            return weight[start + h * HEAD_DIM : start + (h + 1) * HEAD_DIM]

        q = [head(0, rank * nh + j)[order] for j in range(nh)]
        k = [head(HEADS * HEAD_DIM, g)[order] for g in groups]
        v = [head((HEADS + GROUPS) * HEAD_DIM, g) for g in groups]
        torch.testing.assert_close(out, torch.cat(q + k + v), rtol=0, atol=0)


def _model_rope(x, positions, dtype):
    """The model's RoPE on heads ``x`` [heads, T, Dh] in the permuted layout."""
    model = src_module("model")
    config = src_module("config").ChatGLMConfig(kv_channels=HEAD_DIM)
    cos, sin = model.ChatGLMRotaryEmbedding(config)(positions, x.device, dtype)
    cos = torch.cat([cos, cos], dim=-1).unsqueeze(0)
    sin = torch.cat([sin, sin], dim=-1).unsqueeze(0)
    return x * cos + model._rotate_half(x) * sin


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_permuted_rope_matches_interleaved_rope(dtype):
    """rotate_half on the permuted head equals the original interleaved RoPE."""
    torch.manual_seed(0)
    T, heads = 300, 4
    order = torch.tensor(U.rotate_half_row_order(HEAD_DIM))
    positions = torch.arange(T) * 7  # positions up to 2,093
    q = torch.randn(T, heads, HEAD_DIM).to(dtype)
    k = torch.randn(T, heads, HEAD_DIM).to(dtype)

    cache = R.rope_cache(positions, HEAD_DIM, 10000.0, dtype)
    q_ref = R.apply_rope(q, cache)[..., order].transpose(0, 1)
    k_ref = R.apply_rope(k, cache)[..., order].transpose(0, 1)
    q_out = _model_rope(q[..., order].transpose(0, 1), positions, dtype)
    k_out = _model_rope(k[..., order].transpose(0, 1), positions, dtype)

    if dtype == torch.float32:
        torch.testing.assert_close(q_out, q_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(k_out, k_ref, rtol=1e-5, atol=1e-5)
    else:
        # The same products and sums in BF16; the order of the two products
        # in the sum can differ, so allow the BF16 rounding of the result.
        torch.testing.assert_close(q_out.float(), q_ref.float(), rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(k_out.float(), k_ref.float(), rtol=1e-2, atol=2e-2)

    # The permutation is the same for Q and K, so the scores do not change.
    scores_ref = R.apply_rope(q, cache).transpose(0, 1) @ R.apply_rope(
        k, cache
    ).transpose(0, 1).transpose(1, 2)
    scores_out = q_out @ k_out.transpose(1, 2)
    if dtype == torch.float32:
        torch.testing.assert_close(scores_out, scores_ref, rtol=1e-4, atol=1e-3)


def test_rope_pass_dims_are_unchanged():
    """The dims that do not rotate get cos 1 and sin 0."""
    model = src_module("model")
    config = src_module("config").ChatGLMConfig(kv_channels=HEAD_DIM)
    cos, sin = model.ChatGLMRotaryEmbedding(config)(
        torch.arange(64), torch.device("cpu"), torch.bfloat16
    )
    assert cos.shape == sin.shape == (64, HEAD_DIM // 2)
    pairs = HEAD_DIM // 4
    assert torch.all(cos[:, pairs:] == 1) and torch.all(sin[:, pairs:] == 0)
    assert torch.all(cos[0, :pairs] == 1) and torch.all(sin[0, :pairs] == 0)


def test_linear_fp32_acc_rounds_once():
    """Bias and column scale in FP32, then one rounding to the input dtype."""
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    lin = src_module("linear_fp32_acc")
    torch.manual_seed(1)
    x = torch.randn(4, 512).to(torch.bfloat16)
    w = (0.05 * torch.randn(512, 768)).to(torch.bfloat16)
    bias = torch.randn(1, 768).to(torch.bfloat16)
    scale = 128**-0.5

    exact = x.float() @ w.float() + bias.float()
    exact[:, :512] *= scale
    out = lin.linear_fp32_acc(x, w, bias=bias, scale_cols=512, col_scale=scale)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, exact.to(torch.bfloat16), rtol=0, atol=0)

    # A [N] bias gives the same result as a [1, N] bias.
    out_1d = lin.linear_fp32_acc(x, w, bias=bias[0], scale_cols=512, col_scale=scale)
    torch.testing.assert_close(out_1d, out, rtol=0, atol=0)

    # fp32_out keeps the partial in FP32 for the all-reduce.
    partial = lin.linear_fp32_acc(x, w, fp32_out=True)
    assert partial.dtype == torch.float32
    torch.testing.assert_close(partial, x.float() @ w.float(), rtol=1e-6, atol=1e-5)

    # The NKI kernel does not run on CPU tensors.
    assert not lin._can_use_kernel(x, w, bias, get_logical_nc_config())


def test_linear_fp32_acc_kernel_module_imports():
    """The NKI kernel module imports, and its torch reference matches the helper."""
    kernel = src_module("kernels.linear_fp32_acc_tkg")
    assert callable(kernel.linear_fp32_acc_tkg)
    assert kernel.P_MAX == 128 and kernel.MAX_K == 8192
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    w = torch.full((256, 8), 0.5, dtype=torch.bfloat16)
    out = kernel.linear_fp32_acc_tkg_torch_ref(x=x, w=w, scale_cols=4, col_scale=2.0)
    assert out["out"].tolist() == [[256.0] * 4 + [128.0] * 4] * 2
