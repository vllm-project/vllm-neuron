# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""ALiBi layout tests for Bloom in CPU mode (pure torch, random weights).

The attention kernels have no ALiBi input, so ``src/model.py`` puts the bias
into 5 pad dims of each 128-dim head (see the module docstring there). These
tests check that layout against the HuggingFace ALiBi formula:
  1. The per-head slopes equal ``build_alibi_tensor`` of HF Bloom.
  2. The augmented Q'/K'/V' attention equals the HF ALiBi attention, for one
     rank of TP 1 and of TP 2, at positions that cross the 256 split of the
     position features.
  3. In bfloat16, the pad dims give the bias with a small error.
  4. The position features and the prefill QKV column tiles.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/bloom/test/unit/test_alibi.py -v
"""

import pytest
import torch

from _local_src import src_module

NUM_HEADS = 16
HEAD_DIM = 64
HIDDEN = 1024
PADDED_HEAD_DIM = 128


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


def _hf_slopes(num_heads: int) -> torch.Tensor:
    """Read the per-head slopes from the HF ALiBi tensor (key position 1)."""
    from transformers.models.bloom.modeling_bloom import build_alibi_tensor

    alibi = build_alibi_tensor(
        torch.ones(1, 2, dtype=torch.long), num_heads, torch.float32
    )
    return alibi[:, 0, 1]


@pytest.mark.parametrize("num_heads", [16, 12])
def test_alibi_slopes_match_hf(num_heads):
    """The slopes equal the HF slopes, also for a head count that is not 2^n."""
    alibi_slopes = src_module("model").alibi_slopes
    torch.testing.assert_close(alibi_slopes(num_heads), _hf_slopes(num_heads))


def _augmented_heads(x, positions, w_hf, b_hf, rank, world_size, dtype):
    """Return the per-head Q', K', V' [nh, T, 128] of the augmented layout.

    The result is fp64 for an fp64 dtype. Otherwise the result is fp32.
    """
    model = src_module("model")
    w = model.build_augmented_qkv_weight(w_hf, NUM_HEADS, rank, world_size, dtype)
    b = model.build_augmented_qkv_bias(b_hf, NUM_HEADS, rank, world_size, dtype)
    features = model.alibi_position_features(positions, dtype)
    x_aug = torch.cat([x.to(dtype), features], dim=-1)
    # The kernels accumulate in fp32 and write the projection in dtype.
    acc = torch.float64 if dtype == torch.float64 else torch.float32
    qkv = (x_aug.to(acc) @ w.to(acc) + b.to(acc)).to(dtype).to(acc)
    nh = NUM_HEADS // world_size
    q, k, v = qkv.split(nh * PADDED_HEAD_DIM, dim=-1)
    shape = (-1, nh, PADDED_HEAD_DIM)
    return [t.view(shape).transpose(0, 1) for t in (q, k, v)]


@pytest.mark.parametrize("rank,world_size", [(0, 1), (1, 2)])
@pytest.mark.parametrize("start", [0, 3000])
def test_augmented_dims_give_hf_alibi_attention(rank, world_size, start):
    """The augmented attention equals the HF ALiBi attention.

    The reference applies the HF formula ``q.k / sqrt(d) + slope * j`` with a
    causal mask. Softmax removes the ``-slope * i`` term of the layout.

    This test checks the algebra of the layout, so both sides use fp64. In
    fp32 at start 3000, the term ``slope * j`` is near 2300, and the fp32
    rounding of that term alone is near the tolerance.
    test_bf16_alibi_bias_error_is_small checks the precision.
    """
    model = src_module("model")
    T = 300  # The positions cross the 256 split of the position features.
    nh = NUM_HEADS // world_size
    heads = slice(rank * nh, (rank + 1) * nh)
    w_hf = torch.randn(3 * HIDDEN, HIDDEN) * 0.03
    b_hf = torch.randn(3 * HIDDEN) * 0.1
    dense_w = torch.randn(HIDDEN, HIDDEN) * 0.03
    x = torch.randn(T, HIDDEN)
    positions = torch.arange(start, start + T)

    f64 = torch.float64
    q, k, v = _augmented_heads(x, positions, w_hf, b_hf, rank, world_size, f64)
    scale = HEAD_DIM**-0.5
    causal = torch.triu(torch.full((T, T), float("-inf"), dtype=f64), diagonal=1)
    probs = torch.softmax(q @ k.transpose(1, 2) * scale + causal, dim=-1)
    ctx = probs @ v  # [nh, T, 128]
    o_pad = model.build_padded_o_proj_weight(dense_w, NUM_HEADS, rank, world_size, f64)
    out = ctx.transpose(0, 1).reshape(T, -1) @ o_pad

    # HF reference: per-head q, k, v from the (head, 3, d) layout.
    fused = (x.to(f64) @ w_hf.to(f64).t() + b_hf.to(f64)).view(
        T, NUM_HEADS, 3, HEAD_DIM
    )
    q_r, k_r, v_r = (fused[:, heads, i].transpose(0, 1) for i in range(3))
    slopes = _hf_slopes(NUM_HEADS)[heads].to(f64)
    alibi = slopes[:, None, None] * positions.to(f64)[None, None, :]
    ref_probs = torch.softmax(
        q_r @ k_r.transpose(1, 2) * scale + alibi + causal, dim=-1
    )
    ref_ctx = (ref_probs @ v_r).transpose(0, 1).reshape(T, nh * HEAD_DIM)
    ref_out = ref_ctx @ dense_w[
        :, heads.start * HEAD_DIM : heads.stop * HEAD_DIM
    ].t().to(f64)

    torch.testing.assert_close(probs, ref_probs, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-4)
    # The V' pad dims are zero, so the context pad dims are zero.
    assert ctx[..., HEAD_DIM:].abs().max() == 0


@pytest.mark.parametrize("start", [0, 4000])
def test_bf16_alibi_bias_error_is_small(start):
    """In bf16, the pad dims give the ALiBi key bias with a small error.

    The HF bf16 path rounds ``slope * j`` to bf16 (relative error 2^-9). The
    layout splits the coefficient into two bf16 values, so the error is
    smaller.
    """
    T = 256
    w_hf = torch.zeros(3 * HIDDEN, HIDDEN)
    b_hf = torch.zeros(3 * HIDDEN)
    x = torch.zeros(T, HIDDEN)
    positions = torch.arange(start, start + T)
    q, k, _ = _augmented_heads(x, positions, w_hf, b_hf, 0, 1, torch.bfloat16)
    scale = HEAD_DIM**-0.5
    # With zero weights, only the pad dims give a score.
    scores = q @ k.transpose(1, 2) * scale  # [nh, Tq, Tk]
    relative = scores - scores[:, :, :1]
    slopes = _hf_slopes(NUM_HEADS)
    expected = slopes[:, None, None] * (positions - start).float()[None, None, :]
    expected = expected.expand_as(relative)
    max_bias = (slopes.max() * (start + T)).item()
    err = (relative - expected).abs().max().item()
    assert err <= 1e-4 * max_bias, (
        f"ALiBi bias error {err} is too large (max {max_bias})."
    )


def test_position_features_and_qkv_tiles():
    """The position split is exact, and the prefill QKV tiles cover the width."""
    model = src_module("model")
    positions = torch.tensor([0, 1, 255, 256, 300, 2047, 65535])
    features = model.alibi_position_features(positions, torch.bfloat16)
    assert features.shape == (positions.shape[0], model.POSITION_FEATURE_WIDTH)
    high, low = features[:, 0].float(), features[:, 1].float()
    # Both parts are exact in bfloat16, so the position is exact.
    assert torch.equal(high * 256 + low, positions.float())
    assert torch.count_nonzero(features[:, 2:]) == 0
    assert (HIDDEN + model.POSITION_FEATURE_WIDTH) % 256 == 0

    # TP 1 of bloom-560m: 3 x 16 heads x 128 = 6144 columns, two kernel calls.
    assert model.qkv_prefill_tiles(6144) == [(0, 4096), (4096, 6144)]
    # TP 2: 3072 columns, one call.
    assert model.qkv_prefill_tiles(3072) == [(0, 3072)]
    for width in (384, 1536, 6144, 12288):
        tiles = model.qkv_prefill_tiles(width)
        assert tiles[0][0] == 0 and tiles[-1][1] == width
        assert all(a[1] == b[0] for a, b in zip(tiles, tiles[1:]))
        assert all(
            end - start <= 4096 and start % PADDED_HEAD_DIM == 0 for start, end in tiles
        )
