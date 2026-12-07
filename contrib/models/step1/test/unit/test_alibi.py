# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""ALiBi slope and bias tests for Step1 in CPU mode.

The reference is ``step1_test_utils.reference_alibi_bias``, a transcription of
``build_alibi_cache`` in the HF ``modeling_step1.py``: ``-slope[h] *
sqrt(i - j)`` for ``j <= i`` and ``-inf`` above the diagonal. The tests check:
  1. The slopes of 48 heads (Step-Audio-EditX), 12 heads (the tiny test model)
     and 8 heads, against the HF formula.
  2. The prefill bias of one sequence, of two packed sequences, and of a
     bucket-padded sequence.
  3. The decode bias of two requests at different positions, for the head
     split of TP 1, TP 8 and TP 16.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/step1/test/unit/test_alibi.py -v
"""

import pytest
import torch

import step1_test_utils as U
from _local_src import src_module

NUM_HEADS = 48
NUM_KV_HEADS = 4


def _assert_bias_matches(actual: torch.Tensor, reference: torch.Tensor, name: str):
    """Compare a bias of ``src/`` with the HF bias.

    The HF bias marks a masked entry with -inf. The bias of ``src/`` marks it
    with ``ALIBI_MASK_VALUE``, which is finite. The visible entries must agree.
    """
    mask_value = src_module("model").ALIBI_MASK_VALUE
    ref_masked = torch.isinf(reference)
    masked = actual == mask_value
    assert torch.equal(ref_masked, masked), f"{name}: the mask differs"
    torch.testing.assert_close(
        actual[~masked], reference[~ref_masked], rtol=1e-6, atol=1e-6, msg=name
    )


@pytest.mark.parametrize("n_heads", [48, 12, 8])
def test_slopes_match_hf_formula(n_heads):
    """The slopes for all heads, with and without the extra-slope branch."""
    slopes = src_module("model").step_alibi_slopes(n_heads)
    assert slopes.dtype == torch.float32
    torch.testing.assert_close(
        slopes, U.reference_alibi_slopes(n_heads).float(), rtol=1e-6, atol=0
    )
    if n_heads == 48:
        # 32 slopes 2^(-8k/32), then 16 slopes 2^(-4(2k-1)/32).
        assert slopes[0].item() == pytest.approx(2.0 ** (-8 / 32))
        assert slopes[32].item() == pytest.approx(2.0 ** (-4 / 32))


def test_prefill_bias_matches_hf():
    """One sequence and two packed sequences of 160 and 96 tokens."""
    model_mod = src_module("model")
    slopes = model_mod.step_alibi_slopes(NUM_HEADS)
    len_a, len_b = 160, 96
    ref_a = U.reference_alibi_bias(len_a, NUM_HEADS, torch.float32)
    ref_b = U.reference_alibi_bias(len_b, NUM_HEADS, torch.float32)

    bias = model_mod.build_prefill_alibi_bias(
        slopes, torch.arange(len_a), torch.float32
    )
    assert bias.shape == (NUM_HEADS, len_a, len_a)
    _assert_bias_matches(bias, ref_a, "one sequence")

    # Each packed sequence sees only its own tokens.
    positions = torch.cat([torch.arange(len_a), torch.arange(len_b)])
    bias = model_mod.build_prefill_alibi_bias(slopes, positions, torch.float32)
    _assert_bias_matches(bias[:, :len_a, :len_a], ref_a, "packed A")
    _assert_bias_matches(bias[:, len_a:, len_a:], ref_b, "packed B")
    assert torch.all(bias[:, len_a:, :len_a] == model_mod.ALIBI_MASK_VALUE)
    assert torch.all(bias[:, :len_a, len_a:] == model_mod.ALIBI_MASK_VALUE)


def test_prefill_bias_of_padded_bucket():
    """Bucket pad tokens repeat the last position and see only themselves.

    The model runner pads a prefill to its bucket with the last real position.
    The real rows keep the bias of the unpadded sequence, and each pad row
    sees one key (itself), so its softmax stays finite.
    """
    model_mod = src_module("model")
    slopes = model_mod.step_alibi_slopes(NUM_HEADS)
    length, pad = 200, 56
    positions = torch.cat(
        [torch.arange(length), torch.full((pad,), length - 1, dtype=torch.long)]
    )
    bias = model_mod.build_prefill_alibi_bias(slopes, positions, torch.bfloat16)
    assert bias.dtype == torch.bfloat16
    assert torch.isfinite(bias.float()).all()
    ref = U.reference_alibi_bias(length, NUM_HEADS, torch.bfloat16)
    _assert_bias_matches(bias[:, :length, :length], ref, "real rows")
    assert torch.all(bias[:, :length, length:] == model_mod.ALIBI_MASK_VALUE)
    visible = bias[:, length:, :] != model_mod.ALIBI_MASK_VALUE
    expected = torch.zeros(pad, length + pad, dtype=torch.bool)
    expected[torch.arange(pad), length + torch.arange(pad)] = True
    for head in range(NUM_HEADS):
        assert torch.equal(visible[head], expected), f"head {head}"


@pytest.mark.parametrize("tp_size", [1, 8, 16])
def test_decode_bias_matches_hf(tp_size):
    """Two requests at positions 160 and 96, for each rank of the head split.

    Batch entry ``b * kv_per_rank + kvh`` holds the Q heads of KV head ``kvh``,
    one row per head, then zero pad rows up to 128. A row equals the last row
    of the HF bias of length ``position + 1``.
    """
    model_mod = src_module("model")
    s_ctx, q_rows = 256, 128
    positions = torch.tensor([160, 96])
    heads_per_rank = NUM_HEADS // tp_size
    kv_per_rank = max(NUM_KV_HEADS // tp_size, 1)
    groups = heads_per_rank // kv_per_rank
    slopes = model_mod.step_alibi_slopes(NUM_HEADS)
    refs = {
        pos: U.reference_alibi_bias(pos + 1, NUM_HEADS, torch.float32)[:, -1, :]
        for pos in positions.tolist()
    }

    for rank in range(tp_size):
        heads = list(range(rank * heads_per_rank, (rank + 1) * heads_per_rank))
        bias = model_mod.build_decode_alibi_bias(
            slopes[heads], positions, 2, kv_per_rank, s_ctx, q_rows, torch.float32
        )
        assert bias.shape == (2 * kv_per_rank, q_rows, s_ctx)
        for b, pos in enumerate(positions.tolist()):
            for kvh in range(kv_per_rank):
                entry = bias[b * kv_per_rank + kvh]
                for g in range(groups):
                    head = heads[kvh * groups + g]
                    row = entry[g]
                    torch.testing.assert_close(
                        row[: pos + 1], refs[pos][head], rtol=1e-6, atol=1e-6
                    )
                    assert torch.all(row[pos + 1 :] == model_mod.ALIBI_MASK_VALUE)
                assert torch.all(entry[groups:] == 0)
