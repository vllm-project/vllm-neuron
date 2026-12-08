# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Orion component tests (CPU).

1. ``test_layernorm_matches_torch``: ``OrionLayerNorm`` (weight and bias) is
   ``torch.nn.LayerNorm`` within BF16 rounding, and it is not an RMSNorm.
2. ``test_rope_matches_reference``: the RoPE tables of ``src/model.py`` are
   equal to the FP32 tables of the HF model (``rotate_half`` layout, theta
   10000) at every position up to 4095.
3. ``test_prefill_padding_slots_write_the_null_block``: the prefill KV write
   with 2 KV heads per rank sends a padding slot (-1) to the null block and
   leaves the blocks of the sequence past its tokens unchanged.
4. ``test_attention_prefill_decode``: the layer-0 attention at TP 2 (5 query
   heads and 5 KV heads per rank, the per-rank geometry of Orion-14B-Base at
   TP 8) on a tiny random-weight checkpoint: a 256-token single-step prefill
   and 4 decode steps on the same paged KV cache, through the NKI kernels in
   the simulator and through the torch fallbacks.
5. ``test_attention_segmented_prefill``: a 1224-token prefill in chunks of
   512 (the last chunk padded, the padding written to the null block), each
   chunk reading the earlier chunks from the KV cache, then 2 decode steps, at
   TP 2 through the NKI kernels in the simulator and through the torch
   fallbacks.

Attention accuracy rule (4 and 5): against the FP32 reference attention, the
L-inf error of the output must be at most 5x that of the BF16 reference
attention, with a floor of 1% of the largest FP32 value
(``assert_within_bf16_error``).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/orion/test/unit/test_components.py -v
"""

import copy
import types

import pytest
import torch

from _local_src import src_module
from orion_test_utils import (
    BLOCK_SIZE,
    NULL_BLOCK,
    PINNED_CONFIG,
    TINY_TP,
    assert_within_bf16_error,
    attention_goldens,
    make_tiny_checkpoint,
    reference_config,
    reference_rope_tables,
    run_attention,
    run_segmented_attention,
)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_orion_comp")))


# =============================================================================
# 1. LayerNorm
# =============================================================================


def test_layernorm_matches_torch():
    """OrionLayerNorm (weight and bias) is nn.LayerNorm, the norm of HF Orion."""
    layernorm_cls = src_module("model").OrionLayerNorm
    hidden = PINNED_CONFIG["hidden_size"]
    eps = PINNED_CONFIG["rms_norm_eps"]
    torch.manual_seed(42)
    x = (torch.randn(64, hidden) * 3 + 0.5).to(torch.bfloat16)
    weight = (torch.rand(hidden) + 0.5).to(torch.bfloat16)
    bias = (torch.randn(hidden) * 0.1).to(torch.bfloat16)

    ours = layernorm_cls(hidden, eps, torch.bfloat16)
    ref = torch.nn.LayerNorm(hidden, eps=eps)
    with torch.no_grad():
        ours.weight.copy_(weight)
        ours.bias.copy_(bias)
        ref.weight.copy_(weight.float())
        ref.bias.copy_(bias.float())
        out = ours(x)
        want = ref(x.float())
    assert out.dtype == torch.bfloat16
    # One BF16 rounding of the FP32 result.
    torch.testing.assert_close(out.float(), want, rtol=2**-8, atol=2**-8)

    # Orion is not RMSNorm: the mean subtraction and the bias change the result.
    xf = x.float()
    rms = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    assert (out.float() - rms * weight.float()).abs().max() > 0.1


# =============================================================================
# 2. RoPE
# =============================================================================


def test_rope_matches_reference():
    """src RoPE == the FP32 RoPE tables of HF Orion at every position below 4096."""
    config = src_module("config").OrionConfig.from_configs(copy.deepcopy(PINNED_CONFIG))
    rotary = src_module("model").OrionRotaryEmbedding(config)
    positions = torch.arange(
        PINNED_CONFIG["max_position_embeddings"], dtype=torch.int32
    )
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)
    want_cos, want_sin = reference_rope_tables(reference_config(PINNED_CONFIG))
    assert cos.shape == want_cos.shape == (4096, 128)
    torch.testing.assert_close(cos, want_cos, rtol=0, atol=1e-5)
    torch.testing.assert_close(sin, want_sin, rtol=0, atol=1e-5)


# =============================================================================
# 3. Padding slots of the prefill KV write
# =============================================================================


def test_prefill_padding_slots_write_the_null_block():
    """Padding slots (-1) go to the null block; the sequence blocks are kept."""
    attention_cls = src_module("model").OrionAttention
    num_blocks, nkh, head_dim, tokens = 4, 2, 8, 6
    # 4 real tokens at slots 32..35 (block 1), then 2 padding slots.
    slots = torch.tensor([32, 33, 34, 35, -1, -1], dtype=torch.long)
    fake = types.SimpleNamespace(
        k_cache=torch.zeros(num_blocks, nkh, BLOCK_SIZE, head_dim),
        v_cache=torch.zeros(num_blocks, nkh, BLOCK_SIZE, head_dim),
        head_dim=head_dim,
        num_key_value_heads_per_rank=nkh,
    )
    # Head h of token t has the value 10 * h + t + 1.
    values = torch.arange(1, tokens + 1, dtype=torch.float32)[None, :]
    values = values + 10 * torch.arange(nkh, dtype=torch.float32)[:, None]
    k = values[:, :, None].expand(nkh, tokens, head_dim)
    v = -k
    attention_cls._write_paged_kv_cache(fake, k, v, slots, BLOCK_SIZE)

    for h in range(nkh):
        for t in range(4):
            assert torch.all(fake.k_cache[1, h, t] == 10 * h + t + 1)
            assert torch.all(fake.v_cache[1, h, t] == -(10 * h + t + 1))
    # The rest of block 1 and the last block (where -1 would wrap) are untouched.
    assert torch.all(fake.k_cache[1, :, 4:] == 0)
    assert torch.all(fake.k_cache[num_blocks - 1] == 0)
    assert torch.all(fake.k_cache[2] == 0)
    # The padding tokens went to slot 0 of the null block.
    for h in range(nkh):
        assert fake.k_cache[NULL_BLOCK, h, 0, 0].item() in (10 * h + 5, 10 * h + 6)
    assert torch.all(fake.k_cache[NULL_BLOCK, :, 1:] == 0)


# =============================================================================
# 4. and 5. Attention on CPU ranks
# =============================================================================

PREFILL_LEN = 256
DECODE_STEPS = 4
SEGMENTED_PREFILL_LEN = 1224
SEGMENTED_DECODE_STEPS = 2
N_SAMPLES = 2


def _check_attention(prefill_out, decode_out, goldens, prefill_len, label):
    for s, (pre, dec) in enumerate(zip(prefill_out, decode_out)):
        fp32, bf16 = goldens["fp32"][s], goldens["bf16"][s]
        assert pre.shape == fp32[:prefill_len].shape
        assert_within_bf16_error(
            f"{label} sample {s} prefill",
            pre,
            fp32[:prefill_len],
            bf16[:prefill_len],
        )
        steps = dec.shape[0]
        assert_within_bf16_error(
            f"{label} sample {s} decode",
            dec,
            fp32[prefill_len : prefill_len + steps],
            bf16[prefill_len : prefill_len + steps],
        )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("nki_simulator", [True, False], ids=["nki", "torch"])
def test_attention_prefill_decode(tiny_checkpoint, nki_simulator):
    prefill_out, decode_out = run_attention(
        tiny_checkpoint,
        TINY_TP,
        PREFILL_LEN,
        DECODE_STEPS,
        N_SAMPLES,
        nki_simulator=nki_simulator,
    )
    goldens = attention_goldens(tiny_checkpoint, PREFILL_LEN + DECODE_STEPS, N_SAMPLES)
    _check_attention(prefill_out, decode_out, goldens, PREFILL_LEN, "tp2")


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("nki_simulator", [True, False], ids=["nki", "torch"])
def test_attention_segmented_prefill(tiny_checkpoint, nki_simulator):
    prefill_out, decode_out = run_segmented_attention(
        tiny_checkpoint,
        TINY_TP,
        SEGMENTED_PREFILL_LEN,
        SEGMENTED_DECODE_STEPS,
        1,
        nki_simulator=nki_simulator,
    )
    goldens = attention_goldens(
        tiny_checkpoint, SEGMENTED_PREFILL_LEN + SEGMENTED_DECODE_STEPS, 1
    )
    _check_attention(
        prefill_out, decode_out, goldens, SEGMENTED_PREFILL_LEN, "segmented tp2"
    )
