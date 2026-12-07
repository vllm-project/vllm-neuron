# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MiMo (MiMo-7B-RL) component tests in CPU mode (torch fallbacks and NKI simulator).

The references come from the HF ``transformers.models.qwen2`` modules (see
``mimo_test_utils``). The code under ``src/`` does not make a reference.

- RoPE: the inverse frequencies and the cos/sin tables agree with the HF
  ``Qwen2RotaryEmbedding`` of the pinned MiMo-7B-RL config (theta 640000), at
  positions to 32767. RoPE has no weights, so this case uses the real config.
- RMSNorm: ``MiMoRMSNorm`` gives the same bits as the HF ``Qwen2RMSNorm`` for
  a BF16 input, and a BF16 output for the FP32 residual stream.
- MLP: prefill and decode at TP 2 and TP 4 against the HF ``Qwen2MLP``. The
  output of each rank is FP32 (the FP32 TP reduction).
- Attention: prefill (SP, 1024 tokens, flash attention) and 4 decode steps
  on the same KV cache at TP 2 and TP 4 against the HF ``Qwen2Attention``,
  with the Q/K/V biases, through the NKI kernels in the simulator
  (``NKI_SIMULATOR=1``: the QKV, flash-attention, O projection and decode
  kernels). Each rank holds one KV head: at TP 2 as MiMo-7B has at TP 8, at
  TP 4 with 2 copies of each KV head, as MiMo-7B has at TP 16.
- Segmented (chunked) prefill attention: 1224 tokens in chunks of 512 (the
  last chunk padded), where each chunk reads the earlier chunks from the
  paged KV cache, then 2 decode steps, at TP 2 and TP 4 against the HF
  ``Qwen2Attention``. This is the prefill path of a prompt longer than
  ``max_num_batched_tokens``; the integration test does not reach it. Each
  case runs once through the NKI kernels in the simulator (the QKV,
  segmented-attention, O projection and decode kernels) and once through the
  torch fallbacks.
- Padding slots: a prefill step whose slot mapping ends in padding slots
  (-1) writes the real tokens to their slots and the padding tokens to the
  null block, and leaves the other cache blocks unchanged.

The MLP and attention cases use a tiny random-weight checkpoint
(``mimo_test_utils.TINY_OVERRIDES``) and the default thresholds of
``assert_close_three_way`` (FP32 HF, BF16 HF, BF16 ``src/`` model).

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/mimo/test/unit/test_components.py -v
"""

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module
from mimo_test_utils import (
    BLOCK_SIZE,
    LAYER_NAME,
    PINNED_CONFIG,
    TINY_TP,
    TINY_TP_REPLICATED_KV,
    attention_goldens,
    make_tiny_checkpoint,
    mlp_goldens,
    qwen2_config,
    run_attention,
    run_mlp,
    run_segmented_attention,
    tiny_hf_config,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

TP_SIZES = [TINY_TP, TINY_TP_REPLICATED_KV]
PREFILL_LEN = 1024
DECODE_STEPS = 4
# Two full 512-token chunks and one chunk of 200 tokens and 312 padding tokens.
SEGMENTED_PREFILL_LEN = 1224
SEGMENTED_DECODE_STEPS = 2
ATTN_SAMPLES = 2
MLP_SAMPLES = 4
# The serving tests use max_num_seqs 4, so one decode step has 4 tokens.
MLP_DECODE_TOKENS = 4
MLP_PREFILL_TOKENS = 256


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_mimo")))


def test_rope_matches_hf():
    from transformers.models.qwen2.modeling_qwen2 import (
        Qwen2RotaryEmbedding as HFRotary,
    )

    hf_rotary = HFRotary(qwen2_config(PINNED_CONFIG))
    config = src_module("config").MiMoConfig.from_configs(PINNED_CONFIG, NeuronConfig())
    rotary = src_module("model").MiMoRotaryEmbedding(config)

    assert float(hf_rotary.attention_scaling) == 1.0
    inv_freq = rotary._compute_inv_freq(torch.device("cpu"))
    torch.testing.assert_close(inv_freq, hf_rotary.inv_freq.float(), rtol=1e-6, atol=0)

    max_pos = PINNED_CONFIG["max_position_embeddings"]
    short = torch.arange(0, 4096, dtype=torch.int64)
    long = torch.arange(max_pos - 2048, max_pos, dtype=torch.int64)
    for positions, atol in ((short, 1e-5), (long, 1e-2)):
        x = torch.zeros(1, positions.numel(), 8, dtype=torch.float32)
        hf_cos, hf_sin = hf_rotary(x, positions[None])
        cos, sin = rotary(
            positions.to(torch.int32), device=torch.device("cpu"), dtype=torch.float32
        )
        torch.testing.assert_close(cos, hf_cos[0], rtol=0, atol=atol)
        torch.testing.assert_close(sin, hf_sin[0], rtol=0, atol=atol)


def test_rms_norm_matches_qwen2_rms_norm():
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

    hidden = 1024
    torch.manual_seed(42)
    weight = (1.0 + 0.1 * torch.randn(hidden)).to(torch.bfloat16)
    ours = src_module("model").MiMoRMSNorm(hidden, 1e-5, torch.bfloat16)
    ref = Qwen2RMSNorm(hidden, eps=1e-5).to(torch.bfloat16)
    with torch.no_grad():
        ours.weight.copy_(weight)
        ref.weight.copy_(weight)

    x = (torch.randn(64, hidden) * 3).to(torch.bfloat16)
    got = ours(x)
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got, ref(x), rtol=0, atol=0)

    # The residual stream is FP32. The norm still gives the kernels BF16, and
    # it equals the HF norm of the same values to one BF16 rounding.
    x32 = torch.randn(64, hidden) * 3
    got32 = ours(x32)
    assert got32.dtype == torch.bfloat16
    torch.testing.assert_close(got32.float(), ref.float()(x32), rtol=2**-7, atol=1e-6)


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", TP_SIZES)
@pytest.mark.parametrize(
    "phase, num_tokens",
    [
        pytest.param("prefill", MLP_PREFILL_TOKENS, id="prefill"),
        pytest.param("decode", MLP_DECODE_TOKENS, id="decode"),
    ],
)
def test_mlp(tiny_checkpoint, world_size: int, phase: str, num_tokens: int):
    """Three-way: the SwiGLU MLP against the HF Qwen2MLP."""
    goldens = mlp_goldens(tiny_checkpoint, num_tokens, MLP_SAMPLES)
    outputs = run_mlp(
        tiny_checkpoint, world_size, num_tokens, phase == "prefill", MLP_SAMPLES
    )
    assert all(o.dtype == torch.float32 for o in outputs), "the TP sum is FP32"
    assert_close_three_way(
        baseline=goldens["all_fp32"],
        expected=goldens["all_bf16"],
        actual=outputs,
        name=f"mimo_mlp_{phase}/t{num_tokens}/tp{world_size}/n{MLP_SAMPLES}",
    )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", TP_SIZES)
def test_attention_prefill_decode(tiny_checkpoint, world_size: int):
    """Three-way: attention prefill, then decode steps on the paged KV cache.

    The workers run the NKI kernels in the simulator, the code path of the
    device. The torch fallback of the decode kernel rounds the QKV projection
    to BF16 before it adds the bias, and its decode error on this checkpoint
    is about 1.3 times the error of the HF BF16 reference. The segmented
    prefill test runs both paths.
    """
    goldens = attention_goldens(
        tiny_checkpoint, PREFILL_LEN, DECODE_STEPS, ATTN_SAMPLES
    )
    prefill_out, decode_out = run_attention(
        tiny_checkpoint,
        world_size,
        PREFILL_LEN,
        DECODE_STEPS,
        ATTN_SAMPLES,
        nki_simulator=True,
    )
    assert all(o.dtype == torch.float32 for o in prefill_out + decode_out)
    P = PREFILL_LEN
    assert_close_three_way(
        baseline=[g[:P] for g in goldens["all_fp32"]],
        expected=[g[:P] for g in goldens["all_bf16"]],
        actual=prefill_out,
        name=f"mimo_attn_prefill/seq{P}/tp{world_size}/n{ATTN_SAMPLES}",
    )
    assert_close_three_way(
        baseline=[g[P:] for g in goldens["all_fp32"]],
        expected=[g[P:] for g in goldens["all_bf16"]],
        actual=decode_out,
        name=f"mimo_attn_decode/ctx{P}+{DECODE_STEPS}/tp{world_size}/n{ATTN_SAMPLES}",
    )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", TP_SIZES)
@pytest.mark.parametrize("nki_simulator", [True, False], ids=["nki", "torch"])
def test_attention_segmented_prefill(
    tiny_checkpoint, world_size: int, nki_simulator: bool
):
    """Three-way: chunked prefill through the segmented branch, then decode."""
    goldens = attention_goldens(
        tiny_checkpoint, SEGMENTED_PREFILL_LEN, SEGMENTED_DECODE_STEPS, ATTN_SAMPLES
    )
    prefill_out, decode_out = run_segmented_attention(
        tiny_checkpoint,
        world_size,
        SEGMENTED_PREFILL_LEN,
        SEGMENTED_DECODE_STEPS,
        ATTN_SAMPLES,
        nki_simulator,
    )
    P = SEGMENTED_PREFILL_LEN
    path = "nki" if nki_simulator else "torch"
    assert_close_three_way(
        baseline=[g[:P] for g in goldens["all_fp32"]],
        expected=[g[:P] for g in goldens["all_bf16"]],
        actual=prefill_out,
        name=(
            f"mimo_attn_segmented_prefill/{path}/seq{P}/tp{world_size}/n{ATTN_SAMPLES}"
        ),
    )
    assert_close_three_way(
        baseline=[g[P:] for g in goldens["all_fp32"]],
        expected=[g[P:] for g in goldens["all_bf16"]],
        actual=decode_out,
        name=(
            f"mimo_attn_segmented_decode/{path}/ctx{P}+{SEGMENTED_DECODE_STEPS}"
            f"/tp{world_size}/n{ATTN_SAMPLES}"
        ),
    )


class _SingleRankTPGroup:
    """The TP group of a single rank, without a process group."""

    world_size = 1
    rank_in_group = 0
    device_group = None


def test_prefill_padding_slots_write_the_null_block(monkeypatch):
    """Padding slots (-1) of a prefill step go to the null block, not the last block."""
    model_module = src_module("model")
    monkeypatch.setattr(model_module, "get_tp_group", lambda: _SingleRankTPGroup())
    # One KV head, so that a single rank holds one KV head.
    config = src_module("config").MiMoConfig.from_configs(
        tiny_hf_config(num_key_value_heads=1), NeuronConfig()
    )
    attn = model_module.MiMoAttention(config, layer_idx=0)
    torch.manual_seed(42)
    with torch.no_grad():
        for param in attn.parameters():
            param.normal_(0.0, 0.05)

    num_blocks, real_tokens, padded_tokens = 4, 40, 64
    shape = (num_blocks, attn.num_key_value_heads_per_rank, BLOCK_SIZE, config.head_dim)
    sentinel = 7.0
    attn.k_cache = torch.full(shape, sentinel, dtype=torch.bfloat16)
    attn.v_cache = torch.full(shape, sentinel, dtype=torch.bfloat16)

    # Sequence block i is cache block i + 1. Block 0 is the null block.
    slots = torch.cat(
        [
            BLOCK_SIZE + torch.arange(real_tokens, dtype=torch.long),
            torch.full((padded_tokens - real_tokens,), -1, dtype=torch.long),
        ]
    )
    positions = torch.cat(
        [
            torch.arange(real_tokens, dtype=torch.int32),
            torch.zeros(padded_tokens - real_tokens, dtype=torch.int32),
        ]
    )
    cos, sin = model_module.MiMoRotaryEmbedding(config)(
        positions, device=torch.device("cpu"), dtype=torch.bfloat16
    )
    metadata = {
        LAYER_NAME: {
            "max_query_len": padded_tokens,
            "decode_token_threshold": 1,
            "slot_mapping": slots,
            "block_size": BLOCK_SIZE,
            "block_table_tensor": torch.arange(1, num_blocks, dtype=torch.int32)[None],
            "cached_seq_len": None,
            "kv_segment_size": None,
        }
    }
    hidden = (torch.randn(padded_tokens, config.hidden_size) * 0.5).to(torch.bfloat16)
    attn.forward_prefill(hidden, positions, (cos, sin), metadata)

    for cache in (attn.k_cache, attn.v_cache):
        flat = cache.permute(0, 2, 1, 3).reshape(num_blocks * BLOCK_SIZE, -1)
        written = (flat != sentinel).any(dim=-1)
        # The real tokens fill slots 32 to 71: block 1 and 8 slots of block 2.
        assert written[BLOCK_SIZE : BLOCK_SIZE + real_tokens].all()
        assert not written[BLOCK_SIZE + real_tokens :].any(), (
            "A padding slot wrote a cache block of a live sequence."
        )
        # The padding tokens write slot 0 of the null block.
        assert written[0]
