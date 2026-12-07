# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen2 (Qwen2-7B-Instruct) component tests in CPU mode.

The MLP and attention cases run the NKI kernels in the NKI simulator.

The references come from the HF ``transformers.models.qwen2`` modules and from
``torch.nn.functional.scaled_dot_product_attention``. The code under ``src/``
does not make a reference.

- RoPE: the inverse frequencies and the cos/sin tables agree with the HF
  ``Qwen2RotaryEmbedding`` of the pinned Qwen2-7B-Instruct config (theta 1e6)
  at positions to 32767. RoPE has no weights, so this case uses the real
  config.
- Prefill attention scale (``src/attention.py``): the ``attention_cte`` kernel
  gets the softmax scale and the unscaled Q (a stand-in kernel records the
  call), and in the NKI simulator, on Q and K with large offsets in a few
  dimensions (as Qwen2's Q/K biases give), the kernel's error against FP32
  SDPA is at most 1.05x the error of BF16 SDPA.
- MLP (SiLU gated, chunked): prefill and decode at TP 4 and TP 2 against the
  HF ``Qwen2MLP``, through the MLP kernel in the NKI simulator. The tiny
  checkpoint has the real intermediate size, so each rank runs the chunks of
  the real model (2432 and 2304 columns at TP 4; 3200, 3200 and 3072 at TP 2).
- Attention: a single-step prefill (SP, 1024 tokens) and 4 decode steps on the
  same KV cache at TP 4 (1 KV head per rank) and TP 2 (2 KV heads per rank)
  against the HF ``Qwen2Attention``, through the NKI kernels in the simulator
  (``NKI_SIMULATOR=1``: the QKV kernel with the bias, the ``attention_cte``
  kernel with the softmax scale, the O projection and the decode kernel; at
  TP 2 the decode kernel reads the per-head block table).
- Segmented (chunked) prefill attention: 1224 tokens in chunks of 512 (the
  last chunk padded), where each chunk reads the earlier chunks from the
  paged KV cache, then 2 decode steps, at TP 4 and TP 2 against the HF
  ``Qwen2Attention``, through the NKI kernels in the simulator.
- Padding slots: a prefill step whose slot mapping ends in padding slots
  (-1) writes the real tokens to their slots and the padding tokens to the
  null block, and leaves the other cache blocks unchanged.

The MLP and attention cases use a tiny random-weight checkpoint
(``qwen2_test_utils.TINY_OVERRIDES``) and the default thresholds of
``assert_close_three_way`` (FP32 HF, BF16 HF, BF16 ``src/`` model). They run
the NKI kernels in the simulator, the code path of the device. The plugin's
torch fallbacks (CPU mode without the simulator) of single-step prefill
attention, decode attention and the MLP compute the attention scores and the
MLP intermediates in BF16, as the BF16 HF reference does, and the
tensor-parallel and MLP-chunk partial sums add more BF16 roundings. Their
error against FP32 is thus about that of the reference or larger, and the
three-way pass rule (BC of at least 0.99, or a sigma-ratio of at most 1.0) is
not a stable check of them. ``test_tiny_e2e.py`` runs the model through the
torch fallbacks end to end.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/qwen2/test/unit/test_components.py -v
"""

import pytest
import torch
import torch.nn.functional as F

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module
from qwen2_test_utils import (
    BLOCK_SIZE,
    LAYER_NAME,
    PINNED_CONFIG,
    attention_goldens,
    load_hf_config,
    make_tiny_checkpoint,
    mlp_goldens,
    run_attention,
    run_mlp,
    run_segmented_attention,
    tiny_hf_config,
    write_pinned_config,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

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

HEAD_DIM = 128
SCALE = HEAD_DIM**-0.5
# The prefill kernel error against FP32 is at most this multiple of the BF16
# SDPA error.
MAX_SCALE_ERROR_RATIO = 1.05


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_qwen2")))


def test_rope_matches_hf(tmp_path):
    from transformers.models.qwen2.modeling_qwen2 import (
        Qwen2RotaryEmbedding as HFRotary,
    )

    checkpoint = write_pinned_config(str(tmp_path))
    hf_rotary = HFRotary(load_hf_config(checkpoint))
    config = src_module("config").Qwen2Config.from_configs(
        PINNED_CONFIG, NeuronConfig()
    )
    rotary = src_module("model").Qwen2RotaryEmbedding(config)

    inv_freq = rotary._compute_inv_freq(torch.device("cpu"))
    torch.testing.assert_close(inv_freq, hf_rotary.inv_freq.float(), rtol=1e-6, atol=0)

    max_pos = PINNED_CONFIG["max_position_embeddings"]
    short = torch.arange(0, 9216, dtype=torch.int64)
    long = torch.arange(max_pos - 2048, max_pos, dtype=torch.int64)
    for positions, atol in ((short, 1e-4), (long, 1e-2)):
        x = torch.zeros(1, positions.numel(), 8, dtype=torch.float32)
        hf_cos, hf_sin = hf_rotary(x, positions[None])
        cos, sin = rotary(
            positions.to(torch.int32), device=torch.device("cpu"), dtype=torch.float32
        )
        torch.testing.assert_close(cos, hf_cos[0], rtol=0, atol=atol)
        torch.testing.assert_close(sin, hf_sin[0], rtol=0, atol=atol)


# =============================================================================
# Prefill attention scale (src/attention.py)
# =============================================================================


def _offset_qkv(heads: int, seq_len: int):
    """BF16 q, k and v of shape [heads, T, d].

    Eight dimensions of Q and K carry a large offset, as Qwen2's Q/K biases
    do, so the attention scores are large and the BF16 rounding of Q * scale
    shows in the output.
    """
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(heads, seq_len, HEAD_DIM, generator=gen)
    k = torch.randn(heads, seq_len, HEAD_DIM, generator=gen)
    v = torch.randn(heads, seq_len, HEAD_DIM, generator=gen)
    offset = torch.zeros(HEAD_DIM)
    offset[:8] = torch.tensor([24.0, -30.0, 18.0, 40.0, -22.0, 35.0, -27.0, 20.0])
    q = (q + offset).to(torch.bfloat16)
    k = (k + 0.5 * offset).to(torch.bfloat16)
    return q, k, v.to(torch.bfloat16)


def test_prefill_kernel_gets_scale_and_unscaled_q(monkeypatch):
    """The kernel call carries the softmax scale and the unchanged Q."""
    attention = src_module("attention")
    calls = []

    class _Kernel:
        def __getitem__(self, grid):
            def run(**kwargs):
                calls.append((grid, kwargs))
                return torch.zeros(1)

            return run

    monkeypatch.setattr(attention, "_can_use_flash_attention_kernel", lambda v: True)
    monkeypatch.setattr(attention, "_attention_cte", _Kernel())
    monkeypatch.setattr(attention, "get_logical_nc_config", lambda: 1)
    q, k, v = _offset_qkv(heads=2, seq_len=128)
    attention.causal_flash_attention(
        q.transpose(1, 2), k.transpose(1, 2), v, scale=SCALE, tp_q=False, tp_out=True
    )
    assert len(calls) == 1
    grid, kwargs = calls[0]
    assert grid == 1
    assert kwargs["scale"] == SCALE
    assert torch.equal(kwargs["q"], q.transpose(1, 2))
    assert kwargs["causal_mask"] is True
    assert kwargs["k_prior"] is None and kwargs["sliding_window"] == 0
    assert kwargs["global_cp_deg"] is None
    assert kwargs["softmax_dtype"] == torch.float32


def test_prefill_kernel_numerics_match_bf16_sdpa(monkeypatch):
    """In the NKI simulator, the prefill kernel error is that of BF16 SDPA."""
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    attention = src_module("attention")
    q, k, v = _offset_qkv(heads=2, seq_len=256)
    assert attention._can_use_flash_attention_kernel(v=v)

    out = attention.causal_flash_attention(
        q.transpose(1, 2), k.transpose(1, 2), v, scale=SCALE, tp_q=False, tp_out=True
    ).transpose(1, 2)  # [heads, T, d]

    ref = F.scaled_dot_product_attention(
        q.float()[None], k.float()[None], v.float()[None], is_causal=True, scale=SCALE
    )[0]
    bf16 = F.scaled_dot_product_attention(
        q[None], k[None], v[None], is_causal=True, scale=SCALE
    )[0]
    # For comparison: BF16 SDPA on Q * scale rounded to BF16 first.
    prescaled = F.scaled_dot_product_attention(
        (q * SCALE)[None], k[None], v[None], is_causal=True, scale=1.0
    )[0]

    def rms(x):
        return (x.float() - ref).pow(2).mean().sqrt().item()

    ratio = rms(out) / rms(bf16)
    print(
        f"error vs FP32: kernel {ratio:.4f}x BF16 SDPA, "
        f"Q * scale rounded first {rms(prescaled) / rms(bf16):.4f}x"
    )
    assert ratio <= MAX_SCALE_ERROR_RATIO, (
        f"The prefill attention error is {ratio:.4f}x that of BF16 SDPA."
    )


# =============================================================================
# MLP
# =============================================================================


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [4, 2])
@pytest.mark.parametrize(
    "phase, num_tokens",
    [
        pytest.param("prefill", MLP_PREFILL_TOKENS, id="prefill"),
        pytest.param("decode", MLP_DECODE_TOKENS, id="decode"),
    ],
)
def test_mlp(tiny_checkpoint, world_size: int, phase: str, num_tokens: int):
    """Three-way: the chunked SiLU MLP (MLP kernel, simulator) against HF Qwen2MLP."""
    goldens = mlp_goldens(tiny_checkpoint, num_tokens, MLP_SAMPLES)
    outputs = run_mlp(
        tiny_checkpoint,
        world_size,
        num_tokens,
        phase == "prefill",
        MLP_SAMPLES,
        nki_simulator=True,
    )
    assert_close_three_way(
        baseline=goldens["all_fp32"],
        expected=goldens["all_bf16"],
        actual=outputs,
        name=f"qwen2_mlp_{phase}/t{num_tokens}/tp{world_size}/n{MLP_SAMPLES}",
    )


# =============================================================================
# Attention
# =============================================================================


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [4, 2])
def test_attention_prefill_decode(tiny_checkpoint, world_size: int):
    """Three-way: single-step prefill, then decode steps on the paged KV cache."""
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
    P = PREFILL_LEN
    assert_close_three_way(
        baseline=[g[:P] for g in goldens["all_fp32"]],
        expected=[g[:P] for g in goldens["all_bf16"]],
        actual=prefill_out,
        name=f"qwen2_attn_prefill/seq{P}/tp{world_size}/n{ATTN_SAMPLES}",
    )
    assert_close_three_way(
        baseline=[g[P:] for g in goldens["all_fp32"]],
        expected=[g[P:] for g in goldens["all_bf16"]],
        actual=decode_out,
        name=(
            f"qwen2_attn_decode/ctx{P}+{DECODE_STEPS}/tp{world_size}/n{ATTN_SAMPLES}"
        ),
    )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [4, 2])
def test_attention_segmented_prefill(tiny_checkpoint, world_size: int):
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
        nki_simulator=True,
    )
    P = SEGMENTED_PREFILL_LEN
    assert_close_three_way(
        baseline=[g[:P] for g in goldens["all_fp32"]],
        expected=[g[:P] for g in goldens["all_bf16"]],
        actual=prefill_out,
        name=f"qwen2_attn_segmented_prefill/seq{P}/tp{world_size}/n{ATTN_SAMPLES}",
    )
    assert_close_three_way(
        baseline=[g[P:] for g in goldens["all_fp32"]],
        expected=[g[P:] for g in goldens["all_bf16"]],
        actual=decode_out,
        name=(
            f"qwen2_attn_segmented_decode/ctx{P}+{SEGMENTED_DECODE_STEPS}"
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
    config = src_module("config").Qwen2Config.from_configs(
        tiny_hf_config(), NeuronConfig()
    )
    attn = model_module.Qwen2Attention(config, layer_idx=0)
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
    cos, sin = model_module.Qwen2RotaryEmbedding(config)(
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
