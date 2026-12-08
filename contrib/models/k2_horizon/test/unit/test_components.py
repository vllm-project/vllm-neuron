# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""K2 Horizon component tests (CPU).

1. ``test_rmsnorm_matches_remote_code``: the grouped RMSNorm of
   ``src/model.py`` gives the same values as the remote ``K2HorizonRMSNorm``
   of the pinned revision (4 groups of 1024, eps 1e-6), in FP32 and in BF16,
   and its result is not the one of a single-group RMSNorm.
   ``test_norm_groups_change_the_logits``: on the tiny checkpoint, the remote
   model with 1 norm group instead of 4 moves the logits past the accuracy
   bound of ``test_tiny_e2e.py``, so that test would catch a wrong grouping.
2. ``test_rope_matches_remote_code``: the RoPE tables of ``src/model.py`` are
   equal to those of the remote rotary embedding at every position up to
   32767, with the real config (theta 1e7, full head dim of 128).
3. ``test_prefill_padding_slots_write_the_null_block``: the prefill KV write
   sends a padding slot (-1) to the null block and leaves the blocks of the
   sequence past its tokens unchanged.
4. ``test_attention_prefill_decode``: the layer-0 attention at TP 2 (16 query
   heads and 4 KV heads per rank) and TP 8 (4 query heads and 1 KV head per
   rank, as K2-Horizon-7B has at TP 8) on a tiny random-weight checkpoint: a
   256-token single-step prefill and 4 decode steps on the same paged KV
   cache, through the NKI kernels in the simulator and through the torch
   fallbacks.
5. ``test_attention_segmented_prefill``: a 1224-token prefill in chunks of
   512 (the last chunk padded, the padding written to the null block), each
   chunk reading the earlier chunks from the KV cache, then 2 decode steps,
   at TP 2 through the NKI kernels in the simulator and through the torch
   fallbacks.

Attention accuracy rule (4 and 5): against the FP32 remote HF attention, the
L-inf error of the output must be at most 5x that of the BF16 remote HF
attention, with a floor of 1% of the largest FP32 value
(``assert_within_bf16_error``).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/k2_horizon/test/unit/test_components.py -v
"""

import copy
import types

import pytest
import torch

from _local_src import src_module
from k2_horizon_test_utils import (
    BLOCK_SIZE,
    DEVICE_TP,
    NULL_BLOCK,
    PINNED_CONFIG,
    TINY_TP,
    assert_within_bf16_error,
    attention_goldens,
    load_remote_config,
    make_tiny_checkpoint,
    metadata_path,
    remote_module,
    remote_reference_loader,
    run_attention,
    run_segmented_attention,
)


@pytest.fixture(scope="module")
def metadata_dir() -> str:
    return metadata_path()


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_k2_horizon_comp")))


# =============================================================================
# 1. Grouped RMSNorm
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_rmsnorm_matches_remote_code(metadata_dir, dtype):
    """src grouped RMSNorm == remote K2HorizonRMSNorm, bit for bit."""
    hidden = PINNED_CONFIG["hidden_size"]
    groups = PINNED_CONFIG["layernorm_num_groups"]
    eps = PINNED_CONFIG["rms_norm_eps"]
    remote = remote_module(metadata_dir)

    gen = torch.Generator().manual_seed(0)
    weight = (1.0 + 0.1 * torch.randn(hidden, generator=gen)).to(dtype)
    # Groups with different scales, so that one RMS over the whole vector
    # differs from the RMS of each group.
    scale = torch.tensor([0.5, 1.0, 2.0, 4.0]).repeat_interleave(hidden // groups)
    x = (torch.randn(37, hidden, generator=gen) * scale).to(dtype)

    want_norm = remote.K2HorizonRMSNorm(hidden_size=hidden, n_groups=groups, eps=eps)
    want_norm.weight.data = weight.clone()
    got_norm = src_module("model").K2HorizonRMSNorm(hidden, groups, eps, dtype)
    got_norm.weight.data = weight.clone()
    with torch.no_grad():
        want = want_norm(x)
        got = got_norm(x)
        single = src_module("model").K2HorizonRMSNorm(hidden, 1, eps, dtype)
        single.weight.data = weight.clone()
        ungrouped = single(x)

    assert got.dtype == want.dtype == dtype
    assert torch.equal(got, want)
    assert (ungrouped.float() - want.float()).abs().max().item() > 0.5


def test_rmsnorm_refuses_groups_that_do_not_divide():
    with pytest.raises(ValueError, match="layernorm_num_groups"):
        src_module("model").K2HorizonRMSNorm(4096, 3, 1e-6, torch.bfloat16)


def test_norm_groups_change_the_logits(tiny_checkpoint):
    """With 1 norm group, the logits fail the accuracy rule of the e2e test.

    The rule of ``test_tiny_e2e.py``: the L-inf error against FP32 is at most
    5x the BF16 reference error, which has a floor of 1% of the largest FP32
    logit.
    """
    ids = torch.randint(0, 512, (1, 40), generator=torch.Generator().manual_seed(3))
    grouped_fp32 = remote_reference_loader(tiny_checkpoint, torch.float32)
    grouped_bf16 = remote_reference_loader(tiny_checkpoint, torch.bfloat16)
    one_group = load_remote_config(tiny_checkpoint)
    one_group.layernorm_num_groups = 1
    single_fp32 = remote_reference_loader(
        tiny_checkpoint, torch.float32, config=one_group
    )
    with torch.no_grad():
        fp32 = grouped_fp32(input_ids=ids).logits.float()
        bf16 = grouped_bf16(input_ids=ids).logits.float()
        single = single_fp32(input_ids=ids).logits.float()
    base_err = max((bf16 - fp32).abs().max().item(), 0.01 * fp32.abs().max().item())
    group_err = (single - fp32).abs().max().item()
    print(f"base_linf={base_err:.5f} one_group_linf={group_err:.5f}")
    assert group_err > 5.0 * base_err


# =============================================================================
# 2. RoPE
# =============================================================================


def test_rope_matches_remote_code(metadata_dir):
    """src RoPE == remote RoPE (FP32) at every position below 32768."""
    remote = remote_module(metadata_dir)
    config = src_module("config").K2HorizonConfig.from_configs(
        copy.deepcopy(PINNED_CONFIG)
    )
    rotary = src_module("model").K2HorizonRotaryEmbedding(config)
    positions = torch.arange(32768, dtype=torch.int32)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)

    remote_rotary = remote.K2HorizonRotaryEmbedding(
        config=load_remote_config(metadata_dir)
    )
    x = torch.zeros(1, dtype=torch.float32)
    want_cos, want_sin = remote_rotary(x, positions[None].to(torch.int64))
    want_cos, want_sin = want_cos[0], want_sin[0]

    assert cos.shape == want_cos.shape == (32768, 128)
    torch.testing.assert_close(cos, want_cos, rtol=0, atol=1e-6)
    torch.testing.assert_close(sin, want_sin, rtol=0, atol=1e-6)


# =============================================================================
# 3. Padding slots of the prefill KV write
# =============================================================================


def test_prefill_padding_slots_write_the_null_block():
    """Padding slots (-1) go to the null block; the sequence blocks are kept."""
    attention_cls = src_module("model").K2HorizonAttention
    num_blocks, nkh, head_dim, tokens = 4, 1, 8, 6
    # 4 real tokens at slots 32..35 (block 1), then 2 padding slots.
    slots = torch.tensor([32, 33, 34, 35, -1, -1], dtype=torch.long)
    fake = types.SimpleNamespace(
        k_cache=torch.zeros(num_blocks, nkh, BLOCK_SIZE, head_dim),
        v_cache=torch.zeros(num_blocks, nkh, BLOCK_SIZE, head_dim),
        head_dim=head_dim,
        num_key_value_heads_per_rank=nkh,
    )
    k = torch.arange(1, tokens + 1, dtype=torch.float32)[None, :, None].expand(
        nkh, tokens, head_dim
    )
    v = -k
    attention_cls._write_paged_kv_cache(fake, k, v, slots, BLOCK_SIZE)

    for t in range(4):
        assert torch.all(fake.k_cache[1, 0, t] == t + 1)
        assert torch.all(fake.v_cache[1, 0, t] == -(t + 1))
    # The rest of block 1 and the last block (where -1 would wrap) are untouched.
    assert torch.all(fake.k_cache[1, 0, 4:] == 0)
    assert torch.all(fake.k_cache[num_blocks - 1] == 0)
    assert torch.all(fake.k_cache[2] == 0)
    # The padding tokens went to slot 0 of the null block.
    assert fake.k_cache[NULL_BLOCK, 0, 0, 0].item() in (5.0, 6.0)
    assert torch.all(fake.k_cache[NULL_BLOCK, 0, 1:] == 0)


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
@pytest.mark.parametrize(
    "world_size", [pytest.param(TINY_TP, id="tp2"), pytest.param(DEVICE_TP, id="tp8")]
)
def test_attention_prefill_decode(tiny_checkpoint, world_size, nki_simulator):
    prefill_out, decode_out = run_attention(
        tiny_checkpoint,
        world_size,
        PREFILL_LEN,
        DECODE_STEPS,
        N_SAMPLES,
        nki_simulator=nki_simulator,
    )
    goldens = attention_goldens(tiny_checkpoint, PREFILL_LEN + DECODE_STEPS, N_SAMPLES)
    _check_attention(prefill_out, decode_out, goldens, PREFILL_LEN, f"tp{world_size}")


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
