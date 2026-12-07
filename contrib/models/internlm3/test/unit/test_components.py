# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""InternLM3 component tests (CPU).

1. ``test_llama_reference_matches_remote_code``: the remote modeling code of
   the pinned revision and the transformers Llama model (the HF reference of
   the integration test) give the same logits for the same random weights.
2. ``test_rope_matches_remote_code``: the RoPE tables of ``src/model.py`` are
   equal to those of the remote rotary embedding at every position up to
   32767, with the real config (dynamic NTK scaling, theta 5e7).
   ``test_remote_rope_changes_past_original_context``: past 32768 positions
   the remote tables change, which is why the factory refuses a longer model
   length.
3. ``test_prefill_padding_slots_write_the_null_block``: the prefill KV write
   sends a padding slot (-1) to the null block and leaves the blocks of the
   sequence past its tokens unchanged.
4. ``test_attention_prefill_decode``: the layer-0 attention at TP 2 and TP 4
   (1 KV head per rank; at TP 4 each KV head is replicated on 2 ranks) on a
   tiny random-weight checkpoint: a 256-token single-step prefill and 4 decode
   steps on the same paged KV cache, through the NKI kernels in the simulator
   and through the torch fallbacks.
5. ``test_attention_segmented_prefill``: a 1224-token prefill in chunks of
   512 (the last chunk padded, the padding written to the null block), each
   chunk reading the earlier chunks from the KV cache, then 2 decode steps,
   at TP 2 through the NKI kernels in the simulator and through the torch
   fallbacks.

Attention accuracy rule (4 and 5): against the FP32 HF Llama attention, the
L-inf error of the output must be at most 5x that of the BF16 HF Llama
attention, with a floor of 1% of the largest FP32 value
(``assert_within_bf16_error``).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/internlm3/test/unit/test_components.py -v
"""

import copy
import types

import pytest
import torch

from _local_src import src_module
from internlm3_test_utils import (
    BLOCK_SIZE,
    DEVICE_TP,
    NULL_BLOCK,
    PINNED_CONFIG,
    TINY_TP,
    assert_within_bf16_error,
    attention_goldens,
    llama_reference_config,
    load_remote_config,
    make_tiny_checkpoint,
    metadata_path,
    remote_modeling_code,
    run_attention,
    run_segmented_attention,
)


@pytest.fixture(scope="module")
def metadata_dir() -> str:
    return metadata_path()


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_internlm3_comp")))


def _remote_module(metadata_dir: str):
    """Return the remote ``modeling_internlm3`` module of the pinned revision."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    with remote_modeling_code():
        cls = get_class_from_dynamic_module(
            "modeling_internlm3.InternLM3ForCausalLM", metadata_dir
        )
    import sys

    return sys.modules[cls.__module__]


# =============================================================================
# 1. HF reference
# =============================================================================


def test_llama_reference_matches_remote_code(metadata_dir):
    """The remote InternLM3 model and the transformers Llama model agree."""
    from transformers import LlamaForCausalLM

    remote = _remote_module(metadata_dir)
    small = {
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 1000,
    }
    remote_cfg = load_remote_config(metadata_dir)
    for k, v in small.items():
        setattr(remote_cfg, k, v)
    remote_cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    remote_model = remote.InternLM3ForCausalLM(remote_cfg).float().eval()

    llama_cfg = llama_reference_config({**copy.deepcopy(PINNED_CONFIG), **small})
    llama_cfg._attn_implementation = "eager"
    llama_model = LlamaForCausalLM(llama_cfg).float().eval()
    llama_model.load_state_dict(remote_model.state_dict(), strict=True)

    ids = torch.randint(
        0, small["vocab_size"], (2, 48), generator=torch.Generator().manual_seed(1)
    )
    with torch.no_grad():
        want = remote_model(input_ids=ids, use_cache=False).logits
        got = llama_model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


# =============================================================================
# 2. RoPE
# =============================================================================


def _remote_rope_tables(metadata_dir: str, positions: torch.Tensor):
    remote = _remote_module(metadata_dir)
    rotary = remote.InternLM3RotaryEmbedding(config=load_remote_config(metadata_dir))
    x = torch.zeros(1, dtype=torch.float32)
    cos, sin = rotary(x, positions[None].to(torch.int64))
    return cos[0], sin[0]


def test_rope_matches_remote_code(metadata_dir):
    """src RoPE == remote RoPE (FP32) at every position below 32768."""
    config = src_module("config").InternLM3Config.from_configs(
        copy.deepcopy(PINNED_CONFIG)
    )
    rotary = src_module("model").InternLM3RotaryEmbedding(config)
    positions = torch.arange(32768, dtype=torch.int32)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)
    want_cos, want_sin = _remote_rope_tables(metadata_dir, positions)
    assert cos.shape == want_cos.shape == (32768, 128)
    torch.testing.assert_close(cos, want_cos, rtol=0, atol=1e-6)
    torch.testing.assert_close(sin, want_sin, rtol=0, atol=1e-6)


def test_remote_rope_changes_past_original_context(metadata_dir):
    """Past 32768 positions the remote dynamic NTK scaling changes the RoPE base."""
    config = src_module("config").InternLM3Config.from_configs(
        copy.deepcopy(PINNED_CONFIG)
    )
    rotary = src_module("model").InternLM3RotaryEmbedding(config)
    positions = torch.arange(40000, dtype=torch.int32)
    cos, _ = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)
    want_cos, _ = _remote_rope_tables(metadata_dir, positions)
    assert (cos[1:100] - want_cos[1:100]).abs().max().item() > 1e-3


# =============================================================================
# 3. Padding slots of the prefill KV write
# =============================================================================


def test_prefill_padding_slots_write_the_null_block():
    """Padding slots (-1) go to the null block; the sequence blocks are kept."""
    attention_cls = src_module("model").InternLM3Attention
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
    "world_size", [pytest.param(TINY_TP, id="tp2"), pytest.param(DEVICE_TP, id="tp4")]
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
