# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Nemotron-NAS component and tiny-model tests in CPU mode (torch fallbacks).

The references come from ``test/decilm_reference.py``, a torch transcription of
the checkpoint's ``modeling_decilm.py``. The code under ``src/`` does not make
a reference.

- RoPE: the Llama-3 scaled cos/sin tables of the pinned config agree with the
  reference formula at positions 0 to 8999 and at 32767, 65535 and 131071.
  RoPE has no weights, so this case uses the real config.
- Padding slots: a prefill step whose slot mapping ends in padding slots (-1)
  writes the real tokens to their slots and the padding tokens to the null
  block, and leaves the other cache blocks unchanged.
- Tiny model, single-step prefill and decode: a random 3-layer checkpoint (an
  attention layer with 2 KV heads, a no-op attention layer and an attention
  layer with 1 KV head) at TP 2 and TP 4, a 96-token prefill and 3 decode
  steps on the same paged KV cache, against the FP32 and BF16 reference
  (three-way), over 8 prompts.
- Tiny model, segmented (chunked) prefill and decode: the same checkpoint at
  TP 2, a 1224-token prompt in chunks of 512 tokens (the last chunk padded,
  the padding written to the null block), where each chunk reads the earlier
  chunks from the paged KV cache, then 3 decode steps, three-way, over 4
  prompts. The integration test does not reach this path: its prompts
  prefill in one step.

The three-way checks use the default thresholds of ``assert_close_three_way``
(FP32 reference, BF16 reference, BF16 ``src/`` model). Its Bhattacharyya gate
compares two error histograms of 100 bins, so each case pools the errors of
several prompts and steps (at least 8192 logits).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/nemotron_nas/test/unit/test_components.py -v
"""

from functools import partial

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close, assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module
from decilm_reference import reference_cos_sin, reference_last_logits
from nemotron_nas_test_utils import (
    BLOCK_SIZE,
    NUM_BLOCKS,
    PAD_SLOT_ID,
    PINNED_CONFIG,
    SEGMENT_SIZE,
    TINY_CONFIG,
    TINY_TP,
    make_tiny_checkpoint,
    run_tiny_decode,
    run_tiny_prefill,
    run_tiny_segmented_prefill,
    segmented_block_table,
    tiny_model_load,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

VOCAB_SIZE = TINY_CONFIG["vocab_size"]
PREFILL_LEN = 96
DECODE_STEPS = 3
NUM_PROMPTS = 8
# Two full 512-token chunks and one chunk of 200 tokens and 312 padding tokens.
SEGMENTED_PREFILL_LEN = 1224
SEGMENTED_NUM_PROMPTS = 4


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_nemotron_nas")))


def test_rope_matches_reference():
    """The Llama-3 scaled RoPE tables agree with the reference formula."""
    config = src_module("config").NemotronNasConfig.from_configs(
        PINNED_CONFIG, NeuronConfig()
    )
    rope = src_module("model").NemotronNasRotaryEmbedding(config)
    positions = torch.cat(
        [torch.arange(0, 9000), torch.tensor([32767, 65535, 131071])]
    ).to(torch.int32)

    cos, sin = rope(positions, device=torch.device("cpu"), dtype=torch.float32)
    ref_cos, ref_sin = reference_cos_sin(PINNED_CONFIG, positions, torch.float32)
    assert_close(cos, ref_cos, rtol=1e-5, atol=1e-5, name="rope_cos")
    assert_close(sin, ref_sin, rtol=1e-5, atol=1e-5, name="rope_sin")


class _SingleRankTPGroup:
    """The TP group of a single rank, without a process group."""

    world_size = 1
    rank_in_group = 0
    device_group = None


def test_prefill_padding_slots_write_the_null_block(monkeypatch):
    """Padding slots (-1) of a prefill step go to the null block, not the last block."""
    model_module = src_module("model")
    monkeypatch.setattr(model_module, "get_tp_group", lambda: _SingleRankTPGroup())
    config = src_module("config").NemotronNasConfig.from_configs(
        TINY_CONFIG, NeuronConfig()
    )
    attn = model_module.NemotronNasAttention(config, layer_idx=2)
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
            torch.full((padded_tokens - real_tokens,), PAD_SLOT_ID, dtype=torch.long),
        ]
    )
    positions = torch.cat(
        [
            torch.arange(real_tokens, dtype=torch.int32),
            torch.zeros(padded_tokens - real_tokens, dtype=torch.int32),
        ]
    )
    cos, sin = model_module.NemotronNasRotaryEmbedding(config)(
        positions, device=torch.device("cpu"), dtype=torch.bfloat16
    )
    metadata = {
        attn.layer_name: {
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


def _random_cases(num_prompts: int, prompt_len: int, seed: int) -> list:
    """Return ``(prompt, decode_tokens)`` pairs of random token ids."""
    generator = torch.Generator().manual_seed(seed)
    return [
        (
            torch.randint(0, VOCAB_SIZE, (prompt_len,), generator=generator),
            torch.randint(0, VOCAB_SIZE, (DECODE_STEPS,), generator=generator),
        )
        for _ in range(num_prompts)
    ]


def _references(checkpoint: str, cases: list) -> tuple[list, list]:
    fp32, bf16 = [], []
    for prompt, decode_tokens in cases:
        fp32 += reference_last_logits(checkpoint, torch.float32, prompt, decode_tokens)
        bf16 += reference_last_logits(checkpoint, torch.bfloat16, prompt, decode_tokens)
    return fp32, bf16


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [TINY_TP, 4])
def test_tiny_model_prefill_decode(tiny_checkpoint: str, world_size: int):
    """Three-way: single-step prefill, then decode steps on the paged KV cache.

    At TP 2 the first attention layer has 1 KV head per rank and the last one
    replicates its KV head on both ranks. At TP 4 both layers replicate.
    """
    from vllm_neuron.utils.executor import MPExecutor

    cases = _random_cases(NUM_PROMPTS, PREFILL_LEN, seed=42)
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(tiny_model_load, checkpoint=tiny_checkpoint),
        device="cpu",
    )
    block_table = torch.arange(NUM_BLOCKS, dtype=torch.int32)[None]
    actual = []
    for prompt, decode_tokens in cases:
        # Each prompt reuses slots 0 onward. The prefill overwrites them, and
        # the decode mask hides each slot after the current position.
        actual.append(run_tiny_prefill(executor, prompt))
        actual += run_tiny_decode(
            executor, decode_tokens, PREFILL_LEN, block_table, slot_offset=0
        )
    fp32, bf16 = _references(tiny_checkpoint, cases)

    assert len(actual) == len(fp32) == NUM_PROMPTS * (DECODE_STEPS + 1)
    assert all(row.shape == (VOCAB_SIZE,) for row in actual)
    assert_close_three_way(
        fp32, bf16, actual, name=f"nemotron_nas_tiny_prefill_decode/tp{world_size}"
    )


@pytest.mark.usefixtures("dist_cleanup")
def test_tiny_model_segmented_prefill_decode(tiny_checkpoint: str):
    """Three-way: chunked prefill through the segmented branch, then decode."""
    from vllm_neuron.utils.executor import MPExecutor

    assert SEGMENTED_PREFILL_LEN > 2 * SEGMENT_SIZE
    cases = _random_cases(SEGMENTED_NUM_PROMPTS, SEGMENTED_PREFILL_LEN, seed=7)
    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(tiny_model_load, checkpoint=tiny_checkpoint),
        device="cpu",
    )
    actual = []
    for prompt, decode_tokens in cases:
        actual.append(run_tiny_segmented_prefill(executor, prompt))
        actual += run_tiny_decode(
            executor,
            decode_tokens,
            SEGMENTED_PREFILL_LEN,
            segmented_block_table(),
            slot_offset=BLOCK_SIZE,
        )
    fp32, bf16 = _references(tiny_checkpoint, cases)

    assert len(actual) == len(fp32) == SEGMENTED_NUM_PROMPTS * (DECODE_STEPS + 1)
    assert_close_three_way(
        fp32, bf16, actual, name=f"nemotron_nas_tiny_segmented/tp{TINY_TP}"
    )
