# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Full-model tests of ChatGLM in CPU mode on a tiny random checkpoint.

The checkpoint has the layout of the published ChatGLM3 checkpoint (2 layers,
8 Q heads of 32 dims, 2 KV groups), written by
``chatglm_test_utils.write_tiny_checkpoint``. The model runs on ``MPExecutor``
CPU ranks through the torch fallbacks of the plugin's kernels (the NKI kernels
do not run in CPU mode). The reference is ``test/chatglm_reference.py``, an
independent torch transcription of the original model. The tests check:
  1. ``load_weights`` at TP 1, TP 2 and TP 4: the checkpoint mappings cover
     every parameter and every checkpoint key except the RoPE buffer, and each
     rank holds the expected slice of each tensor, with the Q/K rows in the
     rotate_half order.
  2. A 96-token prefill and 4 decode steps against the reference (FP32
     baseline, BF16 reference, three-way), at TP 1, TP 2 and TP 4. At TP 4
     each KV group is on 2 ranks.
  3. Pad slots (-1) in a padded prefill and in a padded decode batch: the
     logits and the KV cache of the live sequence equal those of a run without
     padding.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/chatglm/test/unit/test_tiny_model.py -v
"""

from functools import partial

import pytest
import torch

import chatglm_reference as R
import chatglm_test_utils as U

PROMPT_LEN = 96
DECODE_STEPS = 4
# 4 blocks of 32 hold the 100 positions. Block 0 is the null block.
SEQ_BLOCKS = [1, 2, 3, 4]
NUM_BLOCKS = 8


@pytest.fixture(autouse=True)
def _cpu_mode():
    from vllm_neuron import envs

    assert envs.VLLM_NEURON_CPU_MODE, "Run these tests with VLLM_NEURON_CPU_MODE=1."
    assert envs.is_native_backend(), (
        "These tests need the native route. Unset VLLM_NEURON_BACKEND or set it "
        "to neuron_native."
    )


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("chatglm_tiny"))
    return path, U.write_tiny_checkpoint(path)


def _run(world_size, model_load, *inputs):
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(world_size=world_size, model_load=model_load, device="cpu")
    executor.dispatch(*inputs)
    outputs = executor.collect(timeout=U.COLLECT_TIMEOUT_S)
    assert len(outputs) == world_size
    return outputs


def _token_ids(vocab_size: int, count: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(4, vocab_size, (count,), generator=generator)


def _reference_logits(checkpoint: str, ids: torch.Tensor, dtype: torch.dtype):
    """Prefill the prompt in one call, then one call per decode token."""
    ref = R.load_chatglm_reference(checkpoint, dtype)
    out = ref(ids[:PROMPT_LEN].unsqueeze(0))
    logits = [out.logits[0]]
    past = out.past_key_values
    for step in range(DECODE_STEPS):
        token = ids[PROMPT_LEN + step : PROMPT_LEN + step + 1].unsqueeze(0)
        out = ref(token, past_key_values=past)
        logits.append(out.logits[0])
        past = out.past_key_values
    return torch.cat(logits).float()


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_load_weights_matches_checkpoint(tiny_checkpoint, world_size):
    """Each rank holds its slice of every checkpoint tensor, in bfloat16.

    ``chatglm_test_utils.check_loaded_model`` runs on each rank and raises on
    the first wrong mapping, dtype or value.
    """
    checkpoint, config = tiny_checkpoint
    reports = _run(
        world_size,
        partial(U.load_and_check_model, checkpoint=checkpoint, config_dict=config),
        torch.zeros(1),
    )
    n_layers = config["num_layers"]
    for report in reports:
        n_params, n_keys = report.tolist()
        # 8 parameters in each layer (gate and up from one checkpoint key) and
        # 3 outside.
        assert n_params == 8 * n_layers + 3
        assert n_keys == 7 * n_layers + 3


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_prefill_and_decode_match_reference(tiny_checkpoint, world_size):
    """Prefill and decode logits against the reference (three-way)."""
    from vllm_neuron.accuracy.testing import assert_close_three_way

    checkpoint, config = tiny_checkpoint
    prompt = _token_ids(config["padded_vocab_size"], PROMPT_LEN, seed=7)
    decode_ids = _token_ids(config["padded_vocab_size"], DECODE_STEPS, seed=8)
    full = torch.cat([prompt, decode_ids])
    ref32 = _reference_logits(checkpoint, full, torch.float32)
    ref16 = _reference_logits(checkpoint, full, torch.bfloat16)

    outputs = _run(
        world_size,
        partial(
            U.load_tiny_engine,
            checkpoint=checkpoint,
            config_dict=config,
            num_blocks=NUM_BLOCKS,
            blocks=SEQ_BLOCKS,
        ),
        prompt,
        decode_ids,
        0,
        0,
    )
    for rank, (prefill_logits, decode_logits, _, _) in enumerate(outputs):
        actual = torch.cat([prefill_logits, decode_logits])
        assert actual.shape == (PROMPT_LEN + DECODE_STEPS, config["padded_vocab_size"])
        assert_close_three_way(
            baseline=list(ref32),
            expected=list(ref16),
            actual=list(actual),
            name=f"chatglm_tiny/tp{world_size}/rank{rank}",
        )
        # Where the greedy token differs from the FP32 greedy token, the two
        # tokens are a tie within BF16 noise: their FP32 logit gap is smaller
        # than the largest error of the BF16 reference at that position. The
        # random tiny model has such near ties.
        greedy, greedy32 = actual.argmax(-1), ref32.argmax(-1)
        noise16 = (ref16 - ref32).abs().amax(-1)
        for p in torch.nonzero(greedy != greedy32).flatten().tolist():
            gap = (ref32[p, greedy32[p]] - ref32[p, greedy[p]]).item()
            assert gap < noise16[p].item(), (
                f"rank {rank} position {p}: greedy token {greedy[p].item()} vs "
                f"FP32 {greedy32[p].item()}, FP32 gap {gap:.4f} is not below the "
                f"BF16 reference error {noise16[p].item():.4f}"
            )


@pytest.mark.parametrize("padded", ["prefill", "decode"])
def test_pad_slots_keep_live_kv(tiny_checkpoint, padded):
    """A pad slot (-1) writes no cache slot of the live sequence.

    ``slot // block_size`` of -1 is block -1, the last block of the cache. So
    the prefill case puts the first 32 positions of the sequence in the last
    block: a write there would change them. The model maps -1 to the null
    block with ``paged_slot_indices``. The decode case pads the batch with a
    row whose slot and block table are -1.
    """
    checkpoint, config = tiny_checkpoint
    prompt = _token_ids(config["padded_vocab_size"], PROMPT_LEN, seed=9)
    decode_ids = _token_ids(config["padded_vocab_size"], DECODE_STEPS, seed=10)
    if padded == "prefill":
        # 4 pad tokens after the prompt. The last cache block comes first.
        blocks = [NUM_BLOCKS - 1] + SEQ_BLOCKS[:-1]
        pad_args = (4, 0)
    else:
        # 1 pad row after the sequence in every decode step.
        blocks = SEQ_BLOCKS
        pad_args = (0, 1)
    model_load = partial(
        U.load_tiny_engine,
        checkpoint=checkpoint,
        config_dict=config,
        num_blocks=NUM_BLOCKS,
        blocks=blocks,
    )
    (plain,) = _run(1, model_load, prompt, decode_ids, 0, 0)
    (pad,) = _run(1, model_load, prompt, decode_ids, *pad_args)

    live = U.sequence_slots(blocks, 0, PROMPT_LEN + DECODE_STEPS)
    for name, a, b in (
        ("prefill logits", plain[0], pad[0]),
        ("decode logits", plain[1], pad[1]),
    ):
        torch.testing.assert_close(b, a, rtol=0, atol=0.05, msg=f"{name} changed")
    for name, a, b in (("K", plain[2], pad[2]), ("V", plain[3], pad[3])):
        # [num_blocks, heads, block_size, dim] -> [slot, heads, dim]
        a = a.transpose(1, 2).reshape(-1, *a.shape[1:2], a.shape[-1])[live]
        b = b.transpose(1, 2).reshape(-1, *b.shape[1:2], b.shape[-1])[live]
        torch.testing.assert_close(
            b.float(),
            a.float(),
            rtol=0,
            atol=0.05,
            msg=f"{name} cache of the sequence changed",
        )
