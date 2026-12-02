# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Full-model tests of Bloom in CPU mode on a tiny random checkpoint.

The checkpoint has the layout of the published Bloom checkpoints (2 layers,
4 heads of 64 dims), written by ``bloom_test_utils.write_tiny_checkpoint``.
The model runs on ``MPExecutor`` CPU ranks through the torch fallbacks of the
plugin's kernels (the NKI kernels do not run in CPU mode). The tests check:
  1. ``load_weights`` at TP 1 and TP 2: the checkpoint mappings cover every
     parameter and every checkpoint key, and each rank holds the expected
     slice of each tensor, with zeros in the ALiBi pad dims of V' and O.
  2. A 300-token prefill and 4 decode steps against the HF model (FP32
     baseline, BF16 reference), at TP 1 and TP 2, and with
     ``apply_residual_connection_post_layernorm=True``. The positions cross
     the 256 split of the ALiBi position features.
  3. Pad slots (-1) in a padded prefill and in a padded decode batch: the
     logits and the KV cache of the live sequence equal those of a run without
     padding.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/bloom/test/unit/test_tiny_model.py -v
"""

from functools import partial

import pytest
import torch

import bloom_test_utils as U

PROMPT_LEN = 300
DECODE_STEPS = 4
# 10 blocks of 32 hold the 304 positions. Block 0 is the null block.
SEQ_BLOCKS = list(range(1, 11))
NUM_BLOCKS = 12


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
    path = str(tmp_path_factory.mktemp("bloom_tiny"))
    return path, U.write_tiny_checkpoint(path)


@pytest.fixture(scope="module")
def tiny_post_ln_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("bloom_tiny_post_ln"))
    config = U.write_tiny_checkpoint(
        path, seed=1, apply_residual_connection_post_layernorm=True
    )
    return path, config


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


@pytest.mark.parametrize("world_size", [1, 2])
def test_load_weights_matches_checkpoint(tiny_checkpoint, world_size):
    """Each rank holds its slice of every checkpoint tensor, in bfloat16.

    ``bloom_test_utils.check_loaded_model`` runs on each rank and raises on
    the first wrong mapping, dtype or value.
    """
    checkpoint, config = tiny_checkpoint
    reports = _run(
        world_size,
        partial(U.load_and_check_model, checkpoint=checkpoint, config_dict=config),
        torch.zeros(1),
    )
    n_layers = config["n_layer"]
    for report in reports:
        n_params, n_keys = report.tolist()
        # 12 parameters in each block and 6 outside (with the tied lm_head).
        assert n_params == 12 * n_layers + 6
        # The checkpoint has no lm_head key.
        assert n_keys == 12 * n_layers + 5


@pytest.mark.parametrize(
    "world_size, post_ln",
    [(1, False), (2, False), (1, True)],
    ids=["tp1", "tp2", "tp1-post-ln-residual"],
)
def test_prefill_and_decode_match_hf(
    tiny_checkpoint, tiny_post_ln_checkpoint, world_size, post_ln
):
    """Prefill and decode logits against the HF model (three-way)."""
    from vllm_neuron.accuracy.testing import assert_close_three_way

    checkpoint, config = tiny_post_ln_checkpoint if post_ln else tiny_checkpoint
    prompt = _token_ids(config["vocab_size"], PROMPT_LEN, seed=7)
    decode_ids = _token_ids(config["vocab_size"], DECODE_STEPS, seed=8)
    full = torch.cat([prompt, decode_ids]).unsqueeze(0)
    with torch.no_grad():
        ref32 = U.hf_causal_lm(checkpoint, torch.float32)(full).logits[0].float()
        ref16 = U.hf_causal_lm(checkpoint, torch.bfloat16)(full).logits[0].float()
    # Decode step s feeds decode_ids[s] at position PROMPT_LEN + s.
    positions = list(range(PROMPT_LEN)) + [PROMPT_LEN + s for s in range(DECODE_STEPS)]
    ref32, ref16 = ref32[positions], ref16[positions]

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
        assert actual.shape == (PROMPT_LEN + DECODE_STEPS, config["vocab_size"])
        assert_close_three_way(
            baseline=list(ref32),
            expected=list(ref16),
            actual=list(actual),
            name=f"bloom_tiny/tp{world_size}/post_ln{int(post_ln)}/rank{rank}",
        )
        # The greedy token agrees with FP32 at least as often as HF BF16 does,
        # less one position.
        agree = (actual.argmax(-1) == ref32.argmax(-1)).float().mean().item()
        agree16 = (ref16.argmax(-1) == ref32.argmax(-1)).float().mean().item()
        assert agree >= agree16 - 1.0 / actual.shape[0], (agree, agree16)


@pytest.mark.parametrize("padded", ["prefill", "decode"])
def test_pad_slots_keep_live_kv(tiny_checkpoint, padded):
    """A pad slot (-1) writes no cache slot of the live sequence.

    ``slot // block_size`` of -1 is block -1, the last block of the cache. So
    the prefill case puts the first 32 positions of the sequence in the last
    block: a write there would change them. The prefill path maps -1 to the
    null block with ``paged_slot_indices``. The decode case pads the batch
    with a row whose slot and block table are -1. The CPU fallback of the
    decode kernel sends that write to the last cache slot, which this case
    keeps out of the sequence.
    """
    checkpoint, config = tiny_checkpoint
    prompt = _token_ids(config["vocab_size"], PROMPT_LEN, seed=9)
    decode_ids = _token_ids(config["vocab_size"], DECODE_STEPS, seed=10)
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
