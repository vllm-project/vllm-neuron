# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Full-model tests of Step1 in CPU mode on a tiny random checkpoint.

The checkpoint has the layout of the published Step1 checkpoint (2 layers,
12 heads of 64 dims on 2 KV heads, untied lm_head), written by
``step1_test_utils.write_tiny_checkpoint``. The model runs on ``MPExecutor``
CPU ranks through the PyTorch fallbacks of the kernels (the NKI kernels do not
run in CPU mode). The reference is ``step1_test_utils.reference_logits``, a
transcription of the HF ``modeling_step1.py`` forward pass. The tests check:
  1. ``load_weights`` at TP 1, 2 and 4 from the meta device: the checkpoint
     mappings cover every parameter and every checkpoint key, each rank holds
     the expected slice of each tensor (at TP 4 each KV head is on two ranks),
     the ALiBi slopes of the rank's heads are set, and the KV cache spec has
     the rank's KV heads.
  2. Two prompts (300 and 200 tokens), each prefilled in its own step, then 4
     decode steps of both sequences in one batch, against the reference (FP32
     baseline, BF16 reference, three-way) at TP 1, 2 and 4.
  3. Pad slots (-1) in a padded prefill and in a padded decode batch: the
     logits and the KV cache of the live sequences equal those of a run
     without padding.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/step1/test/unit/test_tiny_model.py -v
"""

from functools import partial

import pytest
import torch

import step1_test_utils as U

PROMPT_LENS = [300, 200]
DECODE_STEPS = 4
# 10 blocks of 32 hold the 304 positions of sequence A, 7 blocks the 204 of
# sequence B. Block 0 is the null block.
SEQ_BLOCKS = [list(range(1, 11)), list(range(11, 18))]
NUM_BLOCKS = 20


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
    path = str(tmp_path_factory.mktemp("step1_tiny"))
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


def _inputs(config: dict, seed: int):
    prompts = [
        _token_ids(config["vocab_size"], n, seed + s) for s, n in enumerate(PROMPT_LENS)
    ]
    decode_ids = torch.stack(
        [
            _token_ids(config["vocab_size"], DECODE_STEPS, seed + 10 + s)
            for s in range(len(PROMPT_LENS))
        ]
    )
    return prompts, decode_ids


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_load_weights_matches_checkpoint(tiny_checkpoint, world_size):
    """Each rank holds its slice of every checkpoint tensor, in bfloat16.

    ``step1_test_utils.check_loaded_model`` runs on each rank and raises on
    the first wrong mapping, dtype or value.
    """
    checkpoint, config = tiny_checkpoint
    reports = _run(
        world_size,
        partial(U.load_and_check_model, checkpoint=checkpoint, config_dict=config),
        torch.zeros(1),
    )
    n_layers = config["num_hidden_layers"]
    for report in reports:
        n_params, n_keys = report.tolist()
        # 7 parameters in each layer (fused QKV, O, gate, up, down, 2 norms),
        # and the embedding, the final norm and the lm_head.
        assert n_params == 7 * n_layers + 3
        # 9 checkpoint tensors in each layer (separate Q, K and V) and 3 others.
        assert n_keys == 9 * n_layers + 3


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_prefill_and_decode_match_reference(tiny_checkpoint, world_size):
    """Prefill and batched decode logits against the reference (three-way)."""
    from vllm_neuron.accuracy.testing import assert_close_three_way

    checkpoint, config = tiny_checkpoint
    tensors = U.read_checkpoint_tensors(checkpoint)
    prompts, decode_ids = _inputs(config, seed=7)

    outputs = _run(
        world_size,
        partial(
            U.load_tiny_engine,
            checkpoint=checkpoint,
            config_dict=config,
            num_blocks=NUM_BLOCKS,
            blocks=SEQ_BLOCKS,
        ),
        torch.cat(prompts),
        torch.tensor(PROMPT_LENS),
        decode_ids,
        0,
        0,
    )

    n_seq = len(PROMPT_LENS)
    for rank, (prefill_logits, decode_logits, _, _) in enumerate(outputs):
        assert prefill_logits.shape == (sum(PROMPT_LENS), config["vocab_size"])
        assert decode_logits.shape == (DECODE_STEPS * n_seq, config["vocab_size"])
        prefill_rows = torch.split(prefill_logits, PROMPT_LENS)
        for s, prompt in enumerate(prompts):
            full = torch.cat([prompt, decode_ids[s]])
            ref32 = U.reference_logits(tensors, config, full, torch.float32)
            ref16 = U.reference_logits(tensors, config, full, torch.bfloat16)
            # Decode step j feeds decode_ids[s, j] at position len(prompt) + j.
            T = prompt.shape[0]
            positions = list(range(T)) + [T + j for j in range(DECODE_STEPS)]
            ref32, ref16 = ref32[positions], ref16[positions]
            actual = torch.cat([prefill_rows[s], decode_logits[s::n_seq]])
            # The prefill rows and the decode rows are separate checks, so the
            # 300 prefill rows cannot hide an error of the 4 decode rows.
            for phase, rows in (("prefill", slice(0, T)), ("decode", slice(T, None))):
                assert_close_three_way(
                    baseline=list(ref32[rows]),
                    expected=list(ref16[rows]),
                    actual=list(actual[rows]),
                    name=f"step1_tiny/tp{world_size}/seq{s}/{phase}/rank{rank}",
                )
            # The greedy token agrees with FP32 at least as often as the BF16
            # reference does, less one position.
            agree = (actual.argmax(-1) == ref32.argmax(-1)).float().mean().item()
            agree16 = (ref16.argmax(-1) == ref32.argmax(-1)).float().mean().item()
            assert agree >= agree16 - 1.0 / actual.shape[0], (agree, agree16)


@pytest.mark.parametrize("padded", ["prefill", "decode"])
def test_pad_slots_keep_live_kv(tiny_checkpoint, padded):
    """A pad slot (-1) writes no cache slot of a live sequence.

    ``slot // block_size`` of -1 is block -1, the last block of the cache. So
    the prefill case puts the first 32 positions of sequence A in the last
    block: a write there would change them. The model maps -1 to the null
    block with ``paged_slot_indices``. The decode case pads the batch with a
    row whose slot and block table are -1, as a padded decode batch has.
    """
    checkpoint, config = tiny_checkpoint
    prompts, decode_ids = _inputs(config, seed=21)
    if padded == "prefill":
        # 20 pad tokens after each prompt. The last cache block comes first.
        blocks = [[NUM_BLOCKS - 1] + SEQ_BLOCKS[0][1:], SEQ_BLOCKS[1]]
        pad_args = (20, 0)
    else:
        # 1 pad row after the sequences in every decode step.
        blocks = SEQ_BLOCKS
        pad_args = (0, 1)
    model_load = partial(
        U.load_tiny_engine,
        checkpoint=checkpoint,
        config_dict=config,
        num_blocks=NUM_BLOCKS,
        blocks=blocks,
    )
    inputs = (torch.cat(prompts), torch.tensor(PROMPT_LENS), decode_ids)
    (plain,) = _run(1, model_load, *inputs, 0, 0)
    (pad,) = _run(1, model_load, *inputs, *pad_args)

    for name, a, b in (
        ("prefill logits", plain[0], pad[0]),
        ("decode logits", plain[1], pad[1]),
    ):
        torch.testing.assert_close(b, a, rtol=0, atol=0.05, msg=f"{name} changed")
    live = torch.cat(
        [
            U.sequence_slots(blocks[s], 0, n + DECODE_STEPS)
            for s, n in enumerate(PROMPT_LENS)
        ]
    )
    for name, a, b in (("K", plain[2], pad[2]), ("V", plain[3], pad[3])):
        # [num_blocks, heads, block_size, dim] -> [slot, heads, dim]
        a = a.transpose(1, 2).reshape(-1, *a.shape[1:2], a.shape[-1])[live]
        b = b.transpose(1, 2).reshape(-1, *b.shape[1:2], b.shape[-1])[live]
        torch.testing.assert_close(
            b.float(),
            a.float(),
            rtol=0,
            atol=0.05,
            msg=f"{name} cache of the sequences changed",
        )
