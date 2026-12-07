# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Falcon end to end on CPU ranks: a tiny checkpoint at TP 4.

The tiny checkpoint has the Falcon-40B structure (``TINY_CONFIG`` in
``test/falcon_test_utils.py``) and random BF16 weights. Each of 4 CPU ranks
builds the model of ``src/`` on the meta device and runs ``load_weights`` on
the checkpoint, as the vLLM Neuron model runner does. The tests check:

1. Every parameter shard of every rank equals the shard that the HF layout
   gives (``expected_shard``).
2. A prefill of 250 tokens, padded to 256 with padding slots (-1), and 16
   decode steps give logits that pass the three-way check against FP32 and
   BF16 HF references of the same token sequence.
3. The padding slots write to the null block. The last cache block, which no
   sequence uses, stays zero.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/falcon/test/unit -v
"""

import functools
import importlib.util
import pathlib
import sys

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.utils.executor import MPExecutor


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_falcon_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("falcon_test_utils")
_local_src.load("model")

PROMPT_LEN = 250
PREFILL_BUCKET = 256
DECODE_STEPS = 16
NUM_LAYERS = utils.TINY_CONFIG["num_hidden_layers"]


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Set VLLM_NEURON_CPU_MODE=1 for the Falcon unit tests.")


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    return utils.write_tiny_checkpoint(str(tmp_path_factory.mktemp("falcon_tiny")))


@pytest.fixture(scope="module")
def executor(tiny_checkpoint):
    return MPExecutor(
        world_size=utils.TINY_TP,
        model_load=functools.partial(utils.tiny_model_load, tiny_checkpoint, "cpu"),
        device="cpu",
    )


def test_load_weights_gives_hf_shards(executor):
    executor.dispatch("shards")
    outputs = executor.collect(timeout=600)
    # 3 embedding and final-norm parameters, 8 per layer, and the LM head.
    expected = 3 + 8 * NUM_LAYERS + 1
    assert [int(out[0]) for out in outputs] == [expected] * utils.TINY_TP


def test_prefill_and_decode_match_hf(executor, tiny_checkpoint):
    torch.manual_seed(42)
    vocab = utils.TINY_CONFIG["vocab_size"]
    token_ids = torch.randint(0, vocab, (PROMPT_LEN + DECODE_STEPS,)).tolist()
    ref_fp32 = utils.hf_tiny_logits(tiny_checkpoint, token_ids, torch.float32)
    ref_bf16 = utils.hf_tiny_logits(tiny_checkpoint, token_ids, torch.bfloat16)

    # Prefill: the prompt, padded to the bucket as the model runner pads it.
    # The padding tokens get position 0 and the padding slot -1.
    pad = PREFILL_BUCKET - PROMPT_LEN
    input_ids = torch.tensor(token_ids[:PROMPT_LEN] + [0] * pad)
    positions = torch.cat(
        [torch.arange(PROMPT_LEN), torch.zeros(pad, dtype=torch.long)]
    )
    slots = torch.cat(
        [
            utils.sequence_slots(torch.arange(PROMPT_LEN)),
            torch.full((pad,), -1, dtype=torch.long),
        ]
    )
    meta = utils.attention_metadata(NUM_LAYERS, slots, PREFILL_BUCKET)
    executor.dispatch("step", input_ids, positions, meta, torch.arange(PROMPT_LEN))
    outputs = executor.collect(timeout=900)
    prefill_logits, last_block = outputs[0]
    for rank in range(1, utils.TINY_TP):
        torch.testing.assert_close(outputs[rank][0], prefill_logits, rtol=0, atol=0)
    for rank in range(utils.TINY_TP):
        assert float(outputs[rank][1][0]) == 0.0, (
            f"rank {rank}: a padding slot wrote to the last cache block"
        )
    assert float(last_block[0]) == 0.0

    # Decode: step s feeds token PROMPT_LEN + s at its position, and reads the
    # cache that the prefill and the earlier steps wrote.
    decode_actual, decode_fp32, decode_bf16 = [], [], []
    for step in range(DECODE_STEPS):
        pos = PROMPT_LEN + step
        positions = torch.tensor([pos])
        meta = utils.attention_metadata(
            NUM_LAYERS, utils.sequence_slots(positions), 1, decode=True
        )
        executor.dispatch(
            "step",
            torch.tensor([token_ids[pos]]),
            positions,
            meta,
            torch.tensor([0]),
        )
        outputs = executor.collect(timeout=900)
        for rank in range(1, utils.TINY_TP):
            torch.testing.assert_close(outputs[rank][0], outputs[0][0], rtol=0, atol=0)
        decode_actual.append(outputs[0][0])
        decode_fp32.append(ref_fp32[pos : pos + 1])
        decode_bf16.append(ref_bf16[pos : pos + 1])

    assert_close_three_way(
        ref_fp32[:PROMPT_LEN],
        ref_bf16[:PROMPT_LEN],
        prefill_logits,
        "falcon_tiny_prefill_logits",
    )
    assert_close_three_way(
        decode_fp32, decode_bf16, decode_actual, "falcon_tiny_decode_logits"
    )
