# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-V3 end to end on CPU ranks: tiny checkpoints at TP 4.

The tiny checkpoints have the DeepSeek-V3 structure (``TINY_CONFIG`` in
``test/deepseek_v3_test_utils.py``) and random weights, in two variants: a
query LoRA with the YaRN RoPE of the pinned checkpoint and 4 expert groups
(all 4 kept for each token), and a direct ``q_proj`` with default RoPE and one group. Each token uses all
8 routed experts, so a BF16 rounding difference cannot change the expert
choice; test_components.py checks the choice. Each of 4 CPU ranks builds the
model of ``src/`` on the meta device and runs ``load_weights`` on the
checkpoint, as the vLLM Neuron model runner does. The HF references are the
``DeepseekV3ForCausalLM`` class of transformers in FP32 and in BF16, loaded
from the same checkpoint (``reference_loader``). For each variant the tests
check:

1. Full prefill and decode: a prefill of 250 tokens, padded to 256 with
   padding slots (-1), and 16 decode steps give logits that pass the
   three-way check against the HF references of the same token sequence.
2. Segmented prefill: the same prompt in two steps of 128 and 122 tokens,
   with ``kv_segment_size`` set. The second step reads the latent rows of the
   first step from the cache. The logits pass the same check.
3. The padding slots write to the null block. The last cache block, which no
   sequence uses, stays zero.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/deepseek_v3/test/unit -v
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
    name = "contrib_deepseek_v3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("deepseek_v3_test_utils")
_local_src.load("model")

PROMPT_LEN = 250
PREFILL_BUCKET = 256
SEGMENT = 128
DECODE_STEPS = 16
NUM_LAYERS = utils.TINY_CONFIG["num_hidden_layers"]


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Set VLLM_NEURON_CPU_MODE=1 for the DeepSeek-V3 unit tests.")


@pytest.fixture(
    scope="module",
    params=[None, utils.TINY_DIRECT_Q_OVERRIDES],
    ids=["query_lora_yarn", "direct_q_proj"],
)
def tiny_checkpoint(request, tmp_path_factory):
    return utils.write_tiny_checkpoint(
        str(tmp_path_factory.mktemp("deepseek_v3_tiny")), overrides=request.param
    )


@pytest.fixture(scope="module")
def token_ids():
    torch.manual_seed(42)
    vocab = utils.TINY_CONFIG["vocab_size"]
    return torch.randint(0, vocab, (PROMPT_LEN + DECODE_STEPS,)).tolist()


@pytest.fixture(scope="module")
def references(tiny_checkpoint, token_ids):
    return (
        utils.hf_logits(tiny_checkpoint, token_ids, torch.float32),
        utils.hf_logits(tiny_checkpoint, token_ids, torch.bfloat16),
    )


def _executor(checkpoint):
    return MPExecutor(
        world_size=utils.TINY_TP,
        model_load=functools.partial(utils.tiny_model_load, checkpoint, "cpu"),
        device="cpu",
    )


def _step(executor, input_ids, positions, meta, sampling_positions):
    """Run one step on all ranks. Return rank 0's logits; check the others."""
    executor.dispatch("step", input_ids, positions, meta, sampling_positions)
    outputs = executor.collect(timeout=900)
    logits = outputs[0][0]
    for rank in range(utils.TINY_TP):
        torch.testing.assert_close(outputs[rank][0], logits, rtol=0, atol=0)
        assert float(outputs[rank][1][0]) == 0.0, (
            f"rank {rank}: a padding slot wrote to the last cache block"
        )
    return logits


def _decode(executor, token_ids, ref_fp32, ref_bf16, tag):
    actual, fp32, bf16 = [], [], []
    for step in range(DECODE_STEPS):
        pos = PROMPT_LEN + step
        positions = torch.tensor([pos])
        meta = utils.attention_metadata(NUM_LAYERS, utils.sequence_slots(positions), 1)
        actual.append(
            _step(
                executor,
                torch.tensor([token_ids[pos]]),
                positions,
                meta,
                torch.tensor([0]),
            )
        )
        fp32.append(ref_fp32[pos : pos + 1])
        bf16.append(ref_bf16[pos : pos + 1])
    assert_close_three_way(fp32, bf16, actual, f"deepseek_v3_tiny_{tag}_decode_logits")


def test_full_prefill_and_decode_match_hf(tiny_checkpoint, token_ids, references):
    ref_fp32, ref_bf16 = references
    executor = _executor(tiny_checkpoint)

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
    logits = _step(executor, input_ids, positions, meta, torch.arange(PROMPT_LEN))
    assert_close_three_way(
        ref_fp32[:PROMPT_LEN],
        ref_bf16[:PROMPT_LEN],
        logits,
        "deepseek_v3_tiny_full_prefill_logits",
    )
    _decode(executor, token_ids, ref_fp32, ref_bf16, "full")


def test_segmented_prefill_and_decode_match_hf(tiny_checkpoint, token_ids, references):
    ref_fp32, ref_bf16 = references
    executor = _executor(tiny_checkpoint)

    chunks = [(0, SEGMENT), (SEGMENT, PROMPT_LEN)]
    prefill = []
    for start, end in chunks:
        n = end - start
        pad = SEGMENT - n
        input_ids = torch.tensor(token_ids[start:end] + [0] * pad)
        positions = torch.cat(
            [torch.arange(start, end), torch.zeros(pad, dtype=torch.long)]
        )
        slots = torch.cat(
            [
                utils.sequence_slots(torch.arange(start, end)),
                torch.full((pad,), -1, dtype=torch.long),
            ]
        )
        meta = utils.attention_metadata(
            NUM_LAYERS, slots, SEGMENT, kv_segment_size=SEGMENT
        )
        prefill.append(_step(executor, input_ids, positions, meta, torch.arange(n)))
    assert_close_three_way(
        ref_fp32[:PROMPT_LEN],
        ref_bf16[:PROMPT_LEN],
        torch.cat(prefill),
        "deepseek_v3_tiny_segmented_prefill_logits",
    )
    _decode(executor, token_ids, ref_fp32, ref_bf16, "segmented")
