# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny full-model test of Laguna on CPU: prefill and decode logits against HF.

The test builds the whole ``LagunaForCausalLM`` of ``src/`` through the
factory on 2 ``MPExecutor`` ranks, loads the tiny random-weight checkpoint
with ``load_weights``, binds a paged KV cache and runs the model's own
``forward`` the way the vLLM Neuron runner calls it: a prefill, then 3 decode
steps of one token each. It compares the logits of the last prompt token and
of each decode step with the transformers ``LagunaForCausalLM`` in FP32 and
BF16 (``assert_close_three_way``), teacher-forced on the same tokens.

The tiny checkpoint has one dense layer and two MoE layers, the per-element
softplus gate, the YaRN RoPE with the attention factor of Laguna-M.1, random
RMSNorm weights and a random correction bias. At TP 2 each rank has 1 Q head
and 1 KV head, as Laguna-M.1 has at TP 64.

Two prefill paths are covered, both on a 160-token prompt:

- ``flash``: one 256-token prefill step (96 padding tokens) through
  ``NF.flash_attention``. This is the prefill path of the integration test
  and of the serve example, where a prompt prefills in one step.
- ``segmented``: two 128-token prefill chunks with a 512-token KV segment,
  through ``NF.segmented_attention``. The second chunk (32 real tokens and 96
  padding tokens) attends to the K/V that the first chunk wrote to the paged
  cache. The model runner takes this path when a prompt is longer than
  ``max_num_batched_tokens``. No device test runs it.

The padding tokens of each prefill step carry the slot -1, so the test also
checks that the KV writes send them to the null block and not into the
sequence's blocks. The cases run with EP 2 (the shipped layout: 4 experts per
rank, 6 experts per token), and the flash case also without EP.
``test_tiny_model_batched_decode_vs_hf`` prefills two prompts of different
lengths into their own blocks, then decodes them together in steps of batch 2,
as the batch-4 case of the integration test does. In CPU mode
(without ``NKI_SIMULATOR=1``) every NKI op runs its PyTorch fallback, and the
decode experts use the PyTorch experts of the MoE block. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/laguna/test/unit/test_tiny_model.py -v
"""

import importlib.util
import sys
from functools import partial
from pathlib import Path

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_laguna_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.load_test_utils()
COLLECT_TIMEOUT_S = _utils.COLLECT_TIMEOUT_S
TINY_OVERRIDES = _utils.TINY_OVERRIDES
TINY_TP = _utils.TINY_TP


pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

BLOCK_SIZE = 32
# 8 blocks of 32 tokens per sequence: a 256-token decode context, a multiple
# of 2 * 128 tokens as the decode mask needs. Block 0 is the null block, so
# the cache has one more block.
BLOCKS_PER_SEQ = 8
# Two sequences: rows 1-8 and 9-16. Block 0 is the null block.
NUM_SEQS = 2
NUM_BLOCKS = NUM_SEQS * BLOCKS_PER_SEQ + 1
BLOCK_TABLES = torch.arange(1, NUM_BLOCKS, dtype=torch.int32).view(
    NUM_SEQS, BLOCKS_PER_SEQ
)
BLOCK_TABLE = BLOCK_TABLES[:1]
PAD_SLOT_ID = -1

PROMPT_LEN = 160
# The second prompt of the batched decode case.
SECOND_PROMPT_LEN = 97
DECODE_STEPS = 3
FLASH_BUCKET = 256
SEGMENT_CHUNK = 128
KV_SEGMENT_SIZE = 512
SEED = 7


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return _utils.make_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_laguna_model"))
    )


def _tokens(prompt_len: int = PROMPT_LEN, seed: int = SEED):
    """The prompt and the teacher-forced decode inputs."""
    generator = torch.Generator().manual_seed(seed)
    vocab = TINY_OVERRIDES["vocab_size"] - 3  # leave out the bos/eos/pad ids
    ids = torch.randint(0, vocab, (prompt_len + DECODE_STEPS,), generator=generator)
    ids = ids.tolist()
    return ids[:prompt_len], ids[prompt_len:]


def _slot(position: int, seq: int = 0) -> int:
    block = int(BLOCK_TABLES[seq, position // BLOCK_SIZE])
    return block * BLOCK_SIZE + position % BLOCK_SIZE


class _Runner(torch.nn.Module):
    """Hold the model and its KV cache. Run one step per call."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        max_query_len: int,
        cached_seq_len: int,
        kv_segment_size: int,
        sampling_positions: torch.Tensor,
        block_table: torch.Tensor = BLOCK_TABLE,
    ) -> torch.Tensor:
        metadata = {
            "block_table_tensor": block_table,
            "slot_mapping": slot_mapping,
            "max_query_len": max_query_len,
            "block_size": BLOCK_SIZE,
            "max_blocks_per_seq": BLOCKS_PER_SEQ,
            "decode_token_threshold": 1,
            "cached_seq_len": torch.tensor([[cached_seq_len]], dtype=torch.int32),
            "kv_segment_size": kv_segment_size,
        }
        attn_metadata = {
            f"layers.{i}.self_attn": metadata
            for i in range(len(self.model.model.layers))
        }
        with torch.no_grad():
            logits = self.model(
                input_ids=input_ids,
                positions=positions,
                attn_metadata=attn_metadata,
                sampling_positions=sampling_positions,
            )
        return logits.float()


def _model_load(checkpoint: str, ep: bool) -> torch.nn.Module:
    """Top-level picklable model load: the full model for this rank."""
    _utils.set_mock_vllm_config(ep_enabled=ep)
    hf_config = _local_src.load().LagunaNeuronHFConfig.from_pretrained(checkpoint)
    # No on-device sampling: the forward returns the logits.
    neuron_config = NeuronConfig(on_device_sampling_config=None)
    with torch.device("meta"):
        model = _local_src.load().LagunaForCausalLM.from_configs(
            hf_config, neuron_config
        )
    model.load_weights(checkpoint, torch.device("cpu"), None)
    caches = {}
    for layer in model.get_kv_spec().layers:
        shape = (NUM_BLOCKS, layer.num_kv_heads, BLOCK_SIZE, layer.head_size)
        caches[layer.name] = [
            torch.zeros(shape, dtype=layer.dtype),
            torch.zeros(shape, dtype=layer.dtype),
        ]
    model.bind_kv_cache(caches)
    return _Runner(model.eval())


def _prefill_steps(prompt: list[int], path: str, seq: int = 0) -> list[tuple]:
    """Return the prefill step inputs and the row of the last prompt token."""
    prompt_len = len(prompt)
    if path == "flash":
        chunks = [(0, prompt_len, FLASH_BUCKET, 0)]
    else:
        chunks = [
            (
                start,
                min(start + SEGMENT_CHUNK, prompt_len),
                SEGMENT_CHUNK,
                KV_SEGMENT_SIZE,
            )
            for start in range(0, prompt_len, SEGMENT_CHUNK)
        ]
    steps = []
    for start, end, bucket, segment in chunks:
        num_real = end - start
        pad = bucket - num_real
        ids = torch.tensor(prompt[start:end] + [0] * pad, dtype=torch.int32)
        # The runner pads a prefill at the last real position.
        positions = torch.tensor(
            list(range(start, end)) + [end - 1] * pad, dtype=torch.int64
        )
        slots = torch.tensor(
            [_slot(p, seq) for p in range(start, end)] + [PAD_SLOT_ID] * pad,
            dtype=torch.int64,
        )
        sampling = torch.tensor([num_real - 1], dtype=torch.int64)
        steps.append(
            (
                ids,
                positions,
                slots,
                bucket,
                start,
                segment,
                sampling,
                BLOCK_TABLES[seq : seq + 1],
            )
        )
    return steps


def _hf_logits(checkpoint: str, prompt: list[int], decode: list[int]):
    """HF logits of the last prompt token and of each decode input, FP32 and BF16."""
    ids = torch.tensor([prompt + decode], dtype=torch.long)
    rows = slice(len(prompt) - 1, len(prompt) - 1 + 1 + DECODE_STEPS)
    out = []
    for dtype in (torch.float32, torch.bfloat16):
        model = _utils.load_hf_reference(checkpoint, dtype)
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, rows].float()
        out.append([row for row in logits])
    return out


def _executor(checkpoint: str, ep: bool):
    """Return a 2-rank ``MPExecutor`` and a function that runs one step on it."""
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(_model_load, checkpoint=checkpoint, ep=ep),
        device="cpu",
        ep_degree=TINY_TP if ep else 1,
    )

    def run(*args) -> torch.Tensor:
        executor.dispatch(*args)
        outputs = [torch.as_tensor(o) for o in executor.collect(COLLECT_TIMEOUT_S)]
        # The LM head gathers the vocabulary, so every rank has the same logits.
        for rank, out in enumerate(outputs[1:], start=1):
            torch.testing.assert_close(
                out, outputs[0], rtol=0, atol=0, msg=f"rank {rank}"
            )
        return outputs[0]

    return run


@pytest.mark.parametrize(
    "path, ep",
    [
        pytest.param("flash", True, id="flash-ep2"),
        pytest.param("segmented", True, id="segmented-ep2"),
        pytest.param("flash", False, id="flash-tp2"),
    ],
)
def test_tiny_model_logits_vs_hf(tiny_checkpoint, path: str, ep: bool):
    """Three-way: the prefill and decode logits of the full model against HF."""
    prompt, decode = _tokens()
    run = _executor(tiny_checkpoint, ep)

    actual = []
    for step in _prefill_steps(prompt, path):
        logits = run(*step)
    actual.append(logits[0])

    for i, token in enumerate(decode):
        position = PROMPT_LEN + i
        logits = run(
            torch.tensor([token], dtype=torch.int32),
            torch.tensor([position], dtype=torch.int64),
            torch.tensor([_slot(position)], dtype=torch.int64),
            1,
            0,
            0,
            torch.tensor([0], dtype=torch.int64),
            BLOCK_TABLE,
        )
        actual.append(logits[0])

    vocab = TINY_OVERRIDES["vocab_size"]
    assert all(row.shape == (vocab,) for row in actual)
    baseline, expected = _hf_logits(tiny_checkpoint, prompt, decode)
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name=f"laguna/tiny_model_cpu/{path}/{'ep' if ep else 'tp'}{TINY_TP}",
    )


def test_tiny_model_batched_decode_vs_hf(tiny_checkpoint):
    """Two sequences in their own blocks, decoded together at batch 2 (EP 2)."""
    prompts = [_tokens(PROMPT_LEN, SEED), _tokens(SECOND_PROMPT_LEN, SEED + 1)]
    run = _executor(tiny_checkpoint, ep=True)

    actual = [[], []]
    for seq, (prompt, _) in enumerate(prompts):
        for step in _prefill_steps(prompt, "flash", seq):
            logits = run(*step)
        actual[seq].append(logits[0])

    for i in range(DECODE_STEPS):
        positions = [len(prompt) + i for prompt, _ in prompts]
        logits = run(
            torch.tensor([decode[i] for _, decode in prompts], dtype=torch.int32),
            torch.tensor(positions, dtype=torch.int64),
            torch.tensor(
                [_slot(p, seq) for seq, p in enumerate(positions)], dtype=torch.int64
            ),
            1,
            0,
            0,
            torch.arange(NUM_SEQS, dtype=torch.int64),
            BLOCK_TABLES,
        )
        assert logits.shape == (NUM_SEQS, TINY_OVERRIDES["vocab_size"])
        for seq in range(NUM_SEQS):
            actual[seq].append(logits[seq])

    baseline, expected = [], []
    for prompt, decode in prompts:
        base, exp = _hf_logits(tiny_checkpoint, prompt, decode)
        baseline += base
        expected += exp
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual[0] + actual[1],
        name="laguna/tiny_model_cpu/batched_decode/ep2",
    )
