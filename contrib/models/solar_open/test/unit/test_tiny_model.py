# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny full-model test of Solar-Open on CPU: prefill and decode logits against HF.

The test builds the whole ``SolarOpenForCausalLM`` of ``src/`` through the
factory on 2 ``MPExecutor`` ranks with EP 2, loads the tiny random-weight
checkpoint with ``load_weights``, binds a paged KV cache and runs the model's
own ``forward`` the way the vLLM Neuron runner calls it: a prefill, then 3
decode steps of one token each. It compares the logits of every prompt token
(the prefill samples all real positions) and of each decode step with the
transformers ``SolarOpenForCausalLM`` in FP32 and BF16
(``assert_close_three_way``), teacher-forced on the same tokens. The tiny model has 2 query heads and 1 KV head per rank and 4 complete
experts per rank, as the real model has 2, 1 and 4 at TP 32 / EP 32.

Two prefill paths are covered, both on a 160-token prompt:

- ``flash``: one 256-token prefill step (96 padding tokens) through
  ``NF.flash_attention``. This is the path of the integration test, which
  prefills each prompt in one step.
- ``segmented``: two 128-token prefill chunks with a 512-token KV segment,
  through ``NF.segmented_attention``. The second chunk (32 real tokens and 96
  padding tokens) attends to the K/V that the first chunk wrote to the paged
  cache.

The padding tokens of each prefill have the slot -1, so the test also checks
that a padded prefill does not overwrite the KV of the sequence. In CPU mode
(without ``NKI_SIMULATOR=1``) every NKI op runs its PyTorch fallback. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/solar_open/test/unit/test_tiny_model.py -v
"""

import importlib.util
import pathlib
import sys
from functools import partial

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_solar_open_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("solar_open_test_utils")

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

BLOCK_SIZE = 32
# 8 blocks of 32 tokens per sequence: a 256-token decode context, a multiple
# of 2 * 128 tokens as the decode mask needs. Block 0 is the null block, so
# the cache has one more block.
BLOCKS_PER_SEQ = 8
NUM_BLOCKS = BLOCKS_PER_SEQ + 1
BLOCK_TABLE = torch.arange(1, BLOCKS_PER_SEQ + 1, dtype=torch.int32)[None]
PAD_SLOT_ID = -1

PROMPT_LEN = 160
DECODE_STEPS = 3
FLASH_BUCKET = 256
SEGMENT_CHUNK = 128
KV_SEGMENT_SIZE = 512
SEED = 7


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return utils.make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_solar_model")))


def _tokens() -> tuple[list[int], list[int]]:
    """Return the prompt and the teacher-forced decode inputs."""
    generator = torch.Generator().manual_seed(SEED)
    vocab = utils.TINY_OVERRIDES["vocab_size"]
    # Leave out the special ids 0-2.
    ids = torch.randint(3, vocab, (PROMPT_LEN + DECODE_STEPS,), generator=generator)
    ids = ids.tolist()
    return ids[:PROMPT_LEN], ids[PROMPT_LEN:]


def _slot(position: int) -> int:
    block = int(BLOCK_TABLE[0, position // BLOCK_SIZE])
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
    ) -> torch.Tensor:
        metadata = {
            "block_table_tensor": BLOCK_TABLE,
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


def _model_load(checkpoint: str) -> torch.nn.Module:
    """Top-level picklable model load: the full model for this rank."""
    hf_config = utils.load_hf_config(checkpoint)
    # No on-device sampling: the forward returns the logits.
    neuron_config = NeuronConfig(on_device_sampling_config=None)
    with torch.device("meta"):
        model = _local_src.load().SolarOpenForCausalLM.from_configs(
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


def _prefill_steps(prompt: list[int], path: str) -> list[tuple]:
    """Return the inputs of each prefill step of the prompt."""
    if path == "flash":
        chunks = [(0, PROMPT_LEN, FLASH_BUCKET, 0)]
    else:
        chunks = [
            (
                start,
                min(start + SEGMENT_CHUNK, PROMPT_LEN),
                SEGMENT_CHUNK,
                KV_SEGMENT_SIZE,
            )
            for start in range(0, PROMPT_LEN, SEGMENT_CHUNK)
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
            [_slot(p) for p in range(start, end)] + [PAD_SLOT_ID] * pad,
            dtype=torch.int64,
        )
        # Sample every real token, so the test compares the logits of each
        # prompt position.
        sampling = torch.arange(num_real, dtype=torch.int64)
        steps.append((ids, positions, slots, bucket, start, segment, sampling))
    return steps


def _hf_logits(checkpoint: str, prompt: list[int], decode: list[int]):
    """Return the HF logits of the prompt and of each decode input.

    Each list holds the ``[PROMPT_LEN, vocab]`` prompt logits, then one row
    per decode input. The first list is FP32, the second BF16.
    """
    ids = torch.tensor([prompt + decode], dtype=torch.long)
    out = []
    for dtype in (torch.float32, torch.bfloat16):
        model = utils.load_hf_reference(checkpoint, dtype)
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0].float()
        out.append([logits[:PROMPT_LEN]] + list(logits[PROMPT_LEN:]))
    return out


@pytest.mark.parametrize("path", ["flash", "segmented"])
def test_tiny_model_logits_vs_hf(tiny_checkpoint, path: str):
    """Three-way: the prefill and decode logits of the full model against HF."""
    from vllm_neuron.utils.executor import MPExecutor

    prompt, decode = _tokens()
    executor = MPExecutor(
        world_size=utils.TINY_TP,
        model_load=partial(_model_load, checkpoint=tiny_checkpoint),
        device="cpu",
        ep_degree=utils.TINY_TP,
    )

    def run(*args) -> torch.Tensor:
        executor.dispatch(*args)
        outputs = [
            torch.as_tensor(o) for o in executor.collect(utils.COLLECT_TIMEOUT_S)
        ]
        # The LM head gathers the vocabulary, so every rank has the same logits.
        for rank, out in enumerate(outputs[1:], start=1):
            torch.testing.assert_close(
                out, outputs[0], rtol=0, atol=0, msg=f"rank {rank}"
            )
        return outputs[0]

    prefill = [run(*step) for step in _prefill_steps(prompt, path)]
    actual = [torch.cat(prefill, dim=0)]
    assert actual[0].shape[0] == PROMPT_LEN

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
        )
        actual.append(logits[0])

    vocab = utils.TINY_OVERRIDES["vocab_size"]
    assert all(row.shape == (vocab,) for row in actual[1:])
    baseline, expected = _hf_logits(tiny_checkpoint, prompt, decode)
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name=f"solar_open/tiny_model_cpu/{path}/ep{utils.TINY_TP}",
    )
