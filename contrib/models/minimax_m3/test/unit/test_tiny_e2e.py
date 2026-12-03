# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of MiniMax-M3 through the vLLM engine in CPU mode (TP 8).

The test builds a vLLM ``LLM(...)`` engine with ``VLLM_NEURON_CPU_MODE=1``,
the factory of this folder, and the engine arguments of the integration test
at a smaller scale: registration over vLLM's own class for the architecture,
the factory checks, model build, ``load_weights`` through
``SafetensorsCheckpoint``, prefill, batch-2 decode, on-device greedy sampling
and the raw-logit return.

The checkpoint is the seeded tiny checkpoint of ``minimax_m3_test_utils`` (in
the key layout of the pinned checkpoint, with the vision tower and indexer
tensors that the model does not load), with the full 200,064-id vocabulary and
the tokenizer of the pinned checkpoint, whose ``len(tokenizer)`` is 200,061.
TP 8 gives each rank 1 Q head (padded with 1 zero head), 1 KV head (each KV
head on 4 ranks) and 2 of the 16 experts: the per-rank geometry of TP 64 on
MiniMax-M3.

The logits of each generated step must match the transformers MiniMax-M3
model with the same weights along the tokens that the engine generated, in a
three-way comparison against FP32 and BF16 references
(``assert_close_three_way``). CPU mode runs the torch fallbacks of the NKI
kernels, so this test checks the model code, the checkpoint layout and the
engine contract, not the kernels.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/minimax_m3/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os
from dataclasses import replace

import pytest
import torch
from minimax_m3_test_utils import (
    ARCHITECTURE,
    TinyDims,
    copy_tokenizer,
    load_hf_reference,
    write_tiny_checkpoint,
)

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way

from _local_src import src_package

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM budget.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

VOCAB = 200064
DIMS = replace(TinyDims(), vocab_size=VOCAB)
SEED = 3
TP = 8
MAX_MODEL_LEN = 256
OUTPUT_LENGTH = 4
# The two prompts of the integration test.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the environment of the tiny engine. Restore it at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    path = str(tmp_path_factory.mktemp("tiny_minimax_m3_e2e"))
    write_tiny_checkpoint(path, DIMS, SEED)
    copy_tokenizer(path)
    return path


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entry of the architecture after a test."""
    from vllm import ModelRegistry

    saved = ModelRegistry.models.get(ARCHITECTURE)
    yield ARCHITECTURE
    if saved is None:
        ModelRegistry.models.pop(ARCHITECTURE, None)
    else:
        ModelRegistry.models[ARCHITECTURE] = saved


@contextlib.contextmanager
def _llm(model_dir: str, **overrides):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork") != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            "Unset VLLM_WORKER_MULTIPROC_METHOD."
        )
    # vLLM ships its own MiniMaxM3SparseForConditionalGeneration, so the
    # contrib class must replace it in the registry before the engine resolves
    # the architecture. Pass the class object: vLLM inspects a "module:Class"
    # string in a fresh interpreter, which cannot import the package that
    # _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, src_package().MiniMaxM3ForCausalLM)
    kwargs = dict(
        model=model_dir,
        dtype="bfloat16",
        tensor_parallel_size=TP,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=2,
        block_size=32,
        enforce_eager=True,
        enable_prefix_caching=False,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "logical_nc_config": 2,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [2],
            },
        },
    )
    kwargs.update(overrides)
    llm = LLM(**kwargs)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced(checkpoint: str, prompts_ids, generated, dtype):
    """Return the HF logits of each generated step, along the engine's tokens."""
    model, _ = load_hf_reference(checkpoint, dtype)
    rows = []
    for ids, tokens in zip(prompts_ids, generated):
        seq = torch.tensor([ids + tokens[:-1]])
        with torch.no_grad():
            logits = model(input_ids=seq, use_cache=False).logits[0].float()
        rows += [logits[len(ids) - 1 + k] for k in range(OUTPUT_LENGTH)]
    del model
    return rows


def test_tp8_batch2_logits_match_hf(checkpoint, restore_registry):
    """TP 8, two prompts in one batch: every step's raw logits match HF three-way."""
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    assert len(tokenizer) < VOCAB
    prompts_ids = [tokenizer(p)["input_ids"] for p in PROMPTS]

    with _llm(checkpoint) as llm:
        # vLLM serves the checkpoint as a text model with the model's vocabulary.
        assert llm.llm_engine.model_config.multimodal_config is None
        assert llm.llm_engine.model_config.get_vocab_size() == VOCAB
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=ids) for ids in prompts_ids],
            SamplingParams(
                temperature=0,
                max_tokens=OUTPUT_LENGTH,
                ignore_eos=True,
                logprobs=VOCAB,
                detokenize=False,
            ),
        )

    ours, generated = [], []
    for output in outputs:
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == OUTPUT_LENGTH
        generated.append(tokens)
        for step, logprob_dict in enumerate(completion.logprobs):
            assert sorted(logprob_dict)[:VOCAB] == list(range(VOCAB)), (
                f"Step {step} returned {len(logprob_dict)} logits, not all {VOCAB}."
            )
            row = torch.tensor([logprob_dict[i].logprob for i in range(VOCAB)])
            # Greedy sampling picks the largest raw logit.
            assert tokens[step] == int(row.argmax()), f"Step {step}: not the argmax."
            ours.append(row)

    fp32 = _hf_teacher_forced(checkpoint, prompts_ids, generated, torch.float32)
    bf16 = _hf_teacher_forced(checkpoint, prompts_ids, generated, torch.bfloat16)
    assert_close_three_way(fp32, bf16, ours, name="tiny/engine")
