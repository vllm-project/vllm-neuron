# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""A tiny end-to-end run through vLLM's offline ``LLM`` in CPU mode.

The test builds the engine on a tiny random checkpoint in the layout of the
published checkpoint (``telechat2_test_utils.write_tiny_checkpoint``: 2
layers, 4 heads of 128 dims, the remote code of the pinned revision) with the
engine arguments of ``test/integration/test_model.py`` at TP 2 and a 256-token
model length: the in-process registration of ``TeleChatForCausalLM``,
``trust_remote_code=True`` for the config, ``generation_config="vllm"``, raw
logits of the whole vocabulary, and ``logical_nc_config`` 1. TP 2 puts 2 Q
heads and 2 KV heads on each rank, so decode takes the per-head block table
and ``scatter_new_kv`` path, as TP 16 does for the 35B checkpoint. The engine
decodes 8 greedy tokens for two prompts in one batch, and the test checks:
  1. The logits of every step against the reference (FP32 baseline, BF16
     reference, three-way), teacher-forced along the engine's tokens.
  2. Each sampled token has the largest logit of its step.

The torch fallback of the fused decode attention does not take a per-head
block table, so the test runs the NKI kernels in the NKI simulator
(``NKI_SIMULATOR=1`` with the Trn2 target) and the engine core in-process.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/telechat2/test/unit/test_tiny_engine.py -v
"""

import pytest
import torch

import telechat2_reference as ref
import telechat2_test_utils as U
from _local_src import src_package

MAX_MODEL_LEN = 256
STEPS = 8
PROMPT_LENS = (40, 23)
TINY_TP = 2
# 8 blocks of 32 positions hold one 256-token sequence; two sequences and the
# null block fit in 32.
NUM_KV_BLOCKS = 32

# The NKI simulator for the decode kernel, the engine core in the test
# process, and no minimum KV cache budget for the tiny model.
_ENV = {
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
}


@pytest.fixture(autouse=True, scope="module")
def _engine_env():
    """Set the environment of the tiny engine run, and restore it after."""
    mp = pytest.MonkeyPatch()
    for key, value in _ENV.items():
        mp.setenv(key, value)
    yield
    mp.undo()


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
    path = str(tmp_path_factory.mktemp("telechat2_tiny_engine"))
    raw = U.write_tiny_checkpoint(path, seed=5)
    return path, raw


def _generate(llm, prompts: list[list[int]], vocab_size: int):
    """Greedy-decode ``STEPS`` tokens and return dense logits and the tokens."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    outputs = llm.generate(
        [TokensPrompt(prompt_token_ids=p) for p in prompts],
        SamplingParams(
            temperature=0.0,
            max_tokens=STEPS,
            ignore_eos=True,
            logprobs=vocab_size,
            detokenize=False,
        ),
    )
    all_logits, all_tokens = [], []
    for output in outputs:
        completion = output.outputs[0]
        assert len(completion.logprobs) == STEPS
        rows = []
        for step in completion.logprobs:
            assert len(step) == vocab_size, "vLLM did not return the full vocabulary"
            row = torch.full((vocab_size,), float("-inf"))
            row[torch.tensor(list(step.keys()))] = torch.tensor(
                [lp.logprob for lp in step.values()]
            )
            rows.append(row)
        all_logits.append(torch.stack(rows))
        all_tokens.append(torch.tensor(completion.token_ids[:STEPS]))
    return torch.stack(all_logits, dim=1), torch.stack(all_tokens)


def _reference_steps(checkpoint, prompt, tokens, dtype) -> torch.Tensor:
    """Teacher-forced reference logits of the decode steps, [steps, vocab]."""
    model = ref.load_reference(checkpoint, dtype)
    ids = torch.tensor([prompt + tokens[:-1]])
    logits = model(ids, use_cache=False).logits[0]
    return logits[len(prompt) - 1 :].float()


@torch.no_grad()
def test_offline_llm_logits_match_reference(tiny_checkpoint):
    """Two prompts in one batch through ``LLM(...)`` at TP 2 against the reference."""
    from vllm import LLM, ModelRegistry

    from vllm_neuron.accuracy.testing import assert_close_three_way

    checkpoint, raw = tiny_checkpoint
    vocab_size = raw["vocab_size"]
    ModelRegistry.register_model(U.ARCHITECTURE, src_package().TeleChatForCausalLM)

    generator = torch.Generator().manual_seed(13)
    prompts = [
        torch.randint(6, vocab_size, (n,), generator=generator).tolist()
        for n in PROMPT_LENS
    ]

    llm = LLM(
        model=checkpoint,
        trust_remote_code=True,
        tensor_parallel_size=TINY_TP,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=len(prompts),
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        generation_config="vllm",
        # A small KV cache: the simulator copies the cache it reads.
        num_gpu_blocks_override=NUM_KV_BLOCKS,
        additional_config={
            "logical_nc_config": 1,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [len(prompts)],
            },
        },
    )
    try:
        logits, tokens = _generate(llm, prompts, vocab_size)
    finally:
        llm.llm_engine.engine_core.shutdown()

    assert logits.shape == (STEPS, len(prompts), vocab_size)
    assert tokens.shape == (len(prompts), STEPS)
    # Greedy: each sampled token has the largest logit of its step. BF16
    # logits can tie, and the on-device argmax may pick any of the tied ids.
    sampled = logits.gather(-1, tokens.T.unsqueeze(-1)).squeeze(-1)
    assert torch.equal(sampled, logits.max(-1).values)

    for i, prompt in enumerate(prompts):
        steps = tokens[i].tolist()
        assert_close_three_way(
            baseline=list(_reference_steps(checkpoint, prompt, steps, torch.float32)),
            expected=list(_reference_steps(checkpoint, prompt, steps, torch.bfloat16)),
            actual=list(logits[:, i]),
            name=f"telechat2_tiny_engine/prompt{i}",
        )
