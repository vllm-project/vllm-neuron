# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""A tiny end-to-end run through vLLM's offline ``LLM`` in CPU mode.

The test builds the engine on the tiny random checkpoint of
``chatglm_test_utils`` with the engine arguments of
``test/integration/test_model.py`` (TP 1 here, and a 256-token model length):
the in-process registration of both architecture strings, vLLM's own
``ChatGLMConfig`` for ``config.json``, ``skip_tokenizer_init=True`` with
token-id prompts, the raw full-vocabulary logits of
``chatglm_test_utils.full_vocab_generate_fn``, and ``logical_nc_config`` 1.
It decodes 8 greedy tokens for two prompts in one batch and checks:
  1. The logits of every step against the reference (FP32 baseline, BF16
     reference, three-way), teacher-forced along the engine's tokens.
  2. Each sampled token is the argmax of the logits of its step.

The NKI kernels do not run in CPU mode, so this covers the engine path, not
the kernels.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/chatglm/test/unit/test_vllm_engine.py -v
"""

import pytest
import torch

import chatglm_reference as R
import chatglm_test_utils as U
from _local_src import src_package

MAX_MODEL_LEN = 256
STEPS = 8
PROMPT_LENS = (40, 23)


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
    path = str(tmp_path_factory.mktemp("chatglm_tiny_engine"))
    return path, U.write_tiny_checkpoint(path, seed=5)


def _reference_steps(checkpoint, prompt, tokens, dtype) -> torch.Tensor:
    """Teacher-forced reference logits of the decode steps, [steps, vocab]."""
    ids = torch.tensor([prompt + tokens[:-1]])
    logits = R.load_chatglm_reference(checkpoint, dtype)(ids).logits[0]
    return logits[len(prompt) - 1 :].float()


@torch.no_grad()
def test_offline_llm_logits_match_reference(tiny_checkpoint):
    """Two prompts in one batch through ``LLM(...)`` against the reference."""
    from vllm import LLM, ModelRegistry

    from vllm_neuron.accuracy.testing import assert_close_three_way

    checkpoint, config = tiny_checkpoint
    vocab_size = config["padded_vocab_size"]
    for arch in U.ARCHITECTURES:
        ModelRegistry.register_model(arch, src_package().ChatGLMForCausalLM)

    generator = torch.Generator().manual_seed(13)
    prompts = [
        torch.randint(4, vocab_size, (n,), generator=generator).tolist()
        for n in PROMPT_LENS
    ]

    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=1,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=len(prompts),
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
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
        logits, tokens = U.full_vocab_generate_fn(llm, STEPS, vocab_size)(prompts)
    finally:
        llm.llm_engine.engine_core.shutdown()

    assert logits.shape == (STEPS, len(prompts), vocab_size)
    assert tokens.shape == (len(prompts), STEPS)
    assert torch.equal(tokens, logits.argmax(-1).T)
    for i, prompt in enumerate(prompts):
        steps = tokens[i].tolist()
        assert_close_three_way(
            baseline=list(_reference_steps(checkpoint, prompt, steps, torch.float32)),
            expected=list(_reference_steps(checkpoint, prompt, steps, torch.bfloat16)),
            actual=list(logits[:, i]),
            name=f"chatglm_tiny_engine/prompt{i}",
        )
