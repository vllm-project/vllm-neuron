# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Falcon through the vLLM offline pipeline on CPU: a tiny checkpoint at TP 4.

The test registers the factory of ``src/`` with vLLM, builds ``LLM(...)`` on the
tiny checkpoint of ``test/falcon_test_utils.py`` in CPU mode, and decodes two
prompts of 300 and 200 tokens together (batch 2), with the engine arguments of
the integration test at a smaller size: one prefill bucket of 512 tokens, one
decode batch of 2, greedy on-device sampling and raw full-vocabulary logits.
The vLLM Neuron model runner builds the model, runs ``load_weights``, binds
the KV cache and runs prefill and decode. The logits of the 8 decoded tokens
of each prompt must pass the three-way check against FP32 and BF16 HF
references teacher-forced on the same tokens.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/falcon/test/unit -v
"""

import importlib.util
import os
import pathlib
import sys

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way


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

PROMPT_LENS = (300, 200)
OUTPUT_LENGTH = 8
MAX_MODEL_LEN = 512


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Set VLLM_NEURON_CPU_MODE=1 for the Falcon unit tests.")


def test_offline_llm_matches_hf(tmp_path):
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.inputs import TokensPrompt

    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    assert method == "fork", (
        "The in-process registration reaches the engine processes only by fork."
    )
    ModelRegistry.register_model(
        utils.ARCHITECTURE, _local_src.load().FalconForCausalLM
    )
    checkpoint = utils.write_tiny_checkpoint(str(tmp_path))
    vocab = utils.TINY_CONFIG["vocab_size"]
    torch.manual_seed(1)
    prompts = [torch.randint(0, vocab, (n,)).tolist() for n in PROMPT_LENS]

    llm = LLM(
        model=checkpoint,
        skip_tokenizer_init=True,
        tensor_parallel_size=utils.TINY_TP,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=len(prompts),
        enforce_eager=True,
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
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in prompts],
            SamplingParams(temperature=0, max_tokens=OUTPUT_LENGTH, logprobs=vocab),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    for index, (prompt, output) in enumerate(zip(prompts, outputs)):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == OUTPUT_LENGTH
        rows = []
        for step, logprobs in enumerate(completion.logprobs):
            assert len(logprobs) == vocab, f"step {step}: {len(logprobs)} logprobs"
            row = torch.full((vocab,), float("-inf"))
            row[torch.tensor(list(logprobs))] = torch.tensor(
                [lp.logprob for lp in logprobs.values()]
            )
            rows.append(row)
        actual = torch.stack(rows)
        # The logits of decoded token s come from position len(prompt) - 1 + s.
        sequence = prompt + tokens
        steps = slice(len(prompt) - 1, len(prompt) - 1 + OUTPUT_LENGTH)
        ref_fp32 = utils.hf_tiny_logits(checkpoint, sequence, torch.float32)[steps]
        ref_bf16 = utils.hf_tiny_logits(checkpoint, sequence, torch.bfloat16)[steps]
        assert_close_three_way(
            ref_fp32, ref_bf16, actual, f"falcon_tiny_offline_prompt{index}"
        )
