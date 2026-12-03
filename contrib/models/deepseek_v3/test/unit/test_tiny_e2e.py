# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-V3 through the vLLM offline pipeline on CPU: a tiny checkpoint at TP 4.

The test registers the factory of ``src/`` with vLLM, builds ``LLM(...)`` on a
tiny checkpoint of ``test/deepseek_v3_test_utils.py`` (query LoRA, 4 expert
groups, default RoPE: see ``TINY_E2E_OVERRIDES``) in CPU mode, and decodes two
prompts of 700 and 200 tokens together (batch 2), with the engine arguments of
the integration test at a smaller size: a 1024-token model length, prefill in
chunks of 512 tokens with segmented prefill (``kv_segment_size_buckets``), so
the 700-token prompt takes two prefill steps and the second one reads the
first one's latent rows from the cache, one decode batch of 2, greedy
on-device sampling and raw full-vocabulary logits. Each token of the tiny
checkpoint uses all 8 routed experts (see ``TINY_CONFIG``). The checkpoint has
the ``config.json`` layout of the pinned checkpoint (``model_type``
``deepseek_v3``), so vLLM builds the transformers ``DeepseekV3Config``, as for
the real checkpoint. The vLLM Neuron model runner builds the model, runs
``load_weights``, binds the KV cache and runs prefill and decode. The logits of
the 8 decoded tokens of each prompt must pass the three-way check against FP32
and BF16 HF references teacher-forced on the same tokens.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/deepseek_v3/test/unit -v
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

PROMPT_LENS = (700, 200)
OUTPUT_LENGTH = 8
MAX_MODEL_LEN = 1024
PREFILL_CHUNK = 512


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Set VLLM_NEURON_CPU_MODE=1 for the DeepSeek-V3 unit tests.")


def test_offline_llm_matches_hf(tmp_path):
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.inputs import TokensPrompt

    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    assert method == "fork", (
        "The in-process registration reaches the engine processes only by fork."
    )
    ModelRegistry.register_model(
        utils.ARCHITECTURE, _local_src.load().DeepseekV3ForCausalLM
    )
    checkpoint = utils.write_tiny_checkpoint(
        str(tmp_path), overrides=utils.TINY_E2E_OVERRIDES
    )
    vocab = utils.TINY_CONFIG["vocab_size"]
    torch.manual_seed(1)
    prompts = [torch.randint(0, vocab, (n,)).tolist() for n in PROMPT_LENS]

    llm = LLM(
        model=checkpoint,
        skip_tokenizer_init=True,
        tensor_parallel_size=utils.TINY_TP,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=PREFILL_CHUNK,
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
                "num_batched_tokens_buckets": [PREFILL_CHUNK],
                "kv_segment_size_buckets": [PREFILL_CHUNK],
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
        ref_fp32 = utils.hf_logits(checkpoint, sequence, torch.float32)[steps]
        ref_bf16 = utils.hf_logits(checkpoint, sequence, torch.bfloat16)[steps]
        assert_close_three_way(
            ref_fp32, ref_bf16, actual, f"deepseek_v3_tiny_offline_prompt{index}"
        )
