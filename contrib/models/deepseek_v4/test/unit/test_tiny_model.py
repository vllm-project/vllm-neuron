# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny DeepSeek-V4 checkpoint through ``LLM()`` in CPU mode.

The test writes a tiny random checkpoint in the format of the real one (FP8
and packed FP4 weights with their block scales) and serves it through the
offline ``LLM()`` with the implementation in ``src/``. It checks the logits
three ways against the HuggingFace reference of transformers (an FP32 and a
BF16 pass), as the integration test does on device.

Three cases run:

- ``tp4_ep4``: TP 4 with expert parallelism and greedy on-device sampling,
  as in the integration test. Each rank owns one of the 4 heads (a part of
  its output group) and 2 complete experts of the 8, the per-rank layout of
  the real model at TP 64 with EP 64.
- ``tp2``: TP 2 without expert parallelism, with host sampling. Each rank
  owns one output group and one half of the intermediate dimension of every
  expert.
- ``tp4_ep4_chunked``: ``tp4_ep4`` with a 64-token step, so each prompt
  prefills in 3 chunks, and each chunk attends to the cached KV of the chunks
  before it.

The two prompts are random token ids, longer than the sliding window (16) and
than one HCA window (128), so the sliding mask, the CSA entries and one
complete HCA entry all take part before the decode steps.

Run:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/deepseek_v4/test/unit/test_tiny_model.py -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_deepseek_v4_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("deepseek_v4_test_utils")

TINY_OUTPUT_LENGTH = 12
TINY_MAX_MODEL_LEN = 256

# The tolerance map of the integration test (the bf16 dense-golden map of the
# contrib template). The argmax (divergence) bound stays at 1e-5.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    from vllm_neuron import envs

    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("This is a CPU test. Set VLLM_NEURON_CPU_MODE=1 to run it.")


@pytest.fixture(scope="module")
def tiny_reference(tmp_path_factory):
    """Write the tiny checkpoint and compute its three-way HF reference once."""
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_three_way_reference_logits,
    )

    torch.manual_seed(42)
    ckpt = utils.write_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_dsv4")))
    hf_config = utils.transformers_config(ckpt)
    vocab = hf_config.vocab_size
    prompts = [
        utils.ids_to_prompt(utils.random_prompt_ids(1, 140, 2, vocab)),
        utils.ids_to_prompt(utils.random_prompt_ids(2, 133, 2, vocab)),
    ]
    ref = generate_three_way_reference_logits(
        ckpt,
        torch.bfloat16,
        TINY_OUTPUT_LENGTH,
        prompts,
        utils.IdTokenizer(),
        config=hf_config,
        model_loader=utils.load_hf_reference,
    )
    return ckpt, vocab, ref


def _register_model() -> None:
    """Register the factory of ``src/`` in this process (forked workers inherit it)."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        utils.ARCHITECTURE, getattr(_local_src.load(), utils.ARCHITECTURE)
    )


# (tp, enable_expert_parallel, on-device greedy sampling, max_num_batched_tokens)
_CASES = {
    # The layout and the sampling of the integration test: each prompt
    # prefills in one step.
    "tp4_ep4": (4, True, True, TINY_MAX_MODEL_LEN),
    # Host sampling, no expert parallelism.
    "tp2": (2, False, False, TINY_MAX_MODEL_LEN),
    # A 64-token step: each prompt prefills in 3 chunks, and each chunk
    # attends to the KV cache of the chunks before it.
    "tp4_ep4_chunked": (4, True, True, 64),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_tiny_llm_logits(tiny_reference, tiny_e2e_env, case):
    """Serve the tiny checkpoint through ``LLM()`` and check the logits three ways."""
    from vllm import LLM

    from vllm_neuron.accuracy.logit_validation import multi_prompt_logit_validation

    tp, enable_expert_parallel, greedy_on_device, step_tokens = _CASES[case]
    _register_model()
    ckpt, vocab, ref = tiny_reference
    llm = LLM(
        model=ckpt,
        dtype="bfloat16",
        tensor_parallel_size=tp,
        enable_expert_parallel=enable_expert_parallel,
        max_num_seqs=1,
        max_model_len=TINY_MAX_MODEL_LEN,
        max_num_batched_tokens=step_tokens,
        block_size=128,
        num_gpu_blocks_override=8,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        async_scheduling=False,
        # The model dequantizes the FP8 and FP4 checkpoint weights itself.
        hf_overrides={"quantization_config": {}},
        additional_config={
            "neuron_config": {
                "on_device_sampling_config": (
                    {"all_greedy": True} if greedy_on_device else None
                ),
                "num_batched_tokens_buckets": [step_tokens],
                "num_seqs_buckets": [1],
            }
        },
    )
    try:
        generate_fn = utils.full_vocab_generate_fn(llm, TINY_OUTPUT_LENGTH, vocab)
        result = multi_prompt_logit_validation(
            prompts_input_ids=[[list(ids) for ids in p] for p in ref["input_ids"]],
            generate_fn=generate_fn,
            prompts_expected_logits=ref["dtype_logits"],
            prompts_baseline_logits=ref["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=1,
            tol_map=TOL_MAP,
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
    assert result.passed, (
        f"Tiny DeepSeek-V4 logits do not match the HF reference ({case})."
    )
    # Each prompt also passes on its own (the two-way check against TOL_MAP),
    # not only on the aggregate score.
    per_prompt = [ok for ok, _ in result.per_prompt_results]
    assert per_prompt == [True] * len(per_prompt), f"{case}: {per_prompt}"
