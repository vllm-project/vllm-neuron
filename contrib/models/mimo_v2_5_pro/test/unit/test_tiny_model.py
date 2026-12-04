# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny MiMo-V2 checkpoint through ``LLM()`` in CPU mode.

The test writes a tiny random checkpoint in the format of the real one (FP8
weights with their block scales, the fused qkv weights in row chunks) and
serves it through the offline ``LLM()`` with the implementation in ``src/``
at TP 4 and LNC 2 (set by the ``tiny_e2e_env`` fixture), so the prefill MoE
runs the NKI ``moe_cte`` kernel in the simulator, as on device. It checks
the logits three ways against the reference of the tests
(the remote-code decoder layers of the checkpoint, an FP32 and a BF16 pass),
as the integration test does on device. At TP 4 each rank owns one query
head, one KV head and 2 of the 8 experts, the per-rank layout of the real
model at TP 64.

Two cases run: greedy on-device sampling (as in the integration test), and
host sampling. The two prompts are random token ids, longer than the
sliding window (32), so the window mask and the sink logits take part before
the decode steps.

Run:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/mimo_v2_5_pro/test/unit/test_tiny_model.py -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_mimo_v2_5_pro_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("mimo_v2_test_utils")

TINY_OUTPUT_LENGTH = 8
TINY_MAX_MODEL_LEN = 256
TENSOR_PARALLEL_SIZE = 4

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
    """Write the tiny checkpoint and compute its three-way reference once."""
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_three_way_reference_logits,
    )

    torch.manual_seed(42)
    ckpt = utils.write_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_mimo_v2")), utils.remote_code_dir()
    )
    hf_config = utils.transformers_config(ckpt)
    vocab = hf_config.vocab_size
    prompts = [
        utils.ids_to_prompt(utils.random_prompt_ids(1, 70, 2, vocab)),
        utils.ids_to_prompt(utils.random_prompt_ids(2, 53, 2, vocab)),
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


@pytest.mark.parametrize("greedy_on_device", [True, False], ids=["ods", "host"])
def test_tiny_llm_logits(tiny_reference, tiny_e2e_env, greedy_on_device):
    """Serve the tiny checkpoint through ``LLM()`` and check the logits three ways."""
    from vllm import LLM

    from vllm_neuron.accuracy.logit_validation import multi_prompt_logit_validation

    _register_model()
    ckpt, vocab, ref = tiny_reference
    llm = LLM(
        model=ckpt,
        dtype="bfloat16",
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        max_num_seqs=1,
        max_model_len=TINY_MAX_MODEL_LEN,
        max_num_batched_tokens=TINY_MAX_MODEL_LEN,
        block_size=128,
        num_gpu_blocks_override=8,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        trust_remote_code=True,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        async_scheduling=False,
        hf_overrides=utils.HF_OVERRIDES,
        additional_config={
            "neuron_config": {
                "on_device_sampling_config": (
                    {"all_greedy": True} if greedy_on_device else None
                ),
                "num_batched_tokens_buckets": [TINY_MAX_MODEL_LEN],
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
    assert result.passed, "Tiny MiMo-V2 logits do not match the reference."
    # Each prompt also passes on its own (the two-way check against TOL_MAP),
    # not only on the aggregate score.
    per_prompt = [ok for ok, _ in result.per_prompt_results]
    assert per_prompt == [True] * len(per_prompt), per_prompt
