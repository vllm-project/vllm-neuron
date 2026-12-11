# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the InternLM2 contrib model, served through vLLM on Neuron.

The test serves ``internlm/internlm2-7b`` with the implementation in
``contrib/models/internlm2/src/`` and compares the raw per-token logits with
a golden reference on the host CPU, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``), replacing vLLM's own
mapping for ``InternLM2ForCausalLM``. The engine-core and worker processes
inherit the registration because the offline ``LLM(...)`` path forks them, so
the test fails early when ``VLLM_WORKER_MULTIPROC_METHOD`` is set to a method
other than ``fork``.

Checkpoint and reference
------------------------
``INTERNLM2_CHECKPOINT_PATH`` points at a local copy of the pinned revision
(``HF_REVISION`` in ``test/internlm2_test_utils.py``); without it, the test
downloads that revision (about 15.5 GB). The remote modeling code of the
checkpoint does not build with transformers 5.17, so the reference is the
pure-torch transcription in ``test/internlm2_reference.py``, with its own
golden cache key. The unit test ``test_reference_matches_remote_code``
checks that the two agree. The prompt ids come from the remote SentencePiece
tokenizer class of the checkpoint (``load_tokenizer``), with BOS first.

Running
-------
The test runs TP 8 at LNC 1 on one trn2.48xlarge node (8 NeuronCores):

    pytest contrib/models/internlm2/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence.
``create_offline_vllm_generate_fn`` returns dense per-token logits over the
whole vocabulary (the tokenizer and the model both have 92,544 ids), and
``multi_prompt_logit_validation`` compares them with both references.

The test asserts ``result.passed``: every prompt passes the two-way check
against ``TOL_MAP``, or the aggregate sigma ratio is at most 1.0, or the
aggregate Bhattacharyya check passes. It also asserts the per-prompt checks
``PER_PROMPT_CHECKS`` for every prompt: the largest L-inf and L2 errors of
the Neuron logits against FP32 are below 1.5x those of the CPU BF16
reference.
"""

import os

import pytest
import torch

from _local_src import src_package
from internlm2_reference import load_internlm2_reference
from internlm2_test_utils import (
    ARCHITECTURE,
    GOLDEN_VARIANT,
    MODEL_ID,
    load_remote_config,
    load_tokenizer,
    resolve_checkpoint,
)

# Prompts to validate. The reference logits come from these same prompts, so
# no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Model length of both cases. ``max_num_batched_tokens`` is the same, so each
# prompt prefills in one step and segmented prefill stays off.
MAX_MODEL_LEN = 2048

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the template. The argmax (divergence)
# lower bound stays strict at 1e-5 — a nonzero divergence is a real
# correctness bug and must not be widened to hide it. The per-K upper bounds
# bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Per-prompt checks of the three-way validation. Each one compares the
# largest error of one prompt against 1.5x the largest error of the CPU BF16
# reference for the same prompt. ``result.passed`` also accepts an aggregate
# pass when a prompt misses ``TOL_MAP``; these checks still bound every prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# 32 query heads and 8 KV heads: TP 8 gives each rank 4 query heads and one
# KV head.
TENSOR_PARALLEL_SIZE = 8

# LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0. The test sets it
# explicitly, because a Kubernetes Neuron device plugin can set
# NEURON_LOGICAL_NC_CONFIG=2.
LOGICAL_NC_CONFIG = 1

# Engine-start, graph-compile and model-execution timeouts, raised for the
# first compile of the 32-layer graphs.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes inherit this registration."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") or "fork"
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which reaches the engine "
            "core and the workers only when they are forked from it. Unset "
            "the variable (the default is fork), or install the folder with "
            "pip install -e contrib/models/internlm2."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


# Batch 1 and batch 4 at the 2048-token model length. Batch 4 runs four copies
# of each prompt. Each pair compiles its own graphs.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the contributed model through vLLM and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from vllm import LLM

    from vllm_neuron.accuracy import (
        create_offline_vllm_generate_fn,
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    for name, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(name, value)

    _require_fork_start_method()
    _register_model()
    checkpoint = resolve_checkpoint()

    # Compute (or load from cache) the reference logits for PROMPTS on the
    # host CPU. The checkpoint stores BF16 weights (torch_dtype in
    # config.json), so the same-dtype reference is BF16.
    # ``golden_variant`` ties the cached goldens to the pure-torch reference,
    # the SentencePiece tokenizer and the pinned checkpoint revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=load_remote_config(checkpoint),
        tokenizer=load_tokenizer(checkpoint),
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=load_internlm2_reference,
    )

    # Four of these arguments are required by logit validation, not optional
    # tuning. Do not remove them:
    #   * max_logprobs=-1 gathers the full vocabulary instead of a top-K slice.
    #   * logprobs_mode="raw_logits" returns raw logits. Without it vLLM returns
    #     normalized log-probabilities, which do not match the reference.
    #   * async_scheduling=False keeps logprobs available. The async path returns
    #     before it computes logprobs, so generate_fn gets no logits.
    #   * on_device_sampling_config={"all_greedy": True} makes sampling greedy
    #     and deterministic.
    #
    # trust_remote_code=True loads the checkpoint's config code. The two
    # bucket lists pin compilation to the one shape this case uses.
    llm = LLM(
        model=checkpoint,
        trust_remote_code=True,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [seq_len],
                "num_seqs_buckets": [batch_size],
            },
        },
    )
    try:
        generate_fn = create_offline_vllm_generate_fn(llm, OUTPUT_LENGTH)
        prompts_input_ids = [
            [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
        ]
        result = multi_prompt_logit_validation(
            prompts_input_ids=prompts_input_ids,
            generate_fn=generate_fn,
            prompts_expected_logits=cached_goldens["dtype_logits"],
            prompts_baseline_logits=cached_goldens["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=batch_size,
            tol_map=TOL_MAP,
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
        n_prompts = len(result.per_prompt_results)
        for check in PER_PROMPT_CHECKS:
            value = result.aggregate_metrics.get(check)
            assert value == f"{n_prompts}/{n_prompts}", (
                f"{check} is {value} for parameters: {batch_size=}, {seq_len=}"
            )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
