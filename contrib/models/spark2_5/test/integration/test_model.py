# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Spark2.5 contrib model, served through vLLM on Neuron.

The test serves ``XHToken/Spark-X2.5-4B`` with the implementation in
``contrib/models/spark2_5/src/`` at TP 2 and LNC 1 on one trn2.48xlarge,
decodes 16 greedy tokens for each prompt, and compares the raw per-token
logits with a golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Prompts
-------
Two one-sentence prompts and one prompt of 1,152 to 1,248 tokens, built in
this file from fixed text (``_long_prompt``). 27 of the 36 layers attend to a
512-token sliding window, so the long prompt crosses the window in prefill
and in every decode step; the short prompts do not reach it.
``max_num_batched_tokens`` equals the 2,048-token model length, so each prompt
prefills in one step and segmented prefill stays off.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It also registers
``src/hf_config.py``'s ``Spark2_5HFConfig`` with ``AutoConfig``, because the
checkpoint's own configuration code does not load with the transformers of
the release. It loads both straight out of this folder, through
``test/_local_src.py``.

The registrations reach vLLM's engine-core and worker processes by
inheritance: the offline ``LLM(...)`` path starts them with the ``fork`` start
method, the default for a Python script. ``_require_fork_start_method`` stops
the test early when ``VLLM_WORKER_MULTIPROC_METHOD`` selects another method.
With ``pip install -e contrib/models/spark2_5`` the plugin entry point
registers both in every process instead, and the test still works.

Checkpoint and reference
------------------------
``SPARK2_5_CHECKPOINT_PATH`` points at a local copy of the pinned revision;
without it the test downloads ``HF_REVISION`` (about 8.2 GB). The reference
is ``test/spark2_5_reference.py``, an independent torch transcription of the
checkpoint's modeling code, run on the host CPU in FP32 (about 17 GB of host
memory) and in BF16. ``golden_variant`` keys the golden cache on the pinned
revision and on this reference.

Running
-------
The engine uses 2 logical NeuronCores at LNC 1 of one trn2.48xlarge:

    VLLM_NEURON_DISABLE_PARALLEL_TRACE=1 \\
    SPARK2_5_CHECKPOINT_PATH=/path/to/Spark-X2.5-4B \\
    pytest contrib/models/spark2_5/test/integration/test_model.py \\
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence.
``create_offline_vllm_generate_fn`` wraps the vLLM ``LLM`` so that it returns
dense per-token logits, and ``multi_prompt_logit_validation`` compares them
three ways. The test asserts ``result.passed``, which is true when every
prompt passes the two-way check against the BF16 reference (no argmax
divergence and every top-K error within ``TOL_MAP``), or the aggregate
sigma-ratio is at most 1.0, or the aggregate Bhattacharyya check passes. It
also asserts the per-prompt checks ``PER_PROMPT_CHECKS`` for every prompt:
the largest L-inf and L2 errors of the Neuron logits against FP32 are below
1.5x those of the CPU BF16 reference.
"""

import os
from types import SimpleNamespace

import pytest
import torch

import spark2_5_test_utils as utils
from _local_src import src_module, src_package
from spark2_5_reference import load_spark2_5_reference

ARCHITECTURE = utils.ARCHITECTURE
MODEL_ID = utils.MODEL_ID
HF_REVISION = utils.HF_REVISION

# Single-node TP 2: 16 Q heads and 4 KV heads give 8 Q heads and 2 KV heads
# on each rank.
TENSOR_PARALLEL_SIZE = 2

# The Logical NeuronCore degree. LNC 1 is the default of vLLM Neuron
# 0.32.0.1.3.0; it is set here so that an inherited NEURON_LOGICAL_NC_CONFIG
# does not change it.
LOGICAL_NC_CONFIG = 1

# Prompts to validate; _long_prompt adds the long one. The reference logits
# come from these same prompts, so no expected text or logits are hard-coded.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# Sliding window of the sliding_attention layers (config.json).
SLIDING_WINDOW = utils.PINNED_CONFIG["sliding_window"]

# Token count of the long prompt, as the golden reference tokenizes it. Every
# count in the range is more than twice the 512-token window.
LONG_PROMPT_MIN_TOKENS = 1152
LONG_PROMPT_MAX_TOKENS = 1248
LONG_PROMPT_TARGET_TOKENS = 1200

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

# Deterministic results across runs.
torch.manual_seed(42)

# The long prompt: an inventory list, then a question about its first lines.
# The answer is more than 1,000 tokens before the question, outside the window
# of the sliding layers.
_LIST_HEADER = (
    "The list below has one line for each crate in a warehouse. Each line "
    "gives the crate number, the contents, the shelf and the weight.\n\n"
)
_LIST_CONTENTS = ("apples", "copper wire", "notebooks", "glass jars", "wool", "rope")
_LIST_SHELVES = ("north", "south", "east", "west", "center")
_LIST_LINES = 200
_LIST_QUESTION = (
    "\n\nQuestion: What were the contents and the shelf of crates 2, 5, 9 and "
    "14?\nAnswer: Crate 2 held"
)


def _list_text() -> str:
    lines = [
        f"Crate {i}: contents {_LIST_CONTENTS[(3 * i) % len(_LIST_CONTENTS)]}, "
        f"shelf {_LIST_SHELVES[(2 * i) % len(_LIST_SHELVES)]}, weight "
        f"{(7 * i) % 53 + 4} kilograms.\n"
        for i in range(1, _LIST_LINES + 1)
    ]
    return _LIST_HEADER + "".join(lines)


def _num_prompt_tokens(tokenizer, prompt: str) -> int:
    """Token count of ``prompt``, tokenized as the golden reference does."""
    ids = tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)
    return ids["input_ids"].shape[1]


def _long_prompt(tokenizer) -> str:
    """Return the long prompt, cut to about LONG_PROMPT_TARGET_TOKENS tokens.

    The cut is at a token boundary, then back to the end of the last whole
    line, so the kept text ends with a whole line before the question.
    """
    num_special = len(tokenizer("")["input_ids"])
    num_question = len(tokenizer(_LIST_QUESTION, add_special_tokens=False)["input_ids"])
    budget = LONG_PROMPT_TARGET_TOKENS - num_special - num_question
    body_ids = tokenizer(_list_text(), add_special_tokens=False)["input_ids"]
    assert len(body_ids) > budget, (
        f"The fixed text has {len(body_ids)} tokens, fewer than {budget}."
    )
    kept = tokenizer.decode(body_ids[:budget])
    prompt = kept[: kept.rfind("\n")].rstrip("\n") + _LIST_QUESTION
    n = _num_prompt_tokens(tokenizer, prompt)
    assert LONG_PROMPT_MIN_TOKENS <= n <= LONG_PROMPT_MAX_TOKENS, (
        f"The long prompt has {n} tokens, outside "
        f"[{LONG_PROMPT_MIN_TOKENS}, {LONG_PROMPT_MAX_TOKENS}]."
    )
    return prompt


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes are forked and so inherit this registry."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which reaches the engine "
            "core and the workers only when they are forked from it. Unset "
            "the variable (the default is fork), or install the folder with "
            "pip install -e contrib/models/spark2_5."
        )


def _register_model() -> None:
    """Load the config class and the factory from ``src/`` and register them."""
    from vllm import ModelRegistry

    src_module("hf_config").register_hf_config()
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


# Batch 1 and batch 4 at a 2,048-token model length. Batch 4 runs each prompt
# as four identical sequences. Each pair compiles its own graphs.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 2048),
        (4, 2048),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the contributed model through vLLM and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        create_offline_vllm_generate_fn,
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    _register_model()
    checkpoint = utils.checkpoint_dir()

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = PROMPTS + [_long_prompt(tokenizer)]

    # The reference reads config.json of the checkpoint itself, so it needs
    # the target dtype only. The checkpoint stores BF16 weights, and the
    # factory accepts bfloat16 only. ``model_id`` and ``golden_variant`` key
    # the golden cache; ``model_checkpoint`` is what the reference loads from.
    model_config = SimpleNamespace(torch_dtype=torch.bfloat16)
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"rev-{HF_REVISION}-torch-reference",
        model_loader=load_spark2_5_reference,
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    prompt_lengths = [len(prompt_ids[0]) for prompt_ids in prompts_input_ids]
    for index, length in enumerate(prompt_lengths):
        print(f"Prompt {index + 1}: {length} tokens")
    assert LONG_PROMPT_MIN_TOKENS <= prompt_lengths[-1] <= LONG_PROMPT_MAX_TOKENS, (
        f"The long prompt has {prompt_lengths[-1]} reference tokens, outside "
        f"[{LONG_PROMPT_MIN_TOKENS}, {LONG_PROMPT_MAX_TOKENS}]."
    )
    assert prompt_lengths[-1] + OUTPUT_LENGTH <= seq_len

    # Four of these arguments are required by logit validation, not optional
    # tuning. Do not remove them:
    #   * max_logprobs=-1 gathers the full vocabulary instead of a top-K slice.
    #   * logprobs_mode="raw_logits" returns raw logits. Without it vLLM returns
    #     normalized log-probabilities, which do not match the reference.
    #   * async_scheduling=False keeps logprobs available. The async path returns
    #     before it computes logprobs, so generate_fn gets no logits.
    #   * on_device_sampling_config={"all_greedy": True} makes sampling greedy
    #     and deterministic, so a rerun compares the same token sequence.
    #
    # The two bucket lists pin compilation to the one shape this case uses,
    # instead of a power-of-2 ladder up to each limit.
    llm = LLM(
        model=checkpoint,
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
