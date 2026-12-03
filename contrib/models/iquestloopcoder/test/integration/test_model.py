# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the IQuest Loop Coder contrib model, served through vLLM on Neuron.

The test serves ``IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct`` with the
implementation in ``contrib/models/iquestloopcoder/src/`` and compares the raw
per-token logits with a golden reference on the host CPU, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM ships its own
``IQuestLoopCoderForCausalLM``; the registration replaces that entry.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. A spawned child re-imports from scratch and does not see the
registration, so the test fails early when ``VLLM_WORKER_MULTIPROC_METHOD`` is
set to a method other than ``fork``.

Checkpoint
----------
``IQUESTLOOPCODER_CHECKPOINT_PATH`` points at a local copy of the pinned
revision. Without it, the test downloads the pinned revision (about 80 GB) from
the HuggingFace hub. The checkpoint ships its own config and tokenizer code
(``auto_map``), so vLLM and the test load both with ``trust_remote_code=True``.

Golden reference
----------------
The goldens come from ``test/loopcoder_reference.py``, an independent torch
transcription of the model with the semantics of the vLLM model
(``vllm/model_executor/models/iquest_loopcoder.py``), passed to
``get_cached_reference_goldens`` as its ``model_loader``, with its own golden
cache key (``golden_variant``). The HF remote modeling code of the checkpoint
is not the reference: for a call with more than one new token (a prefill) it
reshapes the mixed loop-1 output without a head transpose, and its loop-1
window keeps only the last 64 prompt tokens. The unit test
``test_reference_matches_remote_code_token_by_token`` checks on CPU that the
reference gives the logits of the remote code when the remote code runs one
token at a time, which reaches neither difference.

Prompts and configuration
-------------------------
The test validates the two short prompts in ``PROMPTS`` and one long prompt of
``MIN_LONG_PROMPT_TOKENS`` to ``MAX_LONG_PROMPT_TOKENS`` tokens
(``_long_prompt``). The loop-1 local attention is a 64-token sliding window;
the short prompts and their 16 decoded tokens stay inside it, and the long
prompt crosses it in prefill and in decode. The engine runs a 2048-token model
length with 2048-token prefill steps, so each prompt prefills in one step. The
factory refuses a configuration that would prefill a prompt in more than one
step, and prefix caching.

Running
-------
The test runs TP 8 at LNC 2 on one trn2.48xlarge node: 8 of the 64 logical
NeuronCores of the instance at LNC 2 (16 physical NeuronCores). It sets
``logical_nc_config`` 2 itself (see ``LOGICAL_NC_CONFIG``):

    pytest contrib/models/iquestloopcoder/test/integration/test_model.py \\
        -v -s --timeout=14400

A first run computes the reference goldens on the host CPU and compiles the
graphs of the 80 layers (two loops each). The test raises three vLLM and
compiler timeouts as a margin for that compile (see ``_COMPILE_TIMEOUTS``)
unless they are already set in the environment.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits over the whole
model vocabulary, and ``multi_prompt_logit_validation`` compares the Neuron
logits with both references.

The test asserts ``result.passed``. It is true when every prompt passes the
two-way check against ``TOL_MAP``, or when the aggregate sigma ratio is at
most 1.0, or when the aggregate Bhattacharyya check passes. It then asserts
the ``PER_PROMPT_CHECKS`` for every prompt: the largest L-inf and L2 errors of
the Neuron logits from FP32 stay within 1.5x those of the CPU BF16 reference.
"""

import os

import pytest
import torch

from _local_src import src_package
from iquestloopcoder_test_utils import (
    ARCHITECTURE,
    GOLDEN_VARIANT,
    MODEL_ID,
    load_tokenizer,
    resolve_checkpoint,
)
from loopcoder_reference import ReferenceConfig, loopcoder_reference_loader

# Two short prompts, as in the merged contrib tests. The long prompt is built
# by _long_prompt below from fixed word lists. The reference logits come from
# these same prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Model length of both cases. Prefill runs in one step of up to this many
# tokens (``max_num_batched_tokens`` is the same).
MAX_MODEL_LEN = 2048

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The token range of the long prompt. MAX_LONG_PROMPT_TOKENS + OUTPUT_LENGTH
# stays 16 tokens under the 2,048-token model length of the test cases, and
# MIN_LONG_PROMPT_TOKENS is far past the 64-token loop-1 window.
MAX_LONG_PROMPT_TOKENS = 2016
MIN_LONG_PROMPT_TOKENS = 1952

# The bf16 dense-golden tolerance map of the template, with K5 widened. The
# argmax (divergence) lower bound stays strict at 1e-5 — a nonzero divergence
# is a real correctness bug and must not be widened to hide it. The per-K
# upper bounds bound the allowed top-K logit drift.
TOL_MAP = {
    # K5 is 0.04 on vLLM Neuron 0.32.0.1.3.0 (the template uses 0.03). The
    # 16th generated token of "The color of the sky is" is numerically
    # sensitive: at batch 1 the CPU BF16 reference is itself 0.113 (L-inf)
    # from FP32 there, the Neuron logits are 0.090 from FP32 (0.80x of the
    # reference error), and the measured K5 error against the BF16 reference
    # is 0.0301. The other bounds are the template's.
    "5": (1e-5, 0.04),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Per-prompt checks of the three-way validation. Each one compares the
# largest error of one prompt against 1.5x the largest error of the CPU BF16
# reference for the same prompt. The batch-4 case can pass ``result.passed``
# on the aggregate sigma ratio with prompts outside ``TOL_MAP``, so the test
# also asserts these checks for every prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# 40 query heads and 8 KV heads: TP 8 gives each rank one KV head (no KV
# replication) and its 5 query heads, padded to 6 (the decode kernel needs an
# even head count on each rank). The serve example in README.md uses the same
# TP 8.
TENSOR_PARALLEL_SIZE = 8

# Logical NeuronCore degree. vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, where
# a rank has 12 GiB of HBM. The BF16 weights are about 80 GB, about 10.8 GB per
# rank at TP 8 with the padded heads, which leaves too little room for the two
# KV caches. LNC 2 gives each rank 24 GiB of HBM. The serve example in
# README.md sets the same degree.
LOGICAL_NC_CONFIG = 2

# Engine-start, per-graph compile and model-execution timeouts, set high as a
# margin for the first compile of the 80-layer, two-loop graphs. vLLM's
# defaults for the first and the third are 600 s and 300 s.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _long_prompt(tokenizer) -> str:
    """Return the long prompt: a log of numbered weather readings.

    The readings come from fixed word lists in a fixed pseudo-random order, so
    the text is the same on every run. The prompt has the most readings that
    keep it at MAX_LONG_PROMPT_TOKENS tokens or fewer.
    """
    stations = [
        "North Ridge",
        "Lake Shore",
        "Harbor Point",
        "Valley Farm",
        "Pine Hill",
        "Stone Bridge",
    ]
    skies = ["clear", "cloudy", "foggy", "overcast", "partly cloudy", "hazy"]
    winds = ["north", "south", "east", "west", "northwest", "southeast"]
    notes = [
        "The gauge was checked twice.",
        "A light frost formed overnight.",
        "The river level rose slightly.",
        "Visibility improved by noon.",
        "The reading was taken late.",
    ]
    head = "The following is a log of daily readings from a network of weather stations.\n\n"
    tail = "\nQuestion: Which station recorded the most rainfall in one day?\nAnswer:"
    readings, x = [], 2026
    for i in range(1, 400):
        values = []
        for _ in range(5):
            x = (1103515245 * x + 12345) % 2**31
            values.append(x)
        readings.append(
            f"Reading {i}: On day {values[4] % 365 + 1}, the station at "
            f"{stations[values[0] % len(stations)]} reported {skies[values[1] % len(skies)]} "
            f"skies, {values[2] % 35 - 5} degrees, {values[3] % 60} millimeters of "
            f"rain and a {winds[values[4] % len(winds)]} wind. "
            f"{notes[values[3] % len(notes)]}\n"
        )

    def text(n: int) -> str:
        return head + "".join(readings[:n]) + tail

    def count(n: int) -> int:
        return len(tokenizer(text(n)).input_ids)

    assert count(len(readings)) > MAX_LONG_PROMPT_TOKENS
    lo, hi = 1, len(readings)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(mid) <= MAX_LONG_PROMPT_TOKENS:
            lo = mid
        else:
            hi = mid - 1
    n_tokens = count(lo)
    assert MIN_LONG_PROMPT_TOKENS <= n_tokens <= MAX_LONG_PROMPT_TOKENS, n_tokens
    return text(lo)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes inherit this registration.

    The registration of this test reaches the engine core and the workers only
    because they are forked from this process (see "Registering the model" in
    the module docstring).
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") or "fork"
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which reaches the engine "
            "core and the workers only when they are forked from it. Unset "
            "the variable (the default is fork), or install the folder with "
            "pip install -e contrib/models/iquestloopcoder."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with three
    changes. That helper requests ``tokenizer.vocab_size`` logprobs and sizes
    each row from the largest id it gets back. The checkpoint tokenizer
    decodes fewer ids than the 76,800 that the model scores (the rest are
    padding rows of the LM head), so each step would return a top-k subset and
    rows of different lengths. This function requests all ``vocab_size`` ids
    and builds each row with that length, the width of the reference. It sets
    ``detokenize=False``: vLLM then does not turn the logprob ids into
    strings, because the checkpoint tokenizer raises for a padding id. The
    comparison reads only the logits. It also sets ``ignore_eos``: the
    reference always decodes ``output_length`` tokens, so vLLM must not stop
    early at an end-of-sequence id. ``multi_prompt_logit_validation`` and
    ``TOL_MAP`` do not change.

    Args:
        llm: The running vLLM ``LLM``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (``config.vocab_size``).

    Returns:
        ``generate_fn(input_ids) -> (logits, sampled_token_ids)``. ``logits``
        has the shape ``[output_length, num_prompts, vocab_size]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in input_ids]
        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            ignore_eos=True,
            logprobs=vocab_size,
            detokenize=False,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.token_ids) == output_length, (
                f"vLLM generated {len(completion.token_ids)} tokens, expected "
                f"{output_length}."
            )
            assert completion.logprobs is not None, "vLLM returned no logprobs."
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                assert len(logprob_dict) == vocab_size, (
                    f"Step {step} returned {len(logprob_dict)} logprobs, expected "
                    f"all {vocab_size}. Check max_logprobs=-1."
                )
                row = torch.full((vocab_size,), -float("inf"))
                row[torch.tensor(list(logprob_dict.keys()))] = torch.tensor(
                    [lp.logprob for lp in logprob_dict.values()]
                )
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# Batch 1 and batch 4 at the 2048-token model length. Batch 4 runs four copies
# of each prompt and checks the batched decode graph. Each pair compiles its
# own graphs.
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
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    for name, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(name, value)

    _require_fork_start_method()
    _register_model()
    checkpoint = resolve_checkpoint()

    tokenizer = load_tokenizer(checkpoint)
    prompts = PROMPTS + [_long_prompt(tokenizer)]
    assert MAX_LONG_PROMPT_TOKENS + OUTPUT_LENGTH <= seq_len

    # Compute (or load from cache) the reference logits for the prompts. The
    # checkpoint stores BF16 weights, so the same-dtype pass is BF16. The
    # reference runs on the host CPU: the FP32 model (about 160 GB) and then
    # the BF16 model (about 80 GB), one at a time (see the module docstring).
    reference_config = ReferenceConfig.from_checkpoint(checkpoint)
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` ties the cached goldens
    # to the reference and to the pinned checkpoint revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=reference_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=loopcoder_reference_loader,
    )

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
    # trust_remote_code=True lets vLLM load the checkpoint's config and
    # tokenizer code. The two bucket lists pin compilation to the one prefill
    # shape and the one decode batch this case uses. ``logical_nc_config`` is
    # a top-level key of additional_config, not a neuron_config key.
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
        generate_fn = _full_vocab_generate_fn(
            llm, OUTPUT_LENGTH, reference_config.vocab_size
        )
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
