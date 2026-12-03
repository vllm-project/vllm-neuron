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
it builds the engine (option 1 in ``contrib/README.md``), loading the factory
from this folder through ``test/_local_src.py``. The registration replaces
vLLM's own ``IQuestLoopCoderForCausalLM``. The engine core and the workers
inherit it only when they are forked from this process, so the test fails
early when ``VLLM_WORKER_MULTIPROC_METHOD`` is set to a method other than
``fork``.

Checkpoint and reference
------------------------
``IQUESTLOOPCODER_CHECKPOINT_PATH`` points at a local copy of the pinned
revision; without it, the test downloads the pinned revision (about 80 GB).
The goldens come from ``test/loopcoder_reference.py``, an independent torch
transcription with the semantics of vLLM's model
(``vllm/model_executor/models/iquest_loopcoder.py``), passed to
``get_cached_reference_goldens`` as its ``model_loader``. The checkpoint's
remote modeling code differs from it in a prefill; the unit test
``test_reference_matches_remote_code_token_by_token`` checks the reference
against the remote code run one token at a time.

Prompts
-------
Two short prompts (``PROMPTS``) stay inside the 64-token loop-1 window with
their 16 decoded tokens; one long prompt (``_long_prompt``) crosses it in
prefill and in decode. With 2048-token prefill steps, each prompt prefills in
one step.

Running
-------
The test runs TP 8 at LNC 2 on one trn2.48xlarge node:

    pytest contrib/models/iquestloopcoder/test/integration/test_model.py \\
        -v -s --timeout=14400

A first run computes the reference goldens on the host CPU and compiles the
graphs of both loops; the test raises three timeouts for that
(``_COMPILE_TIMEOUTS``) unless they are already set.

Logit validation
----------------
``_full_vocab_generate_fn`` wraps the vLLM ``LLM`` so that it returns dense
per-token logits over the whole model vocabulary, and
``multi_prompt_logit_validation`` compares them with the FP32 baseline and the
BF16 teacher-forced pass of the reference. The test asserts ``result.passed``
and then ``PER_PROMPT_CHECKS`` for every prompt.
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

# Two short prompts. The long prompt is built by _long_prompt below. The
# reference logits come from these same prompts, so no expected text or logits
# are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Model length of both cases. Prefill runs in one step of up to this many
# tokens (``max_num_batched_tokens`` is the same).
MAX_MODEL_LEN = 2048

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The token range of the long prompt: it fits the model length with
# OUTPUT_LENGTH generated tokens and is far past the 64-token loop-1 window.
MAX_LONG_PROMPT_TOKENS = 2016
MIN_LONG_PROMPT_TOKENS = 1952

# The bf16 dense-golden tolerance map. The argmax (divergence) lower bound
# stays strict at 1e-5 — a nonzero divergence is a real correctness bug and
# must not be widened to hide it. The per-K upper bounds bound the allowed
# top-K logit drift.
TOL_MAP = {
    # K5 is 0.04, not 0.03: at generated token 15 of "The color of the sky
    # is" the CPU BF16 reference is 0.113 (L-inf) from FP32, Neuron is 0.090,
    # and the K5 error against the BF16 reference is 0.0301.
    "5": (1e-5, 0.04),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Asserted for every prompt: the largest Neuron error from FP32 stays under
# 1.5x that of the CPU BF16 reference. ``result.passed`` can pass on the
# aggregate sigma ratio with a prompt outside ``TOL_MAP``.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# 40 query heads and 8 KV heads: TP 8 gives each rank one KV head and its 5
# query heads, padded to 6 (the decode kernel needs an even head count).
TENSOR_PARALLEL_SIZE = 8

# Logical NeuronCore degree. At the default LNC 1 a rank has 12 GiB of HBM,
# too little for the TP 8 weights and the two KV caches; LNC 2 gives 24 GiB.
LOGICAL_NC_CONFIG = 2

# Engine-start, per-graph compile and model-execution timeouts, raised for the
# first compile of the 80-layer, two-loop graphs.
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
    changes, because the checkpoint tokenizer decodes fewer ids than the
    76,800 that the model scores (the rest are padding rows of the LM head):

    * it requests all ``vocab_size`` logprobs and builds each row with that
      length, the width of the reference;
    * it sets ``detokenize=False``, because the tokenizer raises for a
      padding id;
    * it sets ``ignore_eos``, because the reference always decodes
      ``output_length`` tokens.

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
    # reference runs on the host CPU: the FP32 model (about 160 GB) and then
    # the BF16 model (about 80 GB), one at a time.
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
