# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Mellum contrib model, served through vLLM on Neuron.

The test serves ``JetBrains/Mellum2.1-12B-A2.5B-Thinking`` with the
implementation in ``contrib/models/mellum/src/`` at TP 16 with expert
parallelism and LNC 2 on one trn2.48xlarge, decodes 16 greedy tokens for each
of 3 prompts, and compares the raw per-token logits with a HuggingFace golden
reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Prompts and the sliding window
------------------------------
Two short prompts of one sentence each, and one long prompt of 1,408 to 1,472
tokens. The long prompt is built in this file from fixed text and cut with
the checkpoint's tokenizer (see ``_long_prompt``), so it is the same in every
run. 21 of the 28 layers attend to a window of 1,024 tokens (a query at
position ``p`` sees the keys ``p - 1023`` to ``p``), so the long prompt
crosses the window: from position 1,024 on, the window removes keys of every
sliding layer, in prefill and in each decode step. The other 7 layers attend
to the whole prompt. The short prompts do not reach the window.

Each case configures a 2,048-token model length. ``max_num_batched_tokens``
equals the model length, so each prompt prefills in one step
(``NF.flash_attention`` with the window on the sliding layers), and segmented
prefill stays off. Longer prompts and longer contexts are not validated by
this test.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``, "How do I register a
custom model with vLLM?"). It loads the factory straight out of this folder,
through ``test/_local_src.py``. vLLM maps ``MellumForCausalLM`` to its
Transformers backend; the registration replaces that entry.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. The test stops early when ``VLLM_WORKER_MULTIPROC_METHOD`` is
set to another method. If this folder is also installed
(``pip install -e contrib/models/mellum``), its plugin entry point registers
the same implementation in every process.

Checkpoint and reference
------------------------
``MELLUM_CHECKPOINT_PATH`` points at a local copy of the checkpoint at the
pinned revision. Without it, the test downloads the pinned revision
(``HF_REVISION``, about 24 GB) from the HuggingFace hub. transformers ships
the Mellum model, so the reference is the transformers
``MellumForCausalLM``, with no remote code. It runs on the host CPU, once in
FP32 (about 49 GB of host memory) and once in BF16.

Running
-------
The engine runs at TP 16 and LNC 2 (``logical_nc_config`` 2), so it uses 16
logical NeuronCores, which are 32 physical NeuronCores, of one trn2.48xlarge:

    pytest contrib/models/mellum/test/integration/test_model.py \\
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits over all
98,304 model ids, and ``multi_prompt_logit_validation`` compares the three.
The test asserts ``result.passed``, which is true when every prompt passes the
two-way check against the BF16 reference (no argmax divergence and every
top-K error within ``TOL_MAP``), OR the aggregate sigma-ratio is at most 1.0,
OR the aggregate Bhattacharyya check passes. So ``TOL_MAP`` alone does not
gate the test.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_mellum_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("mellum_test_utils")

ARCHITECTURE = utils.ARCHITECTURE
# JetBrains/Mellum2.1-12B-A2.5B-Thinking at the pinned revision.
# MELLUM_CHECKPOINT_PATH overrides the download with a local copy of the same
# revision.
MODEL_ID = utils.MODEL_ID
HF_REVISION = utils.HF_REVISION

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here. The long
# prompt is built by _long_prompt below.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# Model length of every case.
MAX_MODEL_LEN = 2048

# Sliding window of the sliding_attention layers (config.json).
SLIDING_WINDOW = 1024

# Token count of the long prompt, as the golden reference tokenizes it.
# ``_long_prompt`` aims at LONG_PROMPT_TARGET_TOKENS and the test checks the
# range. Every count in the range is past the 1,024-token window.
LONG_PROMPT_MIN_TOKENS = 1408
LONG_PROMPT_MAX_TOKENS = 1472
LONG_PROMPT_TARGET_TOKENS = 1456

# The model scores 98,304 ids (config.vocab_size).
MODEL_VOCAB_SIZE = utils.PINNED_CONFIG["vocab_size"]

# The bf16 dense-golden tolerance map of the template. The argmax (divergence)
# lower bound stays strict at 1e-5 - a nonzero divergence is a real
# correctness bug and must not be widened to hide it. The per-K upper bounds
# bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Single-node TP 16. 32 Q heads and 4 KV heads: TP 16 gives 2 Q heads and 1 KV
# head on each rank (each KV head is replicated on 4 ranks). Expert
# parallelism over the same 16 ranks gives each rank 4 complete experts of
# the 64.
TENSOR_PARALLEL_SIZE = utils.DEVICE_TP

# The Logical NeuronCore degree. LNC 2: each rank is one logical NeuronCore of
# 2 physical NeuronCores with 24 GiB of HBM, so TP 16 uses 16 of the 64
# logical NeuronCores. The blockwise MoE prefill kernel (moe_cte
# shard_on_block) needs 2 physical NeuronCores; at LNC 1, the 0.32.0.1.3.0
# default, it runs its PyTorch fallback. The value is set here so that an
# inherited NEURON_LOGICAL_NC_CONFIG does not change it.
LOGICAL_NC_CONFIG = 2

# Deterministic results across runs.
torch.manual_seed(42)

# -----------------------------------------------------------------------------
# Fixed text of the long prompt
# -----------------------------------------------------------------------------

# A build log, then a question about its first lines. The answer is more than
# 1,300 tokens before the question, outside the window of the sliding layers.
_LOG_HEADER = (
    "The log below has one line for each job of a release build. Each line "
    "gives the job number, the target, the result and the duration.\n\n"
)
_LOG_TARGETS = ("parser", "lexer", "runtime", "compiler", "linker", "docs", "tests")
_LOG_RESULTS = ("passed", "failed", "skipped", "passed", "passed")
_LOG_LINES = 200
_LOG_QUESTION = (
    "\n\nQuestion: What were the target and the result of jobs 2, 5, 9 and "
    "14?\nAnswer: Job 2 built the"
)


def _log_text() -> str:
    lines = [
        f"Job {i}: target {_LOG_TARGETS[(3 * i) % len(_LOG_TARGETS)]}, result "
        f"{_LOG_RESULTS[(2 * i) % len(_LOG_RESULTS)]}, duration "
        f"{(7 * i) % 53 + 4} seconds.\n"
        for i in range(1, _LOG_LINES + 1)
    ]
    return _LOG_HEADER + "".join(lines)


def _num_prompt_tokens(tokenizer, prompt: str) -> int:
    """Token count of ``prompt``, tokenized as the golden reference does."""
    ids = tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)
    return ids["input_ids"].shape[1]


def _long_prompt(tokenizer) -> str:
    """Return the long prompt, cut to about LONG_PROMPT_TARGET_TOKENS tokens.

    The cut is at a token boundary, then back to the end of the last whole
    log line, so the kept text ends with a whole line before the question.
    """
    num_special = len(tokenizer("")["input_ids"])
    num_question = len(tokenizer(_LOG_QUESTION, add_special_tokens=False)["input_ids"])
    budget = LONG_PROMPT_TARGET_TOKENS - num_special - num_question
    body_ids = tokenizer(_log_text(), add_special_tokens=False)["input_ids"]
    assert len(body_ids) > budget, (
        f"The fixed text has {len(body_ids)} tokens, fewer than {budget}."
    )
    kept = tokenizer.decode(body_ids[:budget])
    prompt = kept[: kept.rfind("\n")].rstrip("\n") + _LOG_QUESTION
    n = _num_prompt_tokens(tokenizer, prompt)
    assert LONG_PROMPT_MIN_TOKENS <= n <= LONG_PROMPT_MAX_TOKENS, (
        f"The long prompt has {n} tokens, outside "
        f"[{LONG_PROMPT_MIN_TOKENS}, {LONG_PROMPT_MAX_TOKENS}]."
    )
    return prompt


def _require_fork_start_method() -> None:
    """Stop early unless vLLM starts its processes with ``fork``.

    The in-process registration reaches the engine core and the workers only
    by fork inheritance.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
    if method not in (None, "", "fork"):
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}: the test registers the "
            f"model in this process, and only a forked engine core and forked "
            f"workers inherit that. Unset the variable, set it to 'fork', or "
            f"install this folder with pip install -e contrib/models/mellum."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(_local_src.load(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every model id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.
    That helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    from that count and the largest id it gets back, so a row is narrower
    than the HF reference when the tokenizer has fewer base ids than
    ``config.vocab_size``. This function requests all ``vocab_size`` ids and
    builds each row with that length. It also sets ``ignore_eos``: the HF
    reference always decodes ``output_length`` tokens, so vLLM must not stop
    at an end token. ``multi_prompt_logit_validation`` and ``TOL_MAP`` do not
    change.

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
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.logprobs) == output_length, (
                f"vLLM returned {len(completion.logprobs)} logprob steps, "
                f"expected {output_length}."
            )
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
        # [num_prompts, steps, vocab] -> [steps, num_prompts, vocab]
        logits = torch.stack(batch_logits, dim=0).transpose(0, 1)
        return logits, torch.stack(batch_tokens, dim=0)

    return generate_fn


# The (batch_size, seq_len) pairs: batch 1 and batch 4 at a 2,048-token model
# length. Batch 4 runs each of the 3 prompts as four identical sequences. Each
# pair compiles its own graphs.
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
        batch_size: Number of sequences in one batch. Each prompt runs as
            ``batch_size`` identical sequences.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    _register_model()
    checkpoint = utils.resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for the
    # prompts. The checkpoint stores BF16 weights, so the same-dtype reference
    # is BF16.
    model_config = AutoConfig.from_pretrained(checkpoint)
    model_config.torch_dtype = torch.bfloat16
    assert model_config.vocab_size == MODEL_VOCAB_SIZE
    assert model_config.sliding_window == SLIDING_WINDOW
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = PROMPTS + [_long_prompt(tokenizer)]
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` keys the cache on the
    # pinned revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"mellum-rev-{HF_REVISION[:12]}",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    # These token ids are what vLLM receives. The last prompt is the long one.
    prompt_lengths = [len(prompt_ids[0]) for prompt_ids in prompts_input_ids]
    print(f"Prompt lengths: {prompt_lengths}")
    assert LONG_PROMPT_MIN_TOKENS <= prompt_lengths[-1] <= LONG_PROMPT_MAX_TOKENS, (
        f"The long prompt has {prompt_lengths[-1]} reference tokens, outside "
        f"[{LONG_PROMPT_MIN_TOKENS}, {LONG_PROMPT_MAX_TOKENS}]."
    )
    assert prompt_lengths[-1] > SLIDING_WINDOW
    assert max(prompt_lengths) + OUTPUT_LENGTH <= seq_len

    # Four of these arguments are required by logit validation, not optional
    # tuning. Do not remove them:
    #   * max_logprobs=-1 gathers the full vocabulary instead of a top-K slice.
    #   * logprobs_mode="raw_logits" returns raw logits. Without it vLLM returns
    #     normalized log-probabilities, which do not match the HF reference.
    #   * async_scheduling=False keeps logprobs available. The async path returns
    #     before it computes logprobs, so generate_fn gets no logits.
    #   * on_device_sampling_config={"all_greedy": True} makes sampling greedy
    #     and deterministic, so a rerun compares the same token sequence.
    #
    # enable_expert_parallel=True places 4 complete experts on each of the 16
    # ranks. max_num_batched_tokens equals the model length, so a whole prompt
    # is prefilled in one step (src/factory.py refuses a split prefill without
    # segmented prefill). The bucket lists pin compilation to the one prefill
    # shape and the one decode batch of this case. logical_nc_config sets the
    # LNC degree of the engine and its workers.
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        enable_expert_parallel=True,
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
        generate_fn = _full_vocab_generate_fn(llm, OUTPUT_LENGTH, MODEL_VOCAB_SIZE)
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
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
