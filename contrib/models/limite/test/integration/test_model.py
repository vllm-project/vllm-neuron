# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Limite contrib model, served through vLLM on Neuron.

The test serves ``paradigma-inc/limite-1b-violetto`` with the implementation in
``contrib/models/limite/src/`` at TP 2 and LNC 1 on one trn2.48xlarge,
decodes 16 greedy tokens for each of 3 prompts, and compares the raw
per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Prompts and the sliding window
------------------------------
Two short prompts of one sentence each, and one long prompt of 1,408 to 1,472
tokens. The long prompt is built in this file from fixed text and cut with
the checkpoint's tokenizer (see ``_long_prompt``), so it is the same in every
run. The local layers see 1,025 keys (``k >= q - 1024``), so the long prompt
crosses the window: from position 1,025 on, the window removes keys of every
local layer, in prefill and in each decode step. The global (NoPE) layers
see the whole prompt. The short prompts do not reach the window.

Each case configures a 2,048-token model length. ``max_num_batched_tokens``
equals the model length, so each prompt prefills in one step
(``NF.flash_attention`` with the window on local layers), and segmented
prefill stays off. Longer prompts and longer contexts are not validated by
this test.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``, "How do I register a
custom model with vLLM?"). It loads the factory straight out of this folder,
through ``test/_local_src.py``.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. The test stops early when ``VLLM_WORKER_MULTIPROC_METHOD`` is set
to another method. If this folder is also installed
(``pip install -e contrib/models/limite``), its plugin entry point registers the
same implementation in every process.

Checkpoint and reference
------------------------
``LIMITE_CHECKPOINT_PATH`` points at a local copy of the checkpoint at the
pinned revision. Without it, the test downloads the pinned revision
(``HF_REVISION``) from the HuggingFace hub, about 2.1 GB. transformers has no
Limite model, so the checkpoint ships its own modeling code, and vLLM loads
its config with ``trust_remote_code=True``. The HF reference is that modeling
code, loaded by ``limite_test_utils.load_hf_reference`` (the ``model_loader``
of the golden helper) with a strict load of the checkpoint weights.

Running
-------
The engine runs at TP 2 and LNC 1 (``logical_nc_config`` 1), so it uses 2
logical NeuronCores, which are 2 physical NeuronCores, of one trn2.48xlarge:

    pytest contrib/models/limite/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits over all
151680 model ids (the tokenizer has 151667), and
``multi_prompt_logit_validation`` compares the three. The test asserts
``result.passed``, which is true when every prompt passes the two-way check
against the BF16 reference (no argmax divergence and every top-K error within
``TOL_MAP``), OR the aggregate sigma-ratio is at most 1.0, OR the aggregate
Bhattacharyya check passes. So ``TOL_MAP`` alone does not gate the test.
"""

import os

import pytest
import torch

from _local_src import src_package
from limite_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    HF_REVISION,
    MODEL_ID,
    PINNED_CONFIG,
    load_hf_reference,
    resolve_checkpoint,
)

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here. The long
# prompt is built by _long_prompt below.
PROMPTS = [
    "The Amazon rainforest is the largest tropical rainforest in the world, "
    "spanning across nine countries and containing approximately ten percent "
    "of all species on Earth.",
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# Model length of every case.
MAX_MODEL_LEN = 2048

# Token count of the long prompt, as the golden reference tokenizes it (the
# tokenizer adds no special token). ``_long_prompt`` aims at
# LONG_PROMPT_TARGET_TOKENS and the test checks the range. Every count in the
# range is past the 1,025-key window of the local layers.
LONG_PROMPT_MIN_TOKENS = 1408
LONG_PROMPT_MAX_TOKENS = 1472
LONG_PROMPT_TARGET_TOKENS = 1456

# The model scores 151680 ids. The tokenizer has 151667, and the ids above it
# are padding rows of the embedding and of the tied LM head.
MODEL_VOCAB_SIZE = PINNED_CONFIG["vocab_size"]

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

# Single-node TP. 10 Q heads and 2 KV heads: TP 2 gives 5 Q heads and 1 KV
# head on each rank.
TENSOR_PARALLEL_SIZE = DEVICE_TP

# The Logical NeuronCore degree. LNC 1 is the default of vLLM Neuron
# 0.32.0.1.3.0; it is set here so that an inherited NEURON_LOGICAL_NC_CONFIG
# does not change it. At LNC 1 a rank has 12 GiB of HBM, and TP 2 puts about
# 1.0 GB of BF16 weights on each rank.
LOGICAL_NC_CONFIG = 1

# Deterministic results across runs.
torch.manual_seed(42)

# -----------------------------------------------------------------------------
# Fixed text of the long prompt
# -----------------------------------------------------------------------------

# A weather station log, then a question about its first lines. The answer is
# more than 1,300 tokens before the question, outside the window of the local
# layers.
_LOG_HEADER = (
    "The log below has one line for each reading of a weather station. Each "
    "line gives the reading number, the sky, the wind and the temperature.\n\n"
)
_LOG_SKIES = ("clear", "cloudy", "rainy", "foggy", "snowy", "stormy", "hazy")
_LOG_WINDS = ("north", "east", "south", "west", "calm")
_LOG_LINES = 200
_LOG_QUESTION = (
    "\n\nQuestion: What were the sky and the wind at readings 2, 5, 9 and "
    "14?\nAnswer: At reading 2 the sky was"
)


def _log_text() -> str:
    lines = [
        f"Reading {i}: the sky was {_LOG_SKIES[(3 * i) % len(_LOG_SKIES)]}, the "
        f"wind was {_LOG_WINDS[(2 * i) % len(_LOG_WINDS)]} and the temperature "
        f"was {(7 * i) % 31} degrees.\n"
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
            f"workers inherit that. Unset the variable, or set it to 'fork'."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every model id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with one change.
    That helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    from the largest id it gets back. The Limite tokenizer has fewer ids than
    the 151680 rows of the LM head, so the rows would get different lengths.
    This function requests all ``vocab_size`` ids and builds each row with that
    length, so a row has the width of the HF reference.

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
            temperature=0, max_tokens=output_length, logprobs=vocab_size
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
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
    checkpoint = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for the
    # prompts. The checkpoint stores BF16 weights, so the same-dtype reference
    # is BF16.
    model_config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    model_config.torch_dtype = torch.bfloat16
    # The tokenizer config sits next to the remote config class of the
    # checkpoint, so it loads with trust_remote_code as vLLM loads it.
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = PROMPTS + [_long_prompt(tokenizer)]
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` keys the cache on the
    # pinned revision and on the reference loader of this folder.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"limite-rev-{HF_REVISION[:12]}-fp32-small-params",
        model_loader=load_hf_reference,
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
    # max_num_batched_tokens equals the model length, so a whole prompt is
    # prefilled in one step (src/factory.py refuses a split prefill without
    # segmented prefill). The bucket lists pin compilation to the one prefill
    # shape and the one decode batch of this case. logical_nc_config sets the
    # LNC degree of the engine and its workers. trust_remote_code loads the
    # config class of the checkpoint.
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
