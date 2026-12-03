# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the OLMo-3 contrib model, served through vLLM on Neuron.

The test serves ``allenai/Olmo-3-7B-Instruct`` with the implementation in
``contrib/models/olmo3/src/`` at TP 8 and LNC 1 on one trn2.48xlarge and
compares the raw per-token logits with a HuggingFace golden reference, as the
template in ``contrib/models/template/test/integration/test_model.py`` does.

Prompts
-------
Two short prompts and one long prompt of 4,480 to 4,736 tokens, built in this
file from fixed text and cut with the checkpoint's tokenizer (see
``_long_prompt``). 24 of the 32 layers attend to a 4,096-token window, so the
long prompt crosses the window in prefill and in every decode step. Its
question asks about the first lines of the prompt, which only the 8
full-attention layers reach from the last positions. ``max_num_batched_tokens``
equals the 8,192-token model length, so each prompt prefills in one step.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
from this folder through ``test/_local_src.py``. vLLM maps
``Olmo3ForCausalLM`` to its Transformers backend; the registration replaces
that entry. vLLM's engine-core and worker processes inherit the registration
through the default ``fork`` start method, so the test stops early when
``VLLM_WORKER_MULTIPROC_METHOD`` names another method.

Running
-------
``OLMO3_CHECKPOINT_PATH`` points at a local copy of the pinned revision.
Without it, the test downloads ``HF_REVISION`` (about 15 GB) from the
HuggingFace Hub. The reference is the transformers ``Olmo3ForCausalLM``, run on
the host CPU in FP32 and in BF16. The engine uses 8 NeuronCores:

    pytest contrib/models/olmo3/test/integration/test_model.py \\
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

The engine compiles every graph at ``-O3`` (``optimization_level=3``), the
level this implementation is tested at. The first run compiles an
8,192-token prefill graph, so the test raises the vLLM and compiler timeouts
(``_COMPILE_TIMEOUTS``) unless they are already set.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``create_offline_vllm_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits, and
``multi_prompt_logit_validation`` compares the three. ``result.passed`` is true
when every prompt passes the two-way check (no argmax divergence and every
top-K error within ``TOL_MAP``), or the aggregate sigma-ratio is at most 1.0,
or the aggregate Bhattacharyya check passes.
"""

import os

import pytest
import torch

from _local_src import src_package
from olmo3_test_utils import ARCHITECTURE, CHECKPOINT_ENV, HF_REVISION, MODEL_ID

# The short prompts to validate. The HF reference logits are computed from
# these same prompts, so no expected text or logits are hard-coded here. The
# long prompt is built by _long_prompt below.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# Model length of every case.
MAX_MODEL_LEN = 8192

# Sliding window of the sliding_attention layers (config.json).
SLIDING_WINDOW = 4096

# Token count of the long prompt, as the golden reference tokenizes it.
# ``_long_prompt`` aims at LONG_PROMPT_TARGET_TOKENS and the test checks the
# range. Every count in the range is past the 4,096-token window.
LONG_PROMPT_MIN_TOKENS = 4480
LONG_PROMPT_MAX_TOKENS = 4736
LONG_PROMPT_TARGET_TOKENS = 4608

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

# Single-node TP 8. 32 Q heads and 32 KV heads: TP 8 gives 4 Q heads and 4 KV
# heads on each rank.
TENSOR_PARALLEL_SIZE = 8

# LNC 1, the default of vLLM Neuron 0.32.0.1.3.0: each rank is one physical
# NeuronCore with 12 GiB of HBM, and each rank holds about 1.8 GiB of BF16
# weights. Set here so that an inherited NEURON_LOGICAL_NC_CONFIG does not
# change it.
LOGICAL_NC_CONFIG = 1

# neuronx-cc -O3 for every graph, the level this implementation is tested at.
OPTIMIZATION_LEVEL = 3

# The KV cache block size of every case.
BLOCK_SIZE = 32

# The -O3 compile of the 8,192-token graphs needs more than the vLLM defaults.
# A value that is already set in the environment wins.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "7200",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)

# -----------------------------------------------------------------------------
# Fixed text of the long prompt
# -----------------------------------------------------------------------------

# A weather station log, then a question about its first entries. The answer
# is more than 4,000 tokens before the question, outside the window of the
# sliding-window layers.
_LOG_HEADER = (
    "The log below has one line for each day at a mountain weather station. "
    "Each line gives the day, the highest temperature, the rainfall and the "
    "direction of the wind.\n\n"
)
_WINDS = ("north", "north-east", "east", "south-east", "south", "west", "north-west")
_LOG_LINES = 700
_LOG_QUESTION = (
    "\n\nQuestion: What were the highest temperature and the wind direction on "
    "days 2, 3 and 5?\nAnswer: On day 2 the highest temperature was"
)


def _log_text() -> str:
    lines = [
        f"Day {i}: highest temperature {(7 * i) % 31 - 5} degrees, rainfall "
        f"{(11 * i) % 23} mm, wind from the {_WINDS[(3 * i) % len(_WINDS)]}.\n"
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
            f"install this folder with pip install -e contrib/models/olmo3."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    resolves a string registration by import, and a package that
    ``_local_src`` loaded by file location cannot be imported by name.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _checkpoint() -> str:
    """Return a local directory with the checkpoint at the pinned revision."""
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION)


# The (batch_size, seq_len) pairs. Batch 1 and batch 4 run the same 3 prompts
# (batch 4 runs four copies of each prompt). Each pair compiles its own graphs.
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

    from transformers import AutoConfig, AutoTokenizer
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
    checkpoint = _checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for the
    # prompts. The checkpoint stores BF16 weights and the engine serves BF16.
    # The checkpoint has no remote code; the transformers class loads it.
    model_config = AutoConfig.from_pretrained(checkpoint)
    model_config.torch_dtype = torch.bfloat16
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
        golden_variant=f"olmo3-rev-{HF_REVISION}",
    )

    # These token ids are what vLLM receives. The last prompt is the long one.
    prompt_lengths = [len(prompt[0]) for prompt in cached_goldens["input_ids"]]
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
    # ``optimization_level=3`` and ``block_size=32`` are model-specific (see the
    # module docstring). max_num_batched_tokens equals the model length, so a
    # whole prompt is prefilled in one step. The two bucket lists pin
    # compilation to the one prefill shape and the one decode batch that this
    # case uses.
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        optimization_level=OPTIMIZATION_LEVEL,
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=batch_size,
        block_size=BLOCK_SIZE,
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
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
