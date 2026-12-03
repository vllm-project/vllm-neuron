# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Cohere Compass contrib model, served through vLLM on Neuron.

The test serves the text decoder of ``CohereLabs/North-Micro-Vision-Instruct``
with the implementation in ``contrib/models/cohere_compass/src/`` at TP 8 and
LNC 1 on one trn2.48xlarge and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Prompts
-------
Two short prompts and one long prompt of 4,480 to 4,736 tokens, built in this
file from fixed text and cut with the checkpoint's tokenizer (see
``_long_prompt``). 21 of the 28 layers attend to a 4,096-token window, so the
long prompt crosses the window in prefill and in every decode step. Its
question asks about the first lines of the prompt, which only the 7
full-attention layers reach from the last positions. ``max_num_batched_tokens``
equals the 8,192-token model length, so each prompt prefills in one step.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
from this folder through ``test/_local_src.py``, and the registration replaces
vLLM's own multimodal ``CohereCompassForConditionalGeneration``. vLLM's
engine-core and worker processes inherit the registration through the default
``fork`` start method, so the test stops early when
``VLLM_WORKER_MULTIPROC_METHOD`` names another method.

Running
-------
``COHERE_COMPASS_CHECKPOINT_PATH`` points at a local copy of the pinned
revision. Without it, the test downloads ``HF_REVISION`` (about 5 GB) from the
HuggingFace Hub. The reference is the transformers
``CohereCompassForConditionalGeneration`` with text input, run on the host CPU
in FP32 and in BF16. The engine uses 8 NeuronCores:

    pytest contrib/models/cohere_compass/test/integration/test_model.py \\
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

The first run compiles the model graphs, so the test raises the vLLM and
compiler timeouts (``_COMPILE_TIMEOUTS``) unless they are already set.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits over the
model's 262,144 ids, and ``multi_prompt_logit_validation`` compares the three.
``result.passed`` is true when every prompt passes the two-way check (no argmax
divergence and every top-K error within ``TOL_MAP``), or the aggregate
sigma-ratio is at most 1.0, or the aggregate Bhattacharyya check passes.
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
    name = "contrib_cohere_compass_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("cohere_compass_test_utils")

ARCHITECTURE = utils.ARCHITECTURE
# CohereLabs/North-Micro-Vision-Instruct at the pinned revision.
# COHERE_COMPASS_CHECKPOINT_PATH overrides the download with a local copy of
# the same revision.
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
MAX_MODEL_LEN = 8192

# Sliding window of the sliding_attention layers (config.json).
SLIDING_WINDOW = 4096

# The model scores 262,144 ids; the tokenizer has 255,000 base tokens.
VOCAB_SIZE = 262144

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

# Single-node TP 8. 16 Q heads and 8 KV heads: TP 8 gives 2 Q heads and 1 KV
# head on each rank.
TENSOR_PARALLEL_SIZE = utils.DEVICE_TP

# LNC 1, the default of vLLM Neuron 0.32.0.1.3.0: each rank is one physical
# NeuronCore with 12 GiB of HBM, and holds about 0.6 GB of BF16 weights. Set
# here so that an inherited NEURON_LOGICAL_NC_CONFIG does not change it.
LOGICAL_NC_CONFIG = 1

# The first run compiles the model graphs; these limits leave margin for that
# compile. A value that is already set in the environment wins.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)

# -----------------------------------------------------------------------------
# Fixed text of the long prompt
# -----------------------------------------------------------------------------

# A weather station log, then a question about its first readings. The answer
# is more than 4,000 tokens before the question, outside the window of the
# sliding layers.
_LOG_HEADER = (
    "The log below has one line for each reading of a network of weather "
    "stations. Each line gives the reading number, the station, the highest "
    "temperature of the day and the rainfall.\n\n"
)
_STATIONS = (
    "Hilltop",
    "Riverside",
    "Harbor",
    "Meadow",
    "Pinewood",
    "Lakeshore",
    "Valley",
    "Summit",
    "Orchard",
    "Prairie",
    "Canyon",
)
_LOG_LINES = 600
_LOG_QUESTION = (
    "\n\nQuestion: Which station and which high temperature belong to "
    "readings 2, 3 and 5?\nAnswer: Reading 2 was"
)


def _log_text() -> str:
    lines = [
        f"Reading {i}: station {_STATIONS[(7 * i) % len(_STATIONS)]} recorded a "
        f"high of {(11 * i) % 35 + 5} degrees and {(13 * i) % 40} mm of rain.\n"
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


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with one change.
    That helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    from the largest id it gets back. The tokenizer of this checkpoint has
    255,000 base tokens, and the model scores 262,144 ids, so each step would
    return a different top-k subset and the rows would get different lengths.
    This function requests all ``vocab_size`` ids and builds each row with that
    length, so a row has the same width as the HF reference.
    ``multi_prompt_logit_validation`` and ``TOL_MAP`` do not change.

    Args:
        llm: The running vLLM ``LLM``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (``text_config.vocab_size``).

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
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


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
            f"install this folder with pip install -e contrib/models/cohere_compass."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(_local_src.load(), ARCHITECTURE))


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

    from transformers import AutoTokenizer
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
    checkpoint = utils.resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for the
    # prompts. The checkpoint stores BF16 weights and the engine serves BF16.
    # reference_config also drops fusion_config, so that the FP32 and the BF16
    # reference loads can run in one process (see its docstring).
    model_config = utils.reference_config(checkpoint)
    assert model_config.text_config.sliding_window == SLIDING_WINDOW
    assert model_config.text_config.vocab_size == VOCAB_SIZE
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
        golden_variant=f"cohere_compass-text-rev-{HF_REVISION}",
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
    # max_num_batched_tokens equals the model length, so a whole prompt is
    # prefilled in one step. The two bucket lists pin compilation to the one
    # prefill shape and the one decode batch that this case uses.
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
        generate_fn = _full_vocab_generate_fn(llm, OUTPUT_LENGTH, VOCAB_SIZE)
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
