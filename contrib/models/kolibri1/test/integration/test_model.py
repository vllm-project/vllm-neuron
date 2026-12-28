# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Kolibri 1 contrib model, served through vLLM on Neuron.

The test serves ``Aleph-Alpha/Kolibri-1`` with the implementation in
``contrib/models/kolibri1/src/`` at TP 16 with expert parallelism (EP 16) and
LNC 2 on one trn2.48xlarge, and compares the raw per-token logits with an
independent CPU reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Prompts
-------
Two short prompts and one long prompt of 960 to 1,088 tokens, built in this
file from fixed text and cut with the checkpoint's tokenizer (see
``_long_prompt``). 40 of the 50 layers attend to a 513-token window, so the
long prompt crosses the window in prefill and in every decode step. Its
question asks about the first lines of the prompt, which only the 10
full-attention layers reach from the last positions. ``max_num_batched_tokens``
equals the 2,048-token model length, so each prompt prefills in one step.

Reference goldens
-----------------
The transformers 5.17 of the image has no Kolibri 1 class, and the
checkpoint has no remote code. ``test/reference_model.py`` is an independent
torch transcription of the Hugging Face modeling code that reads the block FP8
checkpoint itself, and it has the ``model_loader`` signature that
``get_cached_reference_goldens`` expects. ``golden_variant`` namespaces the
golden cache, so these goldens never collide with transformers-derived ones.
The FP32 pass holds about 10 GB of dense weights in host memory and reads the
selected experts from the checkpoint files in each step.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test does
what the plugin's ``register()`` does in this process (option 1 in
``contrib/README.md``): it registers the Hugging Face config class of
``model_type`` ``kolibri1`` with ``AutoConfig`` and the factory with
``ModelRegistry.register_model``. vLLM's engine-core and worker processes
inherit the registration through the default ``fork`` start method, so the
test stops early when ``VLLM_WORKER_MULTIPROC_METHOD`` names another method.

Running
-------
``KOLIBRI1_CHECKPOINT_DIR`` points at a local copy of the pinned revision.
Without it, the test downloads ``HF_REVISION`` (about 79 GB) from the
HuggingFace Hub. The engine uses 16 of the 64 logical NeuronCores at LNC 2:

    pytest contrib/models/kolibri1/test/integration/test_model.py \\
        -v -s --timeout=21600 > /tmp/test_output.txt 2>&1

The first run compiles the 50-layer prefill and decode graphs, so the test
raises the vLLM and compiler timeouts (``_COMPILE_TIMEOUTS``) unless they are
already set.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``create_offline_vllm_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits, and
``multi_prompt_logit_validation`` compares the three. ``result.passed`` is true
when every prompt passes the two-way check (no argmax divergence and every
top-K error within ``TOL_MAP``), or the aggregate sigma-ratio is at most 1.0,
or the aggregate Bhattacharyya check passes.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` by file location."""
    name = "contrib_kolibri1_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("kolibri1_test_utils")
load_kolibri1_reference = _local_src.helper("reference_model").load_kolibri1_reference

ARCHITECTURE = utils.ARCHITECTURE
MODEL_ID = utils.MODEL_ID
# Aleph-Alpha/Kolibri-1 at this revision. KOLIBRI1_CHECKPOINT_DIR overrides
# the download with a local snapshot.
HF_REVISION = utils.HF_REVISION
CHECKPOINT_ENV = utils.CHECKPOINT_ENV

# The short prompts to validate. The reference logits are computed from these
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
SLIDING_WINDOW = 513

# Token count of the long prompt, as the golden reference tokenizes it.
# ``_long_prompt`` aims at LONG_PROMPT_TARGET_TOKENS and the test checks the
# range. Every count in the range is past the 513-token window.
LONG_PROMPT_MIN_TOKENS = 960
LONG_PROMPT_MAX_TOKENS = 1088
LONG_PROMPT_TARGET_TOKENS = 1024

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

# Single-node TP 16 with EP 16. 48 Q heads and 4 KV heads: TP 16 gives 3 Q
# heads and 1 KV head per rank (4 ranks share each KV head). EP over the 16
# TP ranks gives 24 of the 384 routed experts to each rank.
TENSOR_PARALLEL_SIZE = 16

# LNC 2: each rank is one logical NeuronCore with 24 GiB of HBM. Each rank
# holds about 10 GiB of BF16 weights (9.4 GiB of them routed experts), which
# leaves too little of the 12 GiB of a rank at LNC 1. Set here so that an
# inherited NEURON_LOGICAL_NC_CONFIG does not change it.
LOGICAL_NC_CONFIG = 2

# The model converts the block FP8 checkpoint weights to BF16 when it loads
# them. Clearing quantization_config stops vLLM from setting up FP8
# quantization, which the Neuron platform rejects.
HF_OVERRIDES = {"quantization_config": {}}

# The 50-layer compile needs more than the vLLM defaults. A value that is
# already set in the environment wins.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "7200",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "1800",
}

# Deterministic results across runs.
torch.manual_seed(42)

# -----------------------------------------------------------------------------
# Fixed text of the long prompt
# -----------------------------------------------------------------------------

# A weather station log, then a question about its first entries. The answer
# is more than 513 tokens before the question, outside the window of the
# sliding-window layers.
_LOG_HEADER = (
    "The log below has one line for each day at a mountain weather station. "
    "Each line gives the day, the highest temperature, the rainfall and the "
    "direction of the wind.\n\n"
)
_WINDS = ("north", "north-east", "east", "south-east", "south", "west", "north-west")
_LOG_LINES = 200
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
            f"install this folder with pip install -e contrib/models/kolibri1."
        )


def _register_model() -> None:
    """Register the config class and the factory from ``src/`` with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    resolves a string registration by import, and a package that
    ``_local_src`` loaded by file location cannot be imported by name.
    """
    from vllm import ModelRegistry

    _local_src.src_module("hf_config").register_hf_config()
    ModelRegistry.register_model(
        ARCHITECTURE, getattr(_local_src.src_package(), ARCHITECTURE)
    )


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

    # The checkpoint stores block FP8 weights and declares bfloat16; the
    # engine serves BF16. The reference reads config.json itself.
    model_config = AutoConfig.from_pretrained(checkpoint)
    model_config.torch_dtype = torch.bfloat16
    assert model_config.sliding_window == SLIDING_WINDOW
    assert model_config.fp8_weight_block_size == [128, 128]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = PROMPTS + [_long_prompt(tokenizer)]
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` keys the cache on the
    # reference and the pinned revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"kolibri1-torch-reference-rev-{HF_REVISION}",
        model_loader=load_kolibri1_reference,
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
    #     normalized log-probabilities, which do not match the reference.
    #   * async_scheduling=False keeps logprobs available. The async path returns
    #     before it computes logprobs, so generate_fn gets no logits.
    #   * on_device_sampling_config={"all_greedy": True} makes sampling greedy
    #     and deterministic, so a rerun compares the same token sequence.
    #
    # ``enable_expert_parallel``, ``hf_overrides`` and ``logical_nc_config``
    # are model-specific (see the constants above). max_num_batched_tokens
    # equals the model length, so a whole prompt is prefilled in one step. The
    # two bucket lists pin compilation to the one prefill shape and the one
    # decode batch that this case uses.
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        enable_expert_parallel=True,
        dtype="bfloat16",
        hf_overrides=HF_OVERRIDES,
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
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
