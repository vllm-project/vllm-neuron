# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the EXAONE 4.5 contrib model, served through vLLM on Neuron.

The test serves the text decoder of ``LGAI-EXAONE/EXAONE-4.5-33B`` with the
implementation in ``contrib/models/exaone4_5/src/`` at TP 8 and LNC 1 on one
trn2.48xlarge, decodes 16 greedy tokens for each of 3 prompts, and compares
the raw per-token logits with a HuggingFace golden reference, as the template
in ``contrib/models/template/test/integration/test_model.py`` does.

Prompts and the sliding window
------------------------------
Two short prompts of one sentence each, and one long prompt of 4,480 to 4,736
tokens. The long prompt is built in this file from fixed text and cut with the
checkpoint's tokenizer (see ``_long_prompt``), so it is the same in every run.
48 of the 64 layers attend to a window of 4,096 tokens (a query at position
``p`` sees the keys ``p - 4095`` to ``p``), so the long prompt crosses the
window: from position 4,096 on, the window removes keys of every sliding
layer, in prefill and in each decode step. In decode, the runner trims the
block table of each sliding layer to the window. The other 16 layers attend
to the whole prompt. The question at the end of the long prompt asks about its
first lines, which only those 16 layers reach from the last positions. The
short prompts do not reach the window.

Each case configures an 8,192-token model length. ``max_num_batched_tokens``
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
through ``test/_local_src.py``. vLLM maps ``Exaone4_5_ForConditionalGeneration``
to its own multimodal class; the registration replaces that entry with the
text decoder of this folder.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. The test stops early when ``VLLM_WORKER_MULTIPROC_METHOD`` is
set to another method. If this folder is also installed
(``pip install -e contrib/models/exaone4_5``), its plugin entry point
registers the same implementation in every process.

Checkpoint and reference
------------------------
``EXAONE4_5_CHECKPOINT_PATH`` points at a local copy of the checkpoint at the
pinned revision. Without it, the test downloads the pinned revision
(``HF_REVISION``, about 69 GB) from the HuggingFace Hub. transformers ships
the EXAONE 4.5 model, so the reference is the transformers
``Exaone4_5_ForConditionalGeneration`` with text input, with no remote code.
It runs on the host CPU, once in FP32 (about 140 GB of host memory) and once in
BF16.

Running
-------
The engine runs at TP 8 and LNC 1 (``logical_nc_config`` 1), so it uses 8 of
the 128 logical NeuronCores of one trn2.48xlarge, which are 8 physical
NeuronCores with 12 GiB of HBM each:

    pytest contrib/models/exaone4_5/test/integration/test_model.py \\
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

The first run computes the references on the host CPU and compiles the
graphs of a 64-layer model, which takes longer than the vLLM and compiler
default timeouts, so the test raises them (``_COMPILE_TIMEOUTS``) unless they
are already set.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``create_offline_vllm_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits, and
``multi_prompt_logit_validation`` compares the three. The test asserts
``result.passed``, which is true when every prompt passes the two-way check
against the BF16 reference (no argmax divergence and every top-K error within
``TOL_MAP``), OR the aggregate sigma-ratio is at most 1.0, OR the aggregate
Bhattacharyya check passes. So ``TOL_MAP`` alone does not gate the test.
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
    name = "contrib_exaone4_5_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("exaone4_5_test_utils")

ARCHITECTURE = utils.ARCHITECTURE
# LGAI-EXAONE/EXAONE-4.5-33B at the pinned revision. EXAONE4_5_CHECKPOINT_PATH
# overrides the download with a local copy of the same revision.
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

# Single-node TP 8. 40 Q heads and 8 KV heads: TP 8 gives 5 Q heads and 1 KV
# head on each rank.
TENSOR_PARALLEL_SIZE = utils.DEVICE_TP

# The Logical NeuronCore degree. LNC 1, the default of vLLM Neuron
# 0.32.0.1.3.0: each rank is one physical NeuronCore with 12 GiB of HBM, so
# TP 8 uses 8 of the 128 logical NeuronCores. The value is set here so that an
# inherited NEURON_LOGICAL_NC_CONFIG does not change it.
LOGICAL_NC_CONFIG = 1

# The BF16 text weights are 4.07 billion parameters (7.57 GiB) on each rank at
# TP 8. vLLM Neuron sizes the KV cache as min(HBM * gpu_memory_utilization -
# weights, 0.3 * HBM * gpu_memory_utilization). At its default of 0.92 the KV
# cache gets 3.31 GiB and leaves 1.1 GiB of the 12 GiB for the compiled
# graphs. At 0.80 the KV cache gets about 2.0 GiB (about 65,000 tokens at 32
# KiB per token on each rank), more than the 4 x 8,192 tokens of a case, and
# leaves about 2.4 GiB for the graphs.
GPU_MEMORY_UTILIZATION = 0.80

# The first run compiles a 64-layer model; these limits leave margin for that
# compile. A value that is already set in the environment wins.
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

# A seed library ledger, then a question about its first entries. The answer
# is more than 4,000 tokens before the question, outside the window of the
# sliding layers.
_LEDGER_HEADER = (
    "The ledger below has one line for each packet of seeds in a community "
    "seed library. Each line gives the packet number, the plant, the shelf "
    "and the year the seeds were collected.\n\n"
)
_PLANTS = (
    "tomato",
    "bean",
    "pumpkin",
    "lettuce",
    "pepper",
    "sunflower",
    "carrot",
    "onion",
    "basil",
    "pea",
    "radish",
)
_LEDGER_LINES = 600
_LEDGER_QUESTION = (
    "\n\nQuestion: Which plant and which shelf belong to packets 2, 3 and 5?"
    "\nAnswer: Packet 2 holds"
)


def _ledger_text() -> str:
    lines = [
        f"Packet {i}: {_PLANTS[(5 * i) % len(_PLANTS)]} seeds on shelf "
        f"{(7 * i) % 23 + 1}, collected in {1990 + (3 * i) % 34}.\n"
        for i in range(1, _LEDGER_LINES + 1)
    ]
    return _LEDGER_HEADER + "".join(lines)


def _num_prompt_tokens(tokenizer, prompt: str) -> int:
    """Token count of ``prompt``, tokenized as the golden reference does."""
    ids = tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)
    return ids["input_ids"].shape[1]


def _long_prompt(tokenizer) -> str:
    """Return the long prompt, cut to about LONG_PROMPT_TARGET_TOKENS tokens.

    The cut is at a token boundary, then back to the end of the last whole
    ledger line, so the kept text ends with a whole line before the question.
    """
    num_special = len(tokenizer("")["input_ids"])
    num_question = len(
        tokenizer(_LEDGER_QUESTION, add_special_tokens=False)["input_ids"]
    )
    budget = LONG_PROMPT_TARGET_TOKENS - num_special - num_question
    body_ids = tokenizer(_ledger_text(), add_special_tokens=False)["input_ids"]
    assert len(body_ids) > budget, (
        f"The fixed text has {len(body_ids)} tokens, fewer than {budget}."
    )
    kept = tokenizer.decode(body_ids[:budget])
    prompt = kept[: kept.rfind("\n")].rstrip("\n") + _LEDGER_QUESTION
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
            f"install this folder with pip install -e contrib/models/exaone4_5."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(_local_src.load(), ARCHITECTURE))


def _checkpoint() -> str:
    """Return a local directory with the checkpoint at the pinned revision."""
    return utils.resolve_checkpoint()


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
    model_config = AutoConfig.from_pretrained(checkpoint)
    model_config.torch_dtype = torch.bfloat16
    assert model_config.text_config.sliding_window == SLIDING_WINDOW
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
        golden_variant=f"exaone4_5-text-rev-{HF_REVISION}",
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
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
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
