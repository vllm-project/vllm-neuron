# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the DeepSeek-V4 contrib model, served through vLLM on Neuron.

The test serves ``deepseek-ai/DeepSeek-V4-Flash-0731`` with the implementation
in ``contrib/models/deepseek_v4/src/`` on one trn2.48xlarge node and compares
the raw per-token logits with a HuggingFace golden reference, as the template
in ``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``, "How do I register a
custom model with vLLM?"). It loads the factory straight out of this folder,
through ``test/_local_src.py``, and registers the class object.

The registration reaches vLLM's engine-core and worker processes by
inheritance: the offline ``LLM(...)`` path starts them with the ``fork`` start
method, so they inherit this process's ``ModelRegistry``. That is the default.
``_require_fork_start_method`` fails the test early under
``VLLM_WORKER_MULTIPROC_METHOD=spawn``. If this folder is also installed
(``pip install -e contrib/models/deepseek_v4``), its plugin entry point
registers the same implementation in every process.

Checkpoint
----------
``DEEPSEEK_V4_CHECKPOINT_DIR`` points at a local copy of the pinned revision.
Without it, the test downloads the pinned revision (about 167 GB) from the
Hugging Face Hub. The checkpoint stores FP8 and FP4 weights. The model
dequantizes them to BF16 when it loads them, so the engine gets
``hf_overrides={"quantization_config": {}}``: vLLM itself does not handle the
checkpoint quantization.

Prompts and model length
------------------------
The two short prompts, defined below, are neutral sentences of 6 and 24
tokens. The third prompt is a long one of 1,952 to 2,016 tokens, built by
``_long_prompt`` from fixed word lists. It crosses the 128-token sliding
window and 15 complete windows of the heavily compressed attention (ratio
128), which the short prompts do not reach. Both cases run at a
2,048-token model length, the longest this implementation accepts (see the
factory), with ``max_num_batched_tokens`` equal to it. Each case validates the
logits of the first 16 generated tokens of each prompt.

Running
-------
The configuration below uses all 64 logical NeuronCores of a trn2.48xlarge at
LNC 2 (128 physical NeuronCores):

    pytest contrib/models/deepseek_v4/test/integration/test_model.py \\
        -v -s --timeout=36000 > /tmp/test_output.txt 2>&1

A first run computes the HuggingFace references on the host CPU (the FP32
model needs about 1.1 TB of host memory, then the BF16 model about 570 GB, one
at a time) and compiles the 43-layer graphs, which can take longer than the
vLLM and compiler default timeouts. The test raises those timeouts (see
``_COMPILE_TIMEOUTS``) unless they are already set in the environment.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. The reference is the
``DeepseekV4ForCausalLM`` of transformers, loaded by
``deepseek_v4_test_utils.load_hf_reference`` (it dequantizes the checkpoint
itself and does not use the code under ``src/``). ``full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits, and
``multi_prompt_logit_validation`` compares the three. ``result.passed`` is true
when every prompt passes its two-way check against ``TOL_MAP``, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya check
passes. The test asserts ``result.passed`` and the two per-prompt checks of
``PER_PROMPT_CHECKS`` for every prompt: the largest L-inf and the largest L2
error of the Neuron logits against FP32 stay under 1.5 times the largest error
of the CPU BF16 reference against FP32 for the same prompt.
"""

import importlib.util
import os
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_deepseek_v4_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("deepseek_v4_test_utils")

# deepseek-ai/DeepSeek-V4-Flash-0731 at the pinned revision.
# DEEPSEEK_V4_CHECKPOINT_DIR overrides the download with a local copy of the
# same revision.
MODEL_ID = utils.MODEL_ID
HF_REVISION = utils.HF_REVISION

# The two short prompts. The long prompt is built by _long_prompt below. The
# HF reference logits are computed from these same prompts, so no expected
# text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
]

# The token range of the long prompt. MAX_LONG_PROMPT_TOKENS + OUTPUT_LENGTH
# stays 16 tokens under the 2,048-token model length.
MAX_LONG_PROMPT_TOKENS = 2016
MIN_LONG_PROMPT_TOKENS = 1952

# Model length of both cases: 4 * index_topk, the longest that the factory
# accepts.
MAX_MODEL_LEN = 2048

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the contrib template. The argmax
# (divergence) lower bound stays strict at 1e-5: a nonzero divergence is a
# real correctness bug and must not be widened to hide it. The per-K upper
# bounds bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Per-prompt checks of the three-way validation. Each one compares the
# largest error of one prompt against 1.5x the largest error of the CPU BF16
# reference for the same prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# One trn2.48xlarge node, single-node TP 64. 64 query heads and 1 shared KV
# head: TP 64 gives each rank 1 query head and the KV head (replicated on all
# ranks). Expert parallelism over the same 64 ranks gives each rank 4
# complete experts of the 256.
TENSOR_PARALLEL_SIZE = 64

# LNC 2: each rank is one logical NeuronCore of 2 physical NeuronCores with
# 24 GiB of HBM, so TP 64 uses all 64 logical NeuronCores (128 physical). A
# rank holds about 10.3 GiB of BF16 weights, which does not leave room for
# the KV cache and the graphs in the 12 GiB of a rank at LNC 1.
LOGICAL_NC_CONFIG = 2

# The first start compiles the 43-layer graphs, and vLLM's defaults (600 s
# for the engine start, 600 s for the compile of one graph, 300 s for one
# model execution, 3600 s for the barrier after the graph compile) can be
# too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "14400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "7200",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
    "VLLM_NEURON_BARRIER_TIMEOUT": "14400",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes will inherit this registry.

    The registration of this test reaches the engine core and the workers only
    because they are forked from this process (see the module docstring).
    Under ``spawn`` the architecture would resolve to vLLM's own class in
    those processes.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            "DeepseekV4ForCausalLM in the test process, which only reaches the "
            "engine core and the workers when they are forked from it. Unset "
            "the variable (the default is fork), or install this folder with "
            "pip install -e contrib/models/deepseek_v4."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        utils.ARCHITECTURE, getattr(_local_src.load(), utils.ARCHITECTURE)
    )


def _long_prompt(tokenizer) -> str:
    """Return the long prompt: a log of numbered weather-station readings.

    The readings come from fixed word lists in a fixed pseudo-random order, so
    the text is the same on every run. The prompt has the most readings that
    keep it at MAX_LONG_PROMPT_TOKENS tokens or fewer.
    """
    stations = ["North Ridge", "Lake Shore", "Pine Valley", "River Bend", "Old Mill"]
    skies = ["clear", "overcast", "light rain", "fog", "scattered clouds", "snow"]
    winds = ["calm", "a light breeze", "a steady wind", "strong gusts"]
    head = "The following is a log of readings from a network of weather stations.\n\n"
    tail = "\nQuestion: Which station reported the lowest temperature?\nAnswer:"
    readings, x = [], 2026
    for i in range(1, 400):
        values = []
        for _ in range(4):
            x = (x * 1103515245 + 12345) % 2**31
            values.append(x >> 16)
        readings.append(
            f"Reading {i}: {stations[values[0] % len(stations)]} reported "
            f"{values[1] % 31 - 5} degrees, {skies[values[2] % len(skies)]} and "
            f"{winds[values[3] % len(winds)]}."
        )

    def text(n: int) -> str:
        return head + "\n".join(readings[:n]) + tail

    def count(n: int) -> int:
        return len(tokenizer(text(n))["input_ids"])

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


# Batch 1 and batch 4 at the 2,048-token model length. Batch 4 runs four
# copies of each prompt and checks the batched decode graph. Each pair
# compiles its own graphs.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve DeepSeek-V4 through vLLM and validate its logits.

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
    # prompts. The checkpoint config gives BF16, the dtype that the engine
    # serves. The reference runs on the host CPU: the FP32 model and then the
    # BF16 model, one at a time. ``transformers_config`` gives the
    # transformers config class even after vLLM has registered its own.
    model_config = utils.transformers_config(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = PROMPTS + [_long_prompt(tokenizer)]
    assert MAX_LONG_PROMPT_TOKENS + OUTPUT_LENGTH <= seq_len
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` ties the cached goldens
    # to the pinned checkpoint revision and the reference loader.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        golden_variant=utils.GOLDEN_VARIANT,
        model_loader=utils.load_hf_reference,
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    for prompt_ids in prompts_input_ids:
        assert len(prompt_ids[0]) + OUTPUT_LENGTH <= seq_len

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
    # enable_expert_parallel=True places 4 complete experts on each of the 64
    # ranks. hf_overrides drops the checkpoint quantization config: the model
    # dequantizes the FP8 and FP4 weights itself. The two bucket lists pin
    # compilation to the one prefill shape (up to 2048 tokens in one step) and
    # the one decode batch of this case.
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
        hf_overrides={"quantization_config": {}},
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
        # The plugin's create_offline_vllm_generate_fn sizes each logits row
        # from tokenizer.vocab_size (128,000 base ids here). The model scores
        # config.vocab_size (129,280) ids, so the rows would not have the
        # width of the HF reference. full_vocab_generate_fn requests and packs
        # all 129,280 ids, and sets ignore_eos so that each prompt decodes
        # OUTPUT_LENGTH tokens, as the HF reference does.
        generate_fn = utils.full_vocab_generate_fn(
            llm, OUTPUT_LENGTH, model_config.vocab_size
        )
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
