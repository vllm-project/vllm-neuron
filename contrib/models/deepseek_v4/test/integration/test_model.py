# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the DeepSeek-V4 contrib model, served through vLLM on Neuron.

The test serves ``deepseek-ai/DeepSeek-V4-Flash-0731`` with the implementation
in ``src/`` at TP 64 with expert parallelism and LNC 2 on one trn2.48xlarge,
and compares the raw per-token logits with a HuggingFace golden reference, as
``contrib/models/template/test/integration/test_model.py`` does.

It registers the factory with ``ModelRegistry.register_model`` before it
builds the engine (option 1 in ``contrib/README.md``). The engine-core and
worker processes inherit that registration through the default ``fork`` start
method, so ``_require_fork_start_method`` fails early under any other method.

``DEEPSEEK_V4_CHECKPOINT_DIR`` points at a local copy of the pinned revision;
without it the test downloads that revision (about 167 GB). The model
dequantizes the FP8 and FP4 weights itself, so the engine gets
``hf_overrides={"quantization_config": {}}``.

Each case runs two short prompts (6 and 24 tokens) and a long one of 1,952 to
2,016 tokens, built by ``_long_prompt``, that crosses the 128-token sliding
window and 15 complete windows of the ratio-128 compressed attention. Both
cases run at a 2,048-token model length, the longest that the factory accepts,
and validate the first 16 generated tokens of each prompt.

``result.passed`` is true when every prompt passes its two-way check against
``TOL_MAP``, or when the aggregate sigma-ratio is at most 1.0, or when the
aggregate Bhattacharyya check passes. The test also asserts
``PER_PROMPT_CHECKS`` for every prompt.

A first run computes the references on the host CPU (about 1.1 TB of host
memory for the FP32 model, then about 570 GB for BF16) and compiles the
43-layer graphs; ``_COMPILE_TIMEOUTS`` raises the vLLM and compiler timeouts
unless they are already set. Run:

    pytest contrib/models/deepseek_v4/test/integration/test_model.py \\
        -v -s --timeout=36000 > /tmp/test_output.txt 2>&1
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

# deepseek-ai/DeepSeek-V4-Flash-0731 at the pinned revision (or the local copy
# in DEEPSEEK_V4_CHECKPOINT_DIR).
MODEL_ID = utils.MODEL_ID
HF_REVISION = utils.HF_REVISION

# The two short prompts; _long_prompt builds the third. The reference logits
# are computed from the same prompts, so nothing expected is hard-coded.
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

# The BF16 tolerance map of the contrib template. The argmax (divergence)
# bound stays at 1e-5; the per-K upper bounds limit the top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Per-prompt checks of the three-way validation: the largest L-inf and L2
# error of the Neuron logits against FP32 stay under 1.5x those of the CPU
# BF16 reference for the same prompt. Both cases pass on the aggregate
# sigma-ratio with prompts over the two-way bounds, so these are asserted too.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# Single-node TP 64. 64 query heads and 1 shared KV head: each rank gets 1
# query head and a replica of the KV head. Expert parallelism over the same
# 64 ranks gives each rank 4 complete experts of the 256.
TENSOR_PARALLEL_SIZE = 64

# LNC 2: TP 64 uses all 64 logical NeuronCores, 24 GiB of HBM each. A rank
# holds 10.26 GiB of BF16 weights, which leaves no room for the KV cache and
# the graphs in the 12 GiB of a logical NeuronCore at LNC 1.
LOGICAL_NC_CONFIG = 2

# The first start compiles the 43-layer graphs, which can outlast vLLM's
# defaults (600 s engine start, 600 s per graph compile, 300 s per model
# execution, 3600 s barrier).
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


# Batch 1 and batch 4 (four copies of each prompt) at the 2,048-token model
# length. Each pair compiles its own graphs.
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

    # The HuggingFace reference runs on the host CPU (FP32, then BF16, the
    # dtype that the engine serves). ``transformers_config`` returns the
    # transformers config class even after vLLM has registered its own.
    model_config = utils.transformers_config(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = PROMPTS + [_long_prompt(tokenizer)]
    assert MAX_LONG_PROMPT_TOKENS + OUTPUT_LENGTH <= seq_len
    # ``model_id`` only names the cache entry; ``golden_variant`` ties it to the
    # pinned revision and the reference loader.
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

    # Logit validation needs four of these arguments: max_logprobs=-1 (the
    # full vocabulary), logprobs_mode="raw_logits" (raw logits, not
    # log-probabilities), async_scheduling=False (the async path returns no
    # logprobs) and all_greedy on-device sampling (deterministic tokens). The
    # bucket lists compile only the one prefill shape and decode batch of this
    # case.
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
        # The plugin's create_offline_vllm_generate_fn sizes each row from
        # tokenizer.vocab_size (128,000); the model scores 129,280 ids.
        # full_vocab_generate_fn packs all of them and sets ignore_eos so that
        # each prompt decodes OUTPUT_LENGTH tokens, as the reference does.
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
