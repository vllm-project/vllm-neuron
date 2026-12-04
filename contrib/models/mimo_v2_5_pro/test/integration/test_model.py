# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the MiMo-V2 contrib model, served through vLLM on Neuron.

The test serves the text decoder of ``XiaomiMiMo/MiMo-V2.5`` with the
implementation in ``src/`` at TP 64 and LNC 2 on one trn2.48xlarge, and
compares the raw per-token logits with a HuggingFace golden reference, as
``contrib/models/template/test/integration/test_model.py`` does.

It registers the factory with ``ModelRegistry.register_model`` before it
builds the engine (option 1 in ``contrib/README.md``). The engine-core and
worker processes inherit that registration through the default ``fork`` start
method, so ``_require_fork_start_method`` fails early under any other method.

``MIMO_V2_5_CHECKPOINT_DIR`` points at a local copy of the pinned revision;
without it the test downloads the text weights of that revision (about
314 GB). The engine gets ``hf_overrides`` without the quantization, vision
and audio configs: the model dequantizes the FP8 weights itself, and without
a vision config vLLM keeps the ``MiMoV2ForCausalLM`` architecture.

The reference runs on the host CPU (``load_hf_reference`` in
``mimo_v2_test_utils.py``): the remote-code decoder layers of the checkpoint
with the exact checkpoint values, an FP32 pass and a BF16 pass. It needs
about 330 GB of host memory.

Each case runs two short prompts and one long prompt of 1,900 to 2,000
tokens, built by ``_long_prompt``, that crosses the 128-token sliding window
of the sliding-window layers many times. Both cases run at a 2,048-token
model length and validate the first 16 generated tokens of each prompt.

``result.passed`` is true when every prompt passes its two-way check against
``TOL_MAP``, or when the aggregate sigma-ratio is at most 1.0, or when the
aggregate Bhattacharyya check passes. The test also asserts the per-prompt
checks ``PER_PROMPT_CHECKS`` for every prompt: the largest L-inf and L2 errors
of the Neuron logits against FP32 are below 1.5x those of the CPU BF16
reference.

The first run computes the references on the host CPU and compiles the
48-layer graphs; ``_COMPILE_TIMEOUTS`` raises the vLLM and compiler timeouts
unless they are already set. Run:

    pytest contrib/models/mimo_v2_5_pro/test/integration/test_model.py \\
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
    name = "contrib_mimo_v2_5_pro_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("mimo_v2_test_utils")

# XiaomiMiMo/MiMo-V2.5 at the pinned revision (or the local copy in
# MIMO_V2_5_CHECKPOINT_DIR).
MODEL_ID = utils.MODEL_ID
HF_REVISION = utils.HF_REVISION

# The two short prompts; _long_prompt builds the third. The reference logits
# are computed from the same prompts, so nothing expected is hard-coded.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# The token range of the long prompt. MAX_LONG_PROMPT_TOKENS + OUTPUT_LENGTH
# stays under the 2,048-token model length.
MAX_LONG_PROMPT_TOKENS = 2000
MIN_LONG_PROMPT_TOKENS = 1900

# Model length of both cases.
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

# Per-prompt checks of ``multi_prompt_logit_validation``. Each compares the
# largest error of one prompt against 1.5x the largest error of the CPU BF16
# reference for the same prompt. ``result.passed`` also accepts an aggregate
# pass when a prompt misses ``TOL_MAP``; these checks still bound every prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# Single-node TP 64. Every layer has 64 query heads; the full-attention layers
# have 4 KV heads and the sliding-window layers 8. TP 64 gives each rank 1
# query head and a replica of one KV head (16 ranks share a full-attention KV
# head, 8 share a sliding-window KV head), and 4 complete experts of the 256.
TENSOR_PARALLEL_SIZE = 64

# LNC 2: TP 64 uses all 64 logical NeuronCores, 24 GiB of HBM each. A rank
# holds about 10 GB of BF16 weights, which leaves too little room for the KV
# cache and the graphs in the 12 GiB of a logical NeuronCore at LNC 1.
LOGICAL_NC_CONFIG = 2

# The first start compiles the 48-layer graphs, which can outlast vLLM's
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
            "MiMoV2ForCausalLM in the test process, which only reaches the "
            "engine core and the workers when they are forked from it. Unset "
            "the variable (the default is fork), or install this folder with "
            "pip install -e contrib/models/mimo_v2_5_pro."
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
    """Return the long prompt: a log of numbered tide-gauge readings.

    The readings come from fixed word lists in a fixed pseudo-random order, so
    the text is the same on every run. The prompt has the most readings that
    keep it at MAX_LONG_PROMPT_TOKENS tokens or fewer.
    """
    harbors = ["North Pier", "East Inlet", "Stone Quay", "Reed Bay", "Old Lock"]
    seas = ["calm water", "a choppy sea", "a long swell", "flat water", "rough water"]
    skies = ["clear skies", "haze", "low cloud", "light drizzle", "fog"]
    head = "The following is a log of readings from a network of tide gauges.\n\n"
    tail = "\nQuestion: Which gauge reported the highest water level?\nAnswer:"
    readings, x = [], 1789
    for i in range(1, 400):
        values = []
        for _ in range(4):
            x = (x * 1103515245 + 12345) % 2**31
            values.append(x >> 16)
        readings.append(
            f"Reading {i}: {harbors[values[0] % len(harbors)]} measured "
            f"{values[1] % 41 + 10} decimeters, with {seas[values[2] % len(seas)]} "
            f"and {skies[values[3] % len(skies)]}."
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
    """Serve the MiMo-V2 text decoder through vLLM and validate its logits.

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

    # The reference runs on the host CPU (FP32, then BF16, the dtype that the
    # engine serves).
    model_config = utils.transformers_config(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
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
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        hf_overrides=utils.HF_OVERRIDES,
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
        # tokenizer.vocab_size (151,643); the model scores 152,576 ids.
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
