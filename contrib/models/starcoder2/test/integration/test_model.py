# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the StarCoder2 contrib model, served through vLLM on Neuron.

The test serves ``bigcode/starcoder2-3b`` with the implementation in
``contrib/models/starcoder2/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM maps
``Starcoder2ForCausalLM`` to its Transformers backend, and the call replaces
that entry.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. The test fails early if ``VLLM_WORKER_MULTIPROC_METHOD`` selects
another start method. If this folder is also installed
(``pip install -e contrib/models/starcoder2``), its plugin entry point
registers the same implementation in every process.

Checkpoint
----------
Set ``STARCODER2_CHECKPOINT_PATH`` to a local copy of the checkpoint at the
pinned revision (``HF_REVISION``). Without it, the test downloads that
revision (about 12 GB, FP32) from the HuggingFace Hub. The reference and vLLM
load the same directory.

Running
-------
The engine runs at TP 4 on one trn2.48xlarge, at LNC 1 (4 logical NeuronCores,
which are 4 physical NeuronCores). The HF FP32 and BF16 references of the two
4k-token prompts run on the host CPU first:

    pytest contrib/models/starcoder2/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Context
-------
Each case serves a 4,096-token model length, which is the 4,096-token sliding
window of the checkpoint. The factory refuses a longer model length, because
the implementation does not apply the window. The two prompts are 4,032 to
4,080 tokens long, so with the 16 generated tokens the last position is close
to 4,096. The test builds them from fixed text and cuts them with the
checkpoint's tokenizer. ``max_num_batched_tokens`` equals the model length, so
each prompt is prefilled in one step (``NF.flash_attention``; segmented prefill
stays off), and decode reads the whole KV cache of the prompt.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence.
``create_offline_vllm_generate_fn`` wraps the vLLM ``LLM`` so that it returns
dense per-token logits, and ``multi_prompt_logit_validation`` compares the
three. The test asserts ``result.passed`` and then both ``PER_PROMPT_CHECKS``
for every prompt.
"""

import os

import pytest
import torch

from starcoder2_test_utils import (
    ARCHITECTURE,
    CHECKPOINT_ENV,
    HF_REVISION,
    MODEL_ID,
    TP_SIZE,
    src_package,
)

# The model length of both cases: the sliding window of the checkpoint, which
# is the largest model length that the factory accepts.
MAX_MODEL_LEN = 4096

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The prompts are cut to PROMPT_TOKENS tokens with the checkpoint's tokenizer.
# get_cached_reference_goldens tokenizes the cut text again, and that count
# must stay in [MIN_PROMPT_TOKENS, MAX_PROMPT_TOKENS]. MAX_PROMPT_TOKENS leaves
# room for the OUTPUT_LENGTH generated tokens.
PROMPT_TOKENS = 4064
MIN_PROMPT_TOKENS = 4032
MAX_PROMPT_TOKENS = MAX_MODEL_LEN - OUTPUT_LENGTH

# The bf16 dense-golden tolerance map of the contrib template. The argmax
# (divergence) lower bound stays strict at 1e-5 — a nonzero divergence is a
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

# TP 4 on one trn2.48xlarge node. 24 query heads and 2 KV heads give 6 query
# heads and 1 KV head per rank.
TENSOR_PARALLEL_SIZE = TP_SIZE

# LNC 1, the default of vLLM Neuron 0.32.0.1.3.0, set explicitly: on
# Kubernetes the Neuron device plugin sets NEURON_LOGICAL_NC_CONFIG, and vLLM
# Neuron keeps that value unless logical_nc_config is given. At LNC 1 a rank
# has 12 GiB of HBM, and the BF16 weights of one rank are about 1.6 GB.
LOGICAL_NC_CONFIG = 1

# Deterministic results across runs.
torch.manual_seed(42)

_DEPOTS = ("north", "river", "harbor", "valley", "summit", "forest", "canyon")
_ITEMS = (
    "pump",
    "valve",
    "boiler",
    "conveyor",
    "generator",
    "compressor",
    "filter",
    "turbine",
    "crane",
)
_VERDICTS = (
    "which is within the normal range",
    "so a follow-up check was planned",
    "and the part was replaced the same day",
    "which matched the previous reading",
    "so the unit was taken out of service",
    "and no action was needed",
)
_OPS = ("+", "-", "*")


def _maintenance_log(i: int) -> str:
    return (
        f"Entry {i + 1}: on day {(i * 37) % 365 + 1}, the {_DEPOTS[i % 7]} team "
        f"inspected the {_ITEMS[(i * 3) % 9]} in hall {(i * 5) % 11 + 1}. The "
        f"reading was {(i * 7919) % 900 + 100} units, {_VERDICTS[(i * 7) % 6]}.\n"
    )


def _python_function(i: int) -> str:
    factor = i % 7 + 2
    offset = (i * 3) % 10
    op = _OPS[i % 3]
    return (
        f"def transform_{i}(values, factor={factor}):\n"
        f'    """Apply step {i} of the pipeline to each value."""\n'
        f"    result = []\n"
        f"    for value in values:\n"
        f"        result.append(value * factor {op} {offset})\n"
        f"    return result\n\n\n"
    )


def _long_prompts(tokenizer) -> list[str]:
    """Return the two prompts: fixed text cut to PROMPT_TOKENS tokens.

    One prompt is prose and one is Python source. The text is the same on every
    run (no randomness). Cutting with the checkpoint's own tokenizer makes the
    token count independent of how many characters a token holds.
    """
    prompts = []
    for header, line in (
        (
            "Maintenance log of the water works, one entry per inspection.\n\n",
            _maintenance_log,
        ),
        (
            '"""Steps of a data pipeline, one function per step."""\n\n\n',
            _python_function,
        ),
    ):
        text = header + "".join(line(i) for i in range(600))
        ids = tokenizer(text)["input_ids"]
        assert len(ids) > PROMPT_TOKENS, f"The fixed text has only {len(ids)} tokens."
        prompts.append(tokenizer.decode(ids[:PROMPT_TOKENS]))
    return prompts


def _checkpoint() -> str:
    """Return the local checkpoint directory at the pinned revision."""
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes will inherit this registry.

    The registration of this test reaches the engine core and the workers only
    because they are forked from this process (see "Registering the model"
    above). Under ``spawn`` the architecture resolves to vLLM's Transformers
    backend in those processes, and the run fails inside a worker.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which only reaches the engine "
            "core and the workers when they are forked from it. Unset the "
            "variable (the default is fork), or install this folder with "
            "pip install -e contrib/models/starcoder2."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    The factory is registered as a class object, not as a ``"module:Class"``
    string: vLLM resolves a string registration by import, and a module that
    was loaded by file location cannot be imported by name.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


# The (batch_size, seq_len) pairs. Batch 1 and batch 4 run the same prompts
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

    _require_fork_start_method()
    _register_model()
    checkpoint = _checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for the
    # prompts. The checkpoint stores FP32 weights and the engine serves BF16,
    # so the same-dtype reference must be BF16.
    model_config = AutoConfig.from_pretrained(checkpoint)
    model_config.torch_dtype = torch.bfloat16
    model_config.dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    # The StarCoder2 tokenizer has no pad token, and the golden generator asks
    # for padding. Each prompt is a batch of one, so no pad token gets added.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = _long_prompts(tokenizer)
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
        golden_variant=f"starcoder2-rev-{HF_REVISION}",
    )

    # The goldens tokenize the prompt strings again. Check that count.
    prompt_lengths = [len(prompt[0]) for prompt in cached_goldens["input_ids"]]
    for length in prompt_lengths:
        assert MIN_PROMPT_TOKENS <= length <= MAX_PROMPT_TOKENS, (
            f"Prompt lengths {prompt_lengths} are not all in "
            f"[{MIN_PROMPT_TOKENS}, {MAX_PROMPT_TOKENS}]."
        )
    assert max(prompt_lengths) + OUTPUT_LENGTH <= seq_len
    print(f"Prompt lengths: {prompt_lengths}")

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
        n_prompts = len(result.per_prompt_results)
        for check in PER_PROMPT_CHECKS:
            value = result.aggregate_metrics.get(check)
            assert value == f"{n_prompts}/{n_prompts}", (
                f"{check} is {value} for parameters: {batch_size=}, {seq_len=}"
            )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
