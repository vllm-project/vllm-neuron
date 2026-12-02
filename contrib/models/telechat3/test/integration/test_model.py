# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the TeleChat3 contrib model, served through vLLM on Neuron.

The test serves ``Tele-AI/TeleChat3-36B-Thinking`` with the implementation in
``contrib/models/telechat3/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM maps
``TeleChat3ForCausalLM`` to its own Llama class; the registration replaces
that mapping with the Neuron implementation.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. A spawned child re-imports from scratch and does not see the
registration, so the test fails early when ``VLLM_WORKER_MULTIPROC_METHOD`` is
set to a method other than ``fork``.

Checkpoint
----------
``TELECHAT3_CHECKPOINT_PATH`` points at a local copy of the pinned revision
(``HF_REVISION``). Without it, the test downloads the pinned revision (about
73 GB) from the HuggingFace hub. The checkpoint ships its own config and
tokenizer code (``auto_map``), so the test loads both with
``trust_remote_code=True``.

HuggingFace reference
---------------------
The remote modeling code of the checkpoint does not import with the installed
transformers (5.17), so the reference is the transformers ``LlamaForCausalLM``
on the same weights, with the TeleChat3 YaRN rope parameters
(``model_loader=llama_reference_loader``), and its own golden cache key
(``golden_variant``). ``test/telechat3_test_utils.py`` explains why, and the
unit test ``test_rope_matches_remote_rule_and_hf`` checks on CPU that the
reference RoPE tables equal the checkpoint's ``telechat3-yarn`` rule.

Prompts and configuration
-------------------------
The test validates the two short prompts in ``PROMPTS``. TeleChat3 has no
sliding window, ALiBi or chunked attention; its YaRN RoPE changes the
frequencies at every position, so the short prompts exercise it. The engine
runs a 2048-token model length with 2048-token prefill steps, so each prompt
prefills in one step. Logit accuracy for longer prompts is not tested here.

Running
-------
The test runs TP 8 at LNC 2 on one trn2.48xlarge node: 8 of the 64 logical
NeuronCores of the instance at LNC 2 (16 physical NeuronCores). It sets
``logical_nc_config`` 2 itself (see ``LOGICAL_NC_CONFIG``):

    pytest contrib/models/telechat3/test/integration/test_model.py \\
        -v -s --timeout=14400

A first run computes the HuggingFace references on the host CPU and compiles
the 64-layer graphs. The test raises three vLLM and compiler timeouts as a
margin for that compile (see ``_COMPILE_TIMEOUTS``) unless they are already
set in the environment.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a same-dtype pass
teacher-forced along the FP32 greedy sequence. ``create_offline_vllm_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits (the tokenizer
and the model have the same 131072-id vocabulary), and
``multi_prompt_logit_validation`` compares the Neuron logits with both
references.

The test asserts ``result.passed``. It is true when every prompt passes the
two-way check against ``TOL_MAP``, or when the aggregate sigma ratio is at
most 1.0, or when the aggregate Bhattacharyya check passes.
"""

import os

import pytest
import torch

from _local_src import src_package
from telechat3_test_utils import (
    ARCHITECTURE,
    GOLDEN_VARIANT,
    HF_REVISION,
    MODEL_ID,
    llama_reference_loader,
    load_llama_reference_config,
    load_tokenizer,
    resolve_checkpoint,
)

# The HF revision that the README results are produced at. Set
# TELECHAT3_CHECKPOINT_PATH to a local copy of it to skip the download.
REVISION = HF_REVISION

# Prompts to validate. The HF reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Model length of both cases. Prefill runs in one step of up to this many
# tokens (``max_num_batched_tokens`` is the same), so segmented prefill is off.
MAX_MODEL_LEN = 2048

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map. The argmax (divergence) lower bound
# stays strict at 1e-5 — a nonzero divergence is a real correctness bug and
# must not be widened to hide it. The per-K upper bounds bound the allowed
# top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# 48 query heads and 8 KV heads: TP 8 gives each rank 6 query heads and one KV
# head (no KV replication). The serve example in README.md uses the same TP 8.
TENSOR_PARALLEL_SIZE = 8

# Logical NeuronCore degree. vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, where
# a rank has 12 GiB of HBM. The BF16 weights are about 73 GB, about 9.1 GB per
# rank at TP 8, which leaves little room for the KV cache. LNC 2 gives each
# rank 24 GiB of HBM. The serve example in README.md sets the same degree.
LOGICAL_NC_CONFIG = 2

# Engine-start, per-graph compile and model-execution timeouts, set high as a
# margin for the first compile of the 64-layer graphs. vLLM's defaults for the
# first and the third are 600 s and 300 s.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes inherit this registration.

    The registration of this test reaches the engine core and the workers only
    because they are forked from this process (see "Registering the model" in
    the module docstring).
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") or "fork"
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which reaches the engine "
            "core and the workers only when they are forked from it. Unset "
            "the variable (the default is fork), or install the folder with "
            "pip install -e contrib/models/telechat3."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


# Batch 1 and batch 4 at the 2048-token model length. Batch 4 runs four copies
# of each prompt and checks the batched decode graph. Each pair compiles its
# own graphs.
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
    checkpoint = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for
    # PROMPTS. The checkpoint stores BF16 weights, so the same-dtype reference
    # is BF16. The reference is the transformers Llama model with the
    # TeleChat3 YaRN rope parameters on the checkpoint weights (see the module
    # docstring). It runs on the host CPU: the FP32 model (about 145 GB) and
    # then the BF16 model (about 73 GB), one at a time, with SDPA attention.
    reference_config = load_llama_reference_config(checkpoint)
    tokenizer = load_tokenizer(checkpoint)
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` ties the cached goldens
    # to the Llama reference and to the pinned checkpoint revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=reference_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=llama_reference_loader,
    )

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
    # trust_remote_code=True lets vLLM load the checkpoint's config and
    # tokenizer code. The two bucket lists pin compilation to the one prefill
    # shape and the one decode batch this case uses. ``logical_nc_config`` is
    # a top-level key of additional_config, not a neuron_config key.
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
