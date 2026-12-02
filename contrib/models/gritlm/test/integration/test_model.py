# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the GritLM contrib model, served through vLLM on Neuron.

The test serves ``parasail-ai/GritLM-7B-vllm`` in text-generation mode with the
implementation in ``contrib/models/gritlm/src/`` and compares the raw
per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM 0.32.0 has no
``GritLM`` class of its own (its registry lists the architecture as supported
only up to vLLM 0.28.0), so without the registration vLLM refuses the
checkpoint.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. A spawned child re-imports from scratch and does not see the
registration, so the test fails early when ``VLLM_WORKER_MULTIPROC_METHOD`` is
set to a method other than ``fork``.

Checkpoint and reference
------------------------
The test pins the checkpoint revision ``HF_REVISION`` (40 hex characters,
in ``test/gritlm_test_utils.py``). ``GRITLM_CHECKPOINT_PATH`` points at a
local copy of that revision. Without it, the test downloads the pinned
revision (about 15 GB of safetensors) from the HuggingFace hub. The checkpoint's ``auto_map`` points at
remote modeling code written for transformers 4.37; the reference loads the
built-in transformers ``MistralForCausalLM`` instead (``model_loader``), which
reads the same weights. ``golden_variant`` ties the cached goldens to that
loader and the pinned revision.

Prompts and configuration
-------------------------
The test validates the two short prompts in ``PROMPTS``. Every GritLM-7B layer
has a 4096-token sliding window, and the factory refuses a ``max_model_len``
above it, so in every accepted configuration all positions are inside the
window and the attention is plain causal attention: there is no
position-dependent feature for a longer prompt to reach. The engine runs a
4096-token model length (the largest that the factory accepts) with
4096-token prefill steps, so each prompt prefills in one step. Logit accuracy
for longer prompts is not tested here.

Running
-------
The test runs TP 8 at LNC 1 on one trn2.48xlarge node: 8 of the 128 logical
NeuronCores of the instance at LNC 1 (8 physical NeuronCores). It sets
``logical_nc_config`` 1 itself (see ``LOGICAL_NC_CONFIG``):

    pytest contrib/models/gritlm/test/integration/test_model.py \\
        -v -s --timeout=7200

A first run computes the HuggingFace references on the host CPU and compiles
the graphs. The test raises three vLLM and compiler timeouts as a margin for
that (see ``_COMPILE_TIMEOUTS``) unless they are already set in the
environment.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a same-dtype pass
teacher-forced along the FP32 greedy sequence.
``create_offline_vllm_generate_fn`` wraps the vLLM ``LLM`` so that it returns
dense per-token logits, and ``multi_prompt_logit_validation`` compares the
Neuron logits with both references.

The test asserts ``result.passed``. It is true when every prompt passes the
two-way check against ``TOL_MAP``, or when the aggregate sigma ratio is at
most 1.0, or when the aggregate Bhattacharyya check passes. On vLLM Neuron
0.32.0.1.3.0 the second prompt is over the K5 and K50 bounds at one generated
token, so both cases pass on the aggregate sigma ratio. The test therefore
also asserts the per-prompt FP32 checks in ``PER_PROMPT_CHECKS`` for every
prompt: the largest Neuron error against the FP32 reference must stay below
1.5 times the largest CPU BF16 error, in L-inf and in L2.
"""

import os

import pytest
import torch

from _local_src import src_package
from gritlm_test_utils import (
    ARCHITECTURE,
    FACTORY_CLASS,
    GOLDEN_VARIANT,
    HF_REVISION,
    MODEL_ID,
    load_hf_mistral,
    resolve_checkpoint,
)

# Prompts to validate. The HF reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Model length of both cases: the 4096-token sliding window, the largest
# max_model_len that the factory accepts. Prefill runs in one step of up to
# this many tokens (``max_num_batched_tokens`` is the same), so segmented
# prefill is off.
MAX_MODEL_LEN = 4096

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

# Per-prompt checks of the three-way validation. Each one compares the
# largest error of one prompt against 1.5x the largest error of the CPU BF16
# reference for the same prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# 32 query heads and 8 KV heads: TP 8 gives each rank 4 query heads and one KV
# head (no KV replication). The serve example in README.md uses the same TP 8.
TENSOR_PARALLEL_SIZE = 8

# Logical NeuronCore degree, the vLLM Neuron 0.32.0.1.3.0 default. A rank has
# 12 GiB of HBM at LNC 1; the BF16 weights are about 14.5 GB, about 1.8 GB per
# rank at TP 8. Set explicitly because a Kubernetes device plugin can set
# another default. The serve example in README.md sets the same degree.
LOGICAL_NC_CONFIG = 1

# Engine-start, per-graph compile and model-execution timeouts, set high as a
# margin for the first compile. vLLM's defaults for the first and the third
# are 600 s and 300 s.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "1800",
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
            "pip install -e contrib/models/gritlm."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), FACTORY_CLASS))


# Batch 1 and batch 4 at the 4096-token model length. Batch 4 runs four copies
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
    # GRITLM_CHECKPOINT_PATH, or a download of the pinned HF_REVISION.
    checkpoint = resolve_checkpoint()
    print(f"Checkpoint: {checkpoint} ({MODEL_ID} at revision {HF_REVISION})")

    # Compute (or load from cache) the HuggingFace reference logits for
    # PROMPTS. The checkpoint stores BF16 weights, so the same-dtype reference
    # is BF16. ``AutoConfig`` reads the checkpoint's config.json into the
    # transformers MistralConfig (``model_type`` is ``mistral``). The reference
    # runs on the host CPU: the FP32 model (about 29 GB) and then the BF16
    # model, one at a time, with SDPA attention.
    model_config = AutoConfig.from_pretrained(checkpoint)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` ties the cached goldens
    # to the built-in Mistral reference and to the pinned checkpoint revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=load_hf_mistral,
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
    # The two bucket lists pin compilation to the one prefill shape and the one
    # decode batch this case uses. ``logical_nc_config`` is a top-level key of
    # additional_config, not a neuron_config key.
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
