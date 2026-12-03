# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the TeleChat2 contrib model, served through vLLM on Neuron.

The test serves ``chuhac/TeleChat2-35B`` (pinned revision) with the
implementation in ``contrib/models/telechat2/src/`` and compares the raw
per-token logits with a CPU golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Reference goldens
-----------------
The checkpoint's modeling code is remote code that cannot run as a CPU
reference as it is (it calls ``.cuda()`` and needs ``flash_attn``).
``test/telechat2_reference.py`` is an independent torch transcription of it,
with the ``model_loader`` signature that ``get_cached_reference_goldens``
expects; ``GOLDEN_VARIANT`` keeps its goldens apart from other cache entries.
``test/unit/test_reference.py`` checks the transcription against the remote
code on CPU. The config and the tokenizer are remote code too, so the engine
and the tokenizer run with ``trust_remote_code=True``.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``.

The engine-core and worker processes inherit the registration because the
offline ``LLM(...)`` path forks them. vLLM 0.32 lists ``TeleChatForCausalLM``
as an architecture it no longer supports, so a process that misses the
registration refuses the checkpoint. Under
``VLLM_WORKER_MULTIPROC_METHOD=spawn`` the test therefore fails early unless
this folder is installed with ``pip install -e contrib/models/telechat2``,
whose entry point registers the model in every process.

Running
-------
The configuration below needs 16 NeuronCores (TP 16 at LNC 1) on one
``trn2.48xlarge``, which has 128 logical NeuronCores at LNC 1:

    TELECHAT2_35B_CHECKPOINT_PATH=/path/to/TeleChat2-35B \\
    VLLM_NEURON_BACKEND=neuron_native \\
    pytest contrib/models/telechat2/test/integration/test_model.py \\
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Without ``TELECHAT2_35B_CHECKPOINT_PATH`` the test downloads the pinned
revision (about 71 GB of BF16 safetensors) from the Hugging Face Hub. The
reference runs the model on the host CPU, in FP32 and then in BF16, and needs
about 150 GB of host memory.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``multi_prompt_logit_validation``
compares the served logits with them. Its ``result.passed`` is true when every
prompt passes the two-way check against ``TOL_MAP``, or when the aggregate
sigma ratio is at most 1.0, or when the aggregate Bhattacharyya check passes.
"""

import os
from importlib.metadata import entry_points
from types import SimpleNamespace

import pytest
import torch

import telechat2_reference as ref
import telechat2_test_utils as U
from _local_src import src_package

# Prompts to validate. The reference logits come from these same prompts, so
# no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the template. The argmax (divergence)
# lower bound stays strict at 1e-5: a nonzero divergence is a real
# correctness bug and must not be widened to hide it. The per-K upper bounds
# bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Single node. TeleChat2-35B has 48 Q heads and 48 KV heads (MHA). TP 16
# gives 3 Q heads and 3 KV heads per rank. That is 16 logical NeuronCores at
# LNC 1.
TENSOR_PARALLEL_SIZE = 16
# vLLM Neuron 0.32 defaults to LNC 1. Set it explicitly, because a Neuron
# device plugin can preset NEURON_LOGICAL_NC_CONFIG to another degree.
LOGICAL_NC_CONFIG = 1

# The goldens come from the torch transcription, not from the HF classes.
GOLDEN_VARIANT = f"torch-reference-rev-{U.HF_REVISION[:7]}"

# Deterministic results across runs.
torch.manual_seed(42)


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(U.ARCHITECTURE, src_package().TeleChatForCausalLM)


def _require_registration_reaches_engine() -> None:
    """Fail unless vLLM's child processes see this folder's registration."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method == "fork":
        return
    installed = any(
        ep.name == "telechat2_neuron"
        for ep in entry_points(group="vllm.general_plugins")
    )
    if not installed:
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}: a spawned child does not "
            "inherit the in-process registration, and vLLM refuses "
            f"{U.ARCHITECTURE} without it. Use the fork start method, or install "
            "this folder with `pip install -e contrib/models/telechat2`."
        )


# The (batch_size, seq_len) pairs: batch 1 and batch 4 at a 2,048-token model
# length. Each pair compiles its own graphs. Each case runs the two prompts,
# replicated to the batch size.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 2048),
        (4, 2048),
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
        create_offline_vllm_generate_fn,
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_registration_reaches_engine()
    _register_model()

    checkpoint = U.get_checkpoint()

    # Compute (or load from cache) the reference logits for PROMPTS. The
    # reference reads config.json of the checkpoint itself, so it needs the
    # target dtype only. The checkpoint stores BF16 weights and the engine
    # serves BF16. ``model_id`` only builds the golden cache key;
    # ``model_checkpoint`` is what the reference loads from.
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    cached_goldens = get_cached_reference_goldens(
        model_id=U.MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=SimpleNamespace(torch_dtype=torch.bfloat16),
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=ref.load_reference,
    )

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
    # trust_remote_code: the config and the tokenizer are remote code.
    # generation_config="vllm" keeps the sampling defaults of the checkpoint's
    # generation_config.json (repetition_penalty 1.03, top_k 5, top_p 0.85)
    # out of the engine. max_num_batched_tokens equals max_model_len, so each
    # prompt prefills in one step.
    #
    # The two bucket lists pin compilation to the one shape this case uses.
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
        generation_config="vllm",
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
