# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Voxtral text decoder, served through vLLM on Neuron.

The test serves the text decoder of ``mistralai/Voxtral-Mini-3B-2507`` with the
implementation in ``contrib/models/voxtral/src/`` and compares the raw
per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does. The prompts
are text only: this folder does not implement the audio encoder.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``), replacing vLLM's own
``VoxtralForConditionalGeneration``. It loads the factory straight out of this
folder, through ``test/_local_src.py``.

The registration reaches vLLM's engine-core and worker processes by
inheritance: the offline ``LLM(...)`` path forks them, so they inherit this
process's ``sys.modules`` and the populated ``ModelRegistry``.
``_require_fork_start_method`` fails the test early when
``VLLM_WORKER_MULTIPROC_METHOD`` selects another start method.

Checkpoint and tokenizer
------------------------
The test reads ``VOXTRAL_CHECKPOINT_PATH`` (a local copy of the pinned
revision) when it is set. Otherwise it downloads the JSON files and the two
HuggingFace safetensors shards of ``MODEL_ID`` at ``REVISION`` (about 9 GB).
The engine reads the HF ``config.json`` (``config_format="hf"``) rather than
the Mistral ``params.json``, and the tokenizer ``tekken.json`` with
``tokenizer_mode="mistral"``.

Running
-------
The configuration below runs TP 8 at LNC 1 on one trn2.48xlarge node:

    pytest contrib/models/voxtral/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits
on text input: ``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a
BF16 pass teacher-forced along the FP32 greedy sequence.
``create_offline_vllm_generate_fn`` wraps the vLLM ``LLM`` so that it returns
dense per-token logits, and ``multi_prompt_logit_validation`` compares the
three. ``result.passed`` is true when every prompt passes the two-way check
against ``TOL_MAP``, or when an aggregate check passes.

The two prompts have 7 and 12 tokens (the BOS token included), so the longest
validated sequence is 28 tokens; logit accuracy at longer contexts is untested.
"""

import os

import pytest
import torch

from _local_src import src_package
from voxtral_test_utils import ARCHITECTURE, MODEL_ID, resolve_checkpoint
from voxtral_test_utils import HF_REVISION as REVISION
from voxtral_test_utils import TENSOR_PARALLEL_SIZE as _TP

# 32 Q heads and 8 KV heads. TP 8 gives each rank 4 Q heads and 1 KV head.
TENSOR_PARALLEL_SIZE = _TP

# LNC 1 is the default of vLLM Neuron 0.32. The test sets it explicitly,
# because the Kubernetes Neuron device plugin can set
# NEURON_LOGICAL_NC_CONFIG=2.
LOGICAL_NC_CONFIG = 1

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The model length of every case.
MAX_MODEL_LEN = 2048

# Prompts to validate (7 and 12 tokens). The HF reference logits come from
# these same prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# The BF16 dense-golden tolerance map. The argmax (divergence) lower bound
# stays strict at 1e-5: a nonzero divergence is a real correctness bug and
# must not be widened to hide it. The per-K upper bounds bound the allowed
# top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The first start compiles the 30-layer graphs, which takes longer than
# vLLM's defaults (600 s for the engine start, 600 s for the compile of one
# graph, 300 s for one model execution).
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes inherit this registration."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, and the registration reaches "
            "the engine core and the workers only when they are forked from "
            "it. Unset the variable (the default is fork)."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class, not a ``"module:Class"`` string: vLLM inspects a string
    entry by importing the module in a new subprocess, which cannot import a
    module loaded from a file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


# Batch 1 and batch 4 (through replicate_to_batch_size) at a 2048-token model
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
    """Serve the Voxtral text decoder through vLLM and validate its logits.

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
    for key, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(key, value)
    _register_model()
    model_path = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    model_config = AutoConfig.from_pretrained(model_path)
    assert model_config.dtype == torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when VOXTRAL_CHECKPOINT_PATH points at a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"rev-{REVISION[:12]}",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]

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
    # config_format and tokenizer_mode: see the module docstring.
    # max_num_batched_tokens equals seq_len, so each prompt prefills in one
    # step. The two bucket lists pin compilation to the one shape this case uses.
    llm = LLM(
        model=model_path,
        config_format="hf",
        tokenizer_mode="mistral",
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
