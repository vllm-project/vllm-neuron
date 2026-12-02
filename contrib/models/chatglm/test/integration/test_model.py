# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the ChatGLM contrib model, served through vLLM on Neuron.

The test serves ``zai-org/chatglm3-6b`` (pinned revision) with the
implementation in ``contrib/models/chatglm/src/`` and compares the raw
per-token logits with a CPU golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Reference goldens
-----------------
The checkpoint's modeling and tokenizer code are remote code
(``modeling_chatglm.py``, ``tokenization_chatglm.py``), which this test does
not run. ``test/chatglm_reference.py`` is an independent torch transcription
of the model, with the ``model_loader`` signature that
``get_cached_reference_goldens`` expects. ``GOLDEN_VARIANT`` keeps these
goldens apart from other cache entries. The prompts are tokenized with
sentencepiece and the ``[gMASK] sop`` prefix of the checkpoint's tokenizer
(``chatglm_test_utils.ChatGLMTokenizer``), and the engine gets token ids, so it
runs with ``skip_tokenizer_init=True``. vLLM reads ``config.json`` with its own
``ChatGLMConfig``, so the engine needs no remote code either.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``.

The registration reaches vLLM's engine-core and worker processes by
inheritance: the offline ``LLM(...)`` path starts those processes with the
``fork`` start method, so they inherit this process's ``sys.modules`` and the
populated ``ModelRegistry``. vLLM ships its own ChatGLM class for
``ChatGLMModel``, so a process that misses the registration does not report an
unknown architecture: it resolves vLLM's class and then fails on
``from_configs``. The test therefore fails early, with an explanation, under
``VLLM_WORKER_MULTIPROC_METHOD=spawn`` unless this folder is installed with
``pip install -e contrib/models/chatglm``, whose entry point registers the
model in every process.

Running
-------
The configuration below needs 8 NeuronCores (TP 8 at LNC 1) on one Trn2 node:

    pytest contrib/models/chatglm/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Set ``CHATGLM3_6B_CHECKPOINT_PATH`` to a local copy of the pinned revision to
avoid the Hub download.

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

import chatglm_test_utils as U
from _local_src import src_package
from chatglm_reference import load_chatglm_reference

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

# Single node. ChatGLM3-6B has 32 Q heads and 2 KV groups (multi-query
# groups). TP 8 gives 4 Q heads and 1 KV head per rank; each KV group is on 4
# ranks. That is 8 logical NeuronCores at LNC 1.
TENSOR_PARALLEL_SIZE = 8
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

    factory = src_package().ChatGLMForCausalLM
    for arch in U.ARCHITECTURES:
        ModelRegistry.register_model(arch, factory)


def _require_registration_reaches_engine() -> None:
    """Fail unless vLLM's child processes see this folder's registration."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method == "fork":
        return
    installed = any(
        ep.name == "chatglm_neuron" for ep in entry_points(group="vllm.general_plugins")
    )
    if not installed:
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}: a spawned child does not "
            "inherit the in-process registration and would resolve vLLM's own "
            "ChatGLM class. Use the fork start method, or install this folder "
            "with `pip install -e contrib/models/chatglm`."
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

    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_registration_reaches_engine()
    _register_model()

    checkpoint = U.get_checkpoint()
    vocab_size = U.get_config_dict()["padded_vocab_size"]

    # Compute (or load from cache) the reference logits. The reference reads
    # config.json of the checkpoint itself, so it needs the target dtype only.
    # The checkpoint stores FP16 weights and the engine computes in BF16, so
    # the same-dtype reference is BF16.
    tokenizer = U.ChatGLMTokenizer(os.path.join(checkpoint, "tokenizer.model"))
    model_config = SimpleNamespace(torch_dtype=torch.bfloat16)
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is
    # what the reference loads from.
    cached_goldens = get_cached_reference_goldens(
        model_id=U.MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=load_chatglm_reference,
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
    # max_num_batched_tokens equals max_model_len, so each prompt prefills in
    # one step (src/factory.py rejects a split prefill without segmented
    # prefill), and prefix caching stays off. skip_tokenizer_init: the prompts
    # are token ids (see the module docstring).
    #
    # The two bucket lists pin compilation to the one shape this case uses.
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        skip_tokenizer_init=True,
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
        generate_fn = U.full_vocab_generate_fn(llm, OUTPUT_LENGTH, vocab_size)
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
