# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Solar contrib model, served through vLLM on Neuron.

The test serves ``upstage/solar-pro-preview-instruct`` with the
implementation in ``contrib/models/solar/src/`` and compares the raw per-token
logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM has a class
of its own for ``SolarForCausalLM``; the registration replaces it with the
Neuron implementation.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. A spawned child re-imports from scratch and does not see the
registration, so the test fails early when ``VLLM_WORKER_MULTIPROC_METHOD`` is
set to a method other than ``fork``.

Checkpoint
----------
``SOLAR_CHECKPOINT_PATH`` points at a local copy of the pinned revision
(``HF_REVISION`` in ``test/solar_test_utils.py``). Without it, the test
downloads the pinned revision (about 44 GB) from the HuggingFace hub. The
checkpoint ships its own config code (``auto_map``), so the test loads it with
``trust_remote_code=True``.

HuggingFace reference
---------------------
The remote modeling code of the checkpoint does not run with the installed
transformers (5.17), so the reference is the transformers ``LlamaForCausalLM``
on the same weights with the Solar block skip connections added as forward
pre-hooks (``model_loader=solar_reference_loader``), with its own golden cache
key (``golden_variant``). ``test/solar_test_utils.py`` explains why, and the
unit test ``test_reference_matches_remote_code`` checks on CPU that this
reference gives the logits of the remote code.

Prompts and configuration
-------------------------
The test validates the two short prompts in ``PROMPTS``. Solar Pro has a
2047-token sliding window, and the factory refuses a model length above it, so
the window never masks a key and no prompt can cross it. The engine runs a
2040-token model length with 2040-token prefill steps, so each prompt prefills
in one step. Logit accuracy for longer prompts is not tested here.

Running
-------
The test runs TP 8 at LNC 1 on one trn2.48xlarge node: 8 of the 128 logical
NeuronCores of the instance at LNC 1 (8 physical NeuronCores). It sets
``logical_nc_config`` 1 itself (see ``LOGICAL_NC_CONFIG``):

    pytest contrib/models/solar/test/integration/test_model.py \\
        -v -s --timeout=14400

A first run computes the HuggingFace references on the host CPU and compiles
the 64-layer graphs. The test raises three vLLM and compiler timeouts as a
margin for that compile (see ``_COMPILE_TIMEOUTS``) unless they are already
set in the environment.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a same-dtype pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits over the whole
model vocabulary, and ``multi_prompt_logit_validation`` compares the Neuron
logits with both references.

The test asserts ``result.passed``. It is true when every prompt passes the
two-way check against ``TOL_MAP``, or when the aggregate sigma ratio is at
most 1.0, or when the aggregate Bhattacharyya check passes.
"""

import os

import pytest
import torch

from _local_src import src_package
from solar_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    GOLDEN_VARIANT,
    MODEL_ID,
    load_llama_reference_config,
    load_tokenizer,
    resolve_checkpoint,
    solar_reference_loader,
)

# Prompts to validate. The HF reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Model length of both cases: the largest multiple of the TP degree that is
# not above the 2047-token sliding window. Prefill runs in one step of up to
# this many tokens (``max_num_batched_tokens`` is the same), so segmented
# prefill is off.
MAX_MODEL_LEN = 2040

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

# 40 query heads and 10 KV heads. TP 8 cannot split 10 KV heads, so the model
# adds zero KV groups up to 64 query heads and 16 KV heads: TP 8 gives each
# rank 8 query heads and 2 KV heads, and ranks 5-7 hold only zero heads. The
# serve example in README.md uses the same TP 8.
TENSOR_PARALLEL_SIZE = DEVICE_TP

# Logical NeuronCore degree. vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, where
# a rank has 12 GiB of HBM. The BF16 weights with the zero KV groups are
# about 6.2 GB per rank at TP 8, which leaves room for the KV cache. The serve
# example in README.md sets the same degree.
LOGICAL_NC_CONFIG = 1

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
            "pip install -e contrib/models/solar."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with three
    changes. That helper requests ``tokenizer.vocab_size`` logprobs and sizes
    each row from the largest id it gets back. The Solar tokenizer reports a
    base vocabulary of 32,000 ids, and the model scores 32,128 ids (the base
    vocabulary and 128 added tokens), so each step would return a top-k
    subset and rows of different lengths. This function requests all
    ``vocab_size`` ids and builds each row with that length, the width of the
    HF reference. It sets ``detokenize=False``: the comparison reads only the
    token ids and the logits. It also sets ``ignore_eos``: the HF reference
    always decodes ``output_length`` tokens, so vLLM must not stop early at an
    end-of-sequence id. ``multi_prompt_logit_validation`` and ``TOL_MAP`` do
    not change.

    Args:
        llm: The running vLLM ``LLM``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (``config.vocab_size``).

    Returns:
        ``generate_fn(input_ids) -> (logits, sampled_token_ids)``. ``logits``
        has the shape ``[output_length, num_prompts, vocab_size]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in input_ids]
        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            ignore_eos=True,
            logprobs=vocab_size,
            detokenize=False,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.token_ids) == output_length, (
                f"vLLM generated {len(completion.token_ids)} tokens, expected "
                f"{output_length}."
            )
            assert completion.logprobs is not None, "vLLM returned no logprobs."
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                assert len(logprob_dict) == vocab_size, (
                    f"Step {step} returned {len(logprob_dict)} logprobs, expected "
                    f"all {vocab_size}. Check max_logprobs=-1."
                )
                row = torch.full((vocab_size,), -float("inf"))
                row[torch.tensor(list(logprob_dict.keys()))] = torch.tensor(
                    [lp.logprob for lp in logprob_dict.values()]
                )
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# Batch 1 and batch 4 at the 2040-token model length. Batch 4 runs four copies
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
    # is BF16. The reference is the transformers Llama model with the Solar
    # block skip connections on the checkpoint weights (see the module
    # docstring). It runs on the host CPU: the FP32 model (about 89 GB) and
    # then the BF16 model (about 44 GB), one at a time, with SDPA attention.
    reference_config = load_llama_reference_config(checkpoint)
    tokenizer = load_tokenizer(checkpoint)
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` ties the cached goldens
    # to the reference and to the pinned checkpoint revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=reference_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=solar_reference_loader,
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
    # trust_remote_code=True lets vLLM load the checkpoint's config code. The
    # two bucket lists pin compilation to the one prefill shape and the one
    # decode batch this case uses. ``logical_nc_config`` is a top-level key of
    # additional_config, not a neuron_config key.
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
        generate_fn = _full_vocab_generate_fn(
            llm, OUTPUT_LENGTH, reference_config.vocab_size
        )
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
