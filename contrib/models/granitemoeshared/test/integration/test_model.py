# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the GraniteMoeShared contrib model, served through vLLM on Neuron.

The test serves ``ibm-research/moe-7b-1b-active-shared-experts`` with the
implementation in ``contrib/models/granitemoeshared/src/`` at TP 4 and LNC 2
on one trn2.48xlarge, decodes 16 greedy tokens for each of 2 short prompts,
and compares the raw per-token logits with a HuggingFace golden reference, as
the template in ``contrib/models/template/test/integration/test_model.py``
does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
loads the factory from this folder through ``test/_local_src.py`` and
registers it with ``ModelRegistry.register_model`` before it builds the engine
(option 1 in ``contrib/README.md``), replacing vLLM's own
``GraniteMoeSharedForCausalLM``. The engine-core and worker processes inherit
the registration because the offline ``LLM(...)`` path forks them from this
process; ``_require_fork_start_method`` fails the test early under another
start method. With ``pip install -e contrib/models/granitemoeshared`` the
plugin entry point registers the architecture in every process instead.

Running
-------
The test needs 4 logical NeuronCores at LNC 2 (8 physical cores) on one
trn2.48xlarge node. The compile of the 40 MoE layers can take longer than
vLLM's default engine start and graph compile timeouts (600 seconds each):

    NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \\
    NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \\
    GRANITEMOESHARED_CHECKPOINT_DIR=/path/to/moe-7b-1b-active-shared-experts \\
    pytest contrib/models/granitemoeshared/test/integration/test_model.py \\
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Without ``GRANITEMOESHARED_CHECKPOINT_DIR`` the test downloads the pinned
revision (about 25.5 GB of FP32 weights) from the Hugging Face Hub. The HF
reference runs the 7B model on the host CPU, in FP32 and in BF16.

Logit validation
----------------
Each case configures a 2048-token model length with ``max_num_batched_tokens``
equal to it, so every prompt prefills in one step. Longer prompts and longer
contexts are not validated by this test.

``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
returns the vLLM logits of all 50257 vocabulary ids at each step, and
``multi_prompt_logit_validation`` compares them three ways. ``result.passed``
is true when every prompt passes the two-way check against the BF16 reference
(no argmax divergence and every top-K error within ``TOL_MAP``), or the
aggregate sigma-ratio is at most 1.0, or the aggregate Bhattacharyya check
passes.
"""

import os

import pytest
import torch

from _local_src import src_package
from granitemoeshared_test_utils import (
    ARCHITECTURE,
    HF_REVISION,
    MODEL_ID,
    resolve_checkpoint,
)

# 12 Q heads and 4 KV heads give 3 Q heads and one KV head on each rank.
TENSOR_PARALLEL_SIZE = 4

# vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, where the BF16 MoE kernels
# (moe_cte in prefill, moe_block_tkg in decode) take their PyTorch fallbacks,
# because they need 2 physical cores for each logical core.
LOGICAL_NC_CONFIG = 2

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the template. The argmax (divergence)
# lower bound stays strict at 1e-5 — a nonzero divergence is a real
# correctness bug and must not be widened to hide it. The per-K upper bounds
# bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Deterministic results across runs.
torch.manual_seed(42)


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with one change.
    That helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    from the largest id it gets back. This tokenizer has 49152 tokens and the
    model scores 50257 ids, so each step would return a different top-49152
    subset and rows of different lengths. This function requests all
    ``vocab_size`` ids, so every row has the width of the HF reference.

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
            temperature=0, max_tokens=output_length, logprobs=vocab_size
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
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


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes will inherit this registry.

    The registration of this test reaches the engine core and the workers only
    because they are forked from this process (see "Registering the model"
    above). Under ``spawn`` the architecture is absent in those processes.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which reaches the engine "
            "core and the workers only when they are forked from it. Unset "
            "the variable (the default is fork), or install the folder with "
            "pip install -e contrib/models/granitemoeshared."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


# Batch 1 and batch 4 (each prompt as four identical sequences) at a
# 2048-token model length. Each pair compiles its own graphs.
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

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    _register_model()
    checkpoint = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for
    # PROMPTS. The checkpoint stores FP32 weights and the engine serves BF16,
    # so the same-dtype reference must be BF16. The built-in transformers
    # GraniteMoeShared class loads the checkpoint.
    model_config = AutoConfig.from_pretrained(checkpoint)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` keys the cache on the
    # pinned revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"rev-{HF_REVISION}",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    for index, prompt_ids in enumerate(prompts_input_ids):
        print(f"Prompt {index + 1}: {len(prompt_ids[0])} tokens")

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
    # ``dtype="bfloat16"`` is model-specific: the checkpoint stores FP32
    # weights, and the weight load casts each tensor to the served BF16 dtype.
    #
    # The two bucket lists pin compilation to the one shape this case uses.
    # ``logical_nc_config`` is a top-level key of ``additional_config`` and
    # sets the LNC degree of the engine and its workers.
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
        generate_fn = _full_vocab_generate_fn(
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
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
