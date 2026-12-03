# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Llama-3.1-Nemotron-Nano-VL contrib model on Neuron.

The test serves the text decoder of ``nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1``
with the implementation in ``contrib/models/nemotron_vl/src/`` and compares the
raw per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does. The input is
text only.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the config class (``src/hf_config.py``) with ``transformers.AutoConfig``
and the factory with ``ModelRegistry.register_model`` before it builds the
engine (option 1 in ``contrib/README.md``). It loads both from this folder
through ``test/_local_src.py``. vLLM ships its own class for the
``Llama_Nemotron_Nano_VL`` architecture, so the registration replaces that
entry. The offline ``LLM(...)`` path forks vLLM's engine-core and worker
processes, so they inherit the registrations. ``_require_fork_start_method``
fails the test early when ``VLLM_WORKER_MULTIPROC_METHOD`` selects another
start method.

Checkpoint
----------
``NEMOTRON_VL_CHECKPOINT`` points at a local copy of the pinned revision.
Otherwise the test downloads ``MODEL_ID`` at ``HF_REVISION`` of
``test/nemotron_vl_test_utils.py`` (the config, tokenizer and
``model.safetensors`` files, about 17.4 GB). The remote code of the checkpoint
is neither downloaded nor run.

Running
-------
The configuration below runs TP 8 on one trn2.48xlarge node at LNC 1, which
uses 8 logical (and 8 physical) NeuronCores:

    pytest contrib/models/nemotron_vl/test/integration/test_model.py \\
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits
with the transformers ``LlamaForCausalLM``, built from ``llm_config`` and
loaded with the ``language_model.`` tensors of the checkpoint
(``load_text_reference_model``): ``fp32_logits`` is the FP32 baseline, and
``dtype_logits`` is a BF16 pass teacher-forced along the FP32 greedy sequence.
``multi_prompt_logit_validation`` compares the three. The test asserts
``result.passed``.

The two prompts are 7 and 12 tokens long with the pinned tokenizer (with the
BOS token), so the longest validated sequence is 12 + 16 = 28 tokens under the
2,048-token ``max_model_len``; logit accuracy at longer contexts is untested.
The tokenizer has 128,000 base tokens and the model scores 128,512 ids, so
``_full_vocab_generate_fn`` requests the logits of every id.
"""

import os

import pytest
import torch

from nemotron_vl_test_utils import (
    ARCHITECTURE,
    HF_REVISION,
    MODEL_ID,
    TP_SIZE,
    load_text_reference_model,
    read_text_config,
    register_in_process,
    resolve_checkpoint,
)

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The model length of every case. The text config allows 131,072
# (max_position_embeddings); lengths above 2,048 are untested.
MAX_MODEL_LEN = 2048

# Prompts to validate (7 and 12 tokens). The HF reference logits come from
# these same prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# The BF16 dense-golden tolerance map of the template. The argmax (divergence)
# lower bound stays strict at 1e-5: a nonzero divergence is a real correctness
# bug and must not be widened to hide it. The per-K upper bounds bound the
# allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The single-node tensor-parallel size. 32 query heads and 8 KV heads give
# 4 query heads and 1 KV head per rank.
TENSOR_PARALLEL_SIZE = TP_SIZE

# The Logical NeuronCore degree. LNC 1 is the default; the test sets it so
# that an environment with NEURON_LOGICAL_NC_CONFIG=2 still runs at LNC 1.
LOGICAL_NC_CONFIG = 1

# The vocabulary size of the model (llm_config.vocab_size).
VOCAB_SIZE = 128512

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


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with one change.
    That helper requests ``tokenizer.vocab_size`` logprobs (128,000 here) and
    sizes each row from the largest id it gets back, so the rows can have
    different lengths when the model scores more ids (128,512) than the
    tokenizer has base tokens. This function requests all ``vocab_size`` ids
    and builds each row with that length, the width of the HF reference.

    Args:
        llm: The running vLLM ``LLM``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model.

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


# Batch 1 and batch 4 (through replicate_to_batch_size) at the 2,048-token
# model length. Each pair compiles its own graphs.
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

    from transformers import AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    register_in_process()
    checkpoint = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # The checkpoint stores BF16 weights, so the same-dtype reference is BF16.
    # model_config is the text config of the checkpoint; the loader builds the
    # transformers LlamaForCausalLM from it.
    model_config = read_text_config(checkpoint)
    assert model_config.vocab_size == VOCAB_SIZE
    assert model_config.dtype == torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # model_id only builds the golden cache key; model_checkpoint is what the
    # reference model loads from. golden_variant keys the cache on the pinned
    # revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"rev-{HF_REVISION[:12]}",
        model_loader=load_text_reference_model,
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
    # max_num_batched_tokens equals seq_len, so each prompt prefills in one
    # step. The two bucket lists pin compilation to the one shape this case
    # uses.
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
        generate_fn = _full_vocab_generate_fn(llm, OUTPUT_LENGTH, VOCAB_SIZE)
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
