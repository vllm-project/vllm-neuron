# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the StableLM contrib model, served through vLLM on Neuron.

The test serves ``stabilityai/stablelm-3b-4e1t`` with the implementation in
``contrib/models/stablelm/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM ships its own
``StableLmForCausalLM``, and the call replaces that entry.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. The test fails early if ``VLLM_WORKER_MULTIPROC_METHOD`` selects
another start method. If this folder is also installed
(``pip install -e contrib/models/stablelm``), its plugin entry point registers
the same implementation in every process.

Checkpoint
----------
Set ``STABLELM_CHECKPOINT_PATH`` to a local copy of the checkpoint at the
pinned revision (``HF_REVISION``). Without it, the test downloads that
revision (about 5.6 GB, BF16) from the HuggingFace Hub. The reference and vLLM
load the same directory.

Running
-------
The engine runs at TP 1 on one trn2.48xlarge, at LNC 1 (1 logical NeuronCore,
which is 1 physical NeuronCore). The HF FP32 and BF16 references of the two
prompts run on the host CPU first:

    pytest contrib/models/stablelm/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Context
-------
Each case configures a 2,048-token model length. The two prompts are 29 and
24 tokens long with the checkpoint's tokenizer, so with the 16 generated
tokens the test reaches position 44 at most. StableLM has no
position-dependent feature other than RoPE (no sliding window, no ALiBi, no
chunked attention), so the test uses short prompts only, and longer contexts
are untested. ``max_num_batched_tokens`` equals the model length, so each
prompt is prefilled in one step (``NF.flash_attention``; segmented prefill
stays off).

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits of every
vocabulary id, and ``multi_prompt_logit_validation`` compares the three. The
test asserts ``result.passed`` and then both ``PER_PROMPT_CHECKS`` for every
prompt.
"""

import os

import pytest
import torch

from stablelm_test_utils import (
    ARCHITECTURE,
    HF_REVISION,
    LOGICAL_NC_CONFIG,
    MODEL_ID,
    TP_SIZE,
    resolve_checkpoint,
    src_package,
)

# The two prompts of the logit validation, defined here.
PROMPTS = [
    "The Amazon rainforest is the largest tropical rainforest in the world, "
    "spanning across nine countries and containing approximately ten percent "
    "of all species on Earth.",
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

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
# reference for the same prompt. ``result.passed`` can hold on the aggregate
# score alone while a prompt is outside the static bounds, so the test also
# asserts these for every prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# TP 1 on one trn2.48xlarge node. 32 query heads and 32 KV heads give 32 query
# heads and 32 KV heads on the one rank.
TENSOR_PARALLEL_SIZE = TP_SIZE

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes will inherit this registry.

    The registration of this test reaches the engine core and the workers only
    because they are forked from this process (see "Registering the model"
    above). Under ``spawn`` the architecture resolves to vLLM's own StableLM
    class in those processes, which does not run on Neuron.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which only reaches the engine "
            "core and the workers when they are forked from it. Unset the "
            "variable (the default is fork), or install this folder with "
            "pip install -e contrib/models/stablelm."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    The factory is registered as a class object, not as a ``"module:Class"``
    string: vLLM resolves a string registration by import, and a module that
    was loaded by file location cannot be imported by name.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _map_missing_token_strings(llm) -> None:
    """Map the vocabulary ids without a token string to "".

    The model scores 50,304 ids. The tokenizer has 50,277 tokens, so
    ``convert_ids_to_tokens`` returns None for the padding ids past it, and
    vLLM fails when it converts the logprob ids of those ids to strings. The
    logit comparison reads the logits, never the strings.
    """
    tokenizer = llm.get_tokenizer()
    convert_ids_to_tokens = tokenizer.convert_ids_to_tokens

    def _convert_ids_to_tokens(ids, *args, **kwargs):
        tokens = convert_ids_to_tokens(ids, *args, **kwargs)
        if isinstance(tokens, list):
            return ["" if token is None else token for token in tokens]
        return "" if tokens is None else tokens

    tokenizer.convert_ids_to_tokens = _convert_ids_to_tokens


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with one change.
    That helper requests ``tokenizer.vocab_size`` logprobs (50,254 here) and
    sizes each row from the largest id it gets back, so a row can miss ids and
    two rows can have different lengths. This function requests all
    ``vocab_size`` ids (``config.vocab_size``, 50,304) and gives every row
    that length, the width of the HF reference.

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


# The (batch_size, seq_len) pairs. Batch 1 and batch 4 run the same prompts
# (batch 4 runs four copies of each prompt). Each pair compiles its own graphs.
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

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # The checkpoint stores BF16 weights and the engine serves BF16, so the
    # same-dtype reference is BF16.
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
        golden_variant=f"stablelm-rev-{HF_REVISION}",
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
    # logical_nc_config sets LNC 1 explicitly: on Kubernetes the Neuron device
    # plugin sets NEURON_LOGICAL_NC_CONFIG, and vLLM Neuron keeps that value
    # unless logical_nc_config is given. max_num_batched_tokens equals the
    # model length, so a whole prompt is prefilled in one step. The two bucket
    # lists pin compilation to the one prefill shape and the one decode batch
    # that this case uses.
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
    _map_missing_token_strings(llm)
    try:
        generate_fn = _full_vocab_generate_fn(
            llm, OUTPUT_LENGTH, model_config.vocab_size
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
        n_prompts = len(result.per_prompt_results)
        for check in PER_PROMPT_CHECKS:
            value = result.aggregate_metrics.get(check)
            assert value == f"{n_prompts}/{n_prompts}", (
                f"{check} is {value} for parameters: {batch_size=}, {seq_len=}"
            )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
