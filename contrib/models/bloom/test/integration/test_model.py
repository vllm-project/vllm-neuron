# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Bloom contrib model, served through vLLM on Neuron.

The test serves ``bigscience/bloom-560m`` (pinned revision) with the
implementation in ``contrib/models/bloom/src/`` and compares the raw per-token
logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``.

The registration reaches vLLM's engine-core and worker processes by
inheritance: the offline ``LLM(...)`` path starts those processes with the
``fork`` start method, so they inherit this process's ``sys.modules`` and the
populated ``ModelRegistry``. vLLM ships its own ``BloomForCausalLM``, so a
process that misses the registration does not report an unknown architecture:
it resolves vLLM's class and then fails on ``from_configs``. The test therefore
fails early, with an explanation, under ``VLLM_WORKER_MULTIPROC_METHOD=spawn``
unless this folder is installed with ``pip install -e contrib/models/bloom``,
whose entry point registers the model in every process.

Running
-------
The configuration below needs 1 NeuronCore (TP 1 at LNC 1) on one Trn2 node:

    pytest contrib/models/bloom/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Set ``BLOOM_CHECKPOINT_PATH`` to a local copy of the pinned revision to avoid
the Hub download.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``multi_prompt_logit_validation``
compares the served logits with them. Its ``result.passed`` is true when every
prompt passes the two-way check against ``TOL_MAP``, or when the aggregate
sigma ratio is at most 1.0, or when the aggregate Bhattacharyya check passes.
So the test also asserts the per-prompt FP32 checks of ``PER_PROMPT_CHECKS``
for every prompt.

The prompts are two short prompts and one long prompt of 1,952 to 2,016
tokens. The long prompt fills the 2,048-token model length with its 16
generated tokens, so the ALiBi position features of every position up to
2,031 are exercised.
"""

import os
from importlib.metadata import entry_points

import pytest
import torch

import bloom_test_utils as U
from _local_src import src_package

# Two short prompts, as in the merged contrib tests. The long prompt is built
# by _long_prompt below from fixed word lists.
PROMPTS = [
    "The Amazon rainforest is the largest tropical rainforest in the world, spanning across nine countries and containing approximately ten percent of all species on Earth.",
    "The human genome contains approximately three billion base pairs of DNA, encoding the genetic instructions for building and maintaining a human organism.",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The token range of the long prompt. MAX_LONG_PROMPT_TOKENS + OUTPUT_LENGTH
# stays 16 tokens under the 2,048-token model length of the test cases.
MAX_LONG_PROMPT_TOKENS = 2016
MIN_LONG_PROMPT_TOKENS = 1952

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

# Per-prompt checks of the three-way validation. Each one is true for a prompt
# when the largest Neuron error against FP32 is below 1.5x the largest CPU
# BF16 error against FP32 for the same prompt (L-inf and L2).
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# Single node. Bloom-560m has 16 attention heads and 16 KV heads (MHA). TP 1
# keeps all 16 heads on one rank: one NeuronCore at LNC 1.
TENSOR_PARALLEL_SIZE = 1
# vLLM Neuron 0.32 defaults to LNC 1. Set it explicitly, because a Neuron
# device plugin can preset NEURON_LOGICAL_NC_CONFIG to another degree.
LOGICAL_NC_CONFIG = 1

# The HF Bloom classes do not support SDPA, so the reference loads with eager
# attention. The variant keeps those goldens apart from other cache entries.
GOLDEN_VARIANT = f"eager-rev-{U.HF_REVISION[:7]}"

# Deterministic results across runs.
torch.manual_seed(42)


def _long_prompt(tokenizer) -> str:
    """Return the long prompt: a ledger of numbered records.

    The records come from fixed word lists in a fixed pseudo-random order, so
    the text is the same on every run. The prompt has the most records that
    keep it at MAX_LONG_PROMPT_TOKENS tokens or fewer.
    """
    cities = ["Lisbon", "Osaka", "Nairobi", "Quito", "Tromso", "Hobart"]
    items = ["barley", "copper wire", "salt", "wool", "tea", "glass beads"]
    verbs = ["shipped", "received", "stored", "inspected", "weighed", "sold"]
    notes = [
        "The weather was dry.",
        "Two crates were damp.",
        "The clerk signed late.",
        "The harbour was busy.",
        "Prices rose slightly.",
    ]
    head = "The following is a ledger of trade records from a network of depots.\n\n"
    tail = "\nQuestion: Which depot shipped the most units of salt?\nAnswer:"
    records, x = [], 2026
    for i in range(1, 400):
        values = []
        for _ in range(5):
            x = (1103515245 * x + 12345) % 2**31
            values.append(x)
        records.append(
            f"Record {i}: On day {values[4] % 365 + 1}, the depot in "
            f"{cities[values[0] % len(cities)]} {verbs[values[2] % len(verbs)]} "
            f"{values[4] % 900 + 100} units of {items[values[1] % len(items)]}. "
            f"{notes[values[3] % len(notes)]}\n"
        )

    def text(n: int) -> str:
        return head + "".join(records[:n]) + tail

    def count(n: int) -> int:
        return len(tokenizer(text(n)).input_ids)

    assert count(len(records)) > MAX_LONG_PROMPT_TOKENS
    lo, hi = 1, len(records)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(mid) <= MAX_LONG_PROMPT_TOKENS:
            lo = mid
        else:
            hi = mid - 1
    n_tokens = count(lo)
    assert MIN_LONG_PROMPT_TOKENS <= n_tokens <= MAX_LONG_PROMPT_TOKENS, n_tokens
    return text(lo)


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(U.ARCHITECTURE, getattr(src_package(), U.ARCHITECTURE))


def _require_registration_reaches_engine() -> None:
    """Fail unless vLLM's child processes see this folder's registration."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method == "fork":
        return
    installed = any(
        ep.name == "bloom_neuron" for ep in entry_points(group="vllm.general_plugins")
    )
    if not installed:
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}: a spawned child does not "
            "inherit the in-process registration and would resolve vLLM's own "
            "BloomForCausalLM. Use the fork start method, or install this "
            "folder with `pip install -e contrib/models/bloom`."
        )


def _load_hf_reference(model_checkpoint: str, dtype: torch.dtype, config=None):
    """Load the HF reference with eager attention (HF Bloom has no SDPA)."""
    from vllm_neuron.accuracy.goldens.reference_model import init_hf_model

    return init_hf_model(
        model_checkpoint, dtype, config=config, attn_implementation="eager"
    )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This replaces the plugin's ``create_offline_vllm_generate_fn`` for one
    reason: the model scores 250,880 ids, but the tokenizer has 250,680. The
    plugin helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    from the largest id it gets back, so the rows get different lengths and
    ``torch.stack`` fails. The tokenizer also has no string for the 200 padding
    ids. This function requests all ``vocab_size`` ids with
    ``detokenize=False`` (the comparison reads logits, never strings) and
    builds each row with that length, the width of the HF reference.
    ``ignore_eos=True`` decodes exactly ``output_length`` tokens, as the HF
    reference does.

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
            logprobs=vocab_size,
            detokenize=False,
            ignore_eos=True,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.logprobs) == output_length, (
                f"{len(completion.logprobs)} decode steps, expected {output_length}."
            )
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


# The (batch_size, seq_len) pairs: batch 1 and batch 4 at the 2,048-token
# model length. Each pair compiles its own graphs. Each case runs the three
# prompts, replicated to the batch size.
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

    _require_registration_reaches_engine()
    _register_model()

    checkpoint = U.get_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits. The
    # checkpoint stores FP16 weights and the engine computes in BF16, so the
    # same-dtype reference must be BF16.
    model_config = AutoConfig.from_pretrained(checkpoint)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = PROMPTS + [_long_prompt(tokenizer)]
    assert MAX_LONG_PROMPT_TOKENS + OUTPUT_LENGTH <= seq_len
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is
    # what the reference model loads from.
    cached_goldens = get_cached_reference_goldens(
        model_id=U.MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        model_loader=_load_hf_reference,
        golden_variant=GOLDEN_VARIANT,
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
    # max_num_batched_tokens equals max_model_len, so each prompt prefills in
    # one step (src/factory.py rejects a split prefill without segmented
    # prefill), and prefix caching stays off.
    #
    # The two bucket lists pin compilation to the one shape this case uses.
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
        assert n_prompts == len(prompts)
        for check in PER_PROMPT_CHECKS:
            value = result.aggregate_metrics.get(check)
            assert value == f"{n_prompts}/{n_prompts}", (
                f"{check} is {value} for parameters: {batch_size=}, {seq_len=}"
            )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
