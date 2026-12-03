# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the LFM2-MoE contrib model, served through vLLM on Neuron.

The test serves ``LiquidAI/LFM2-8B-A1B`` with the implementation in
``contrib/models/lfm2_moe/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Configuration: one trn2.48xlarge (32 physical NeuronCores), TP 16 with expert
parallelism (EP 16) at LNC 2, which gives each rank 2 Q heads, 1 KV head and 2
of the 32 routed experts. Both cases (batch 1 and batch 4) use a 2,048-token
model length and token budget, so each prompt prefills in one step. Each case
validates 16 decoded tokens for each of two short prompts. Logit accuracy at
longer prompts is untested.

The test asserts ``result.passed``. It is true when every prompt passes its
two-way check against ``TOL_MAP``, or when the aggregate sigma ratio
(``agg_sigma_ratio``) is at most 1.0, or when the aggregate Bhattacharyya
check (``agg_bc``) passes. The test also asserts the per-prompt checks
``pp_max_linf_1.5x`` and ``pp_max_l2_1.5x`` for every prompt: the largest
L-inf and the largest L2 error of the Neuron logits against the FP32
reference stay within 1.5 times those of the CPU BF16 reference for the same
prompt.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py`` and
registers the class with vLLM's ``ModelRegistry`` before it builds the engine
(option 1 in ``contrib/README.md``). The engine core and the workers inherit
the registration because they are forked from this process. vLLM also ships
an ``Lfm2MoeForCausalLM``, so a spawned child would build vLLM's class
instead; the test fails early unless ``VLLM_WORKER_MULTIPROC_METHOD`` is unset
or ``fork``.

Running
-------
The first run compiles the Neuron graphs, so raise the engine-start and
compile time limits::

    NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
    NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
        pytest contrib/models/lfm2_moe/test/integration/test_model.py \
        -v -s --timeout=14400

Set ``LFM2_MOE_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision from the Hugging Face Hub.
"""

import importlib.util
import os
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_lfm2_moe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Lfm2MoeForCausalLM"

MODEL_ID = "LiquidAI/LFM2-8B-A1B"
# The HF revision that the tests and the README pin.
REVISION = "7ed1404fdf502a5446c1b67d4fe1533158d6f2ad"
# A local snapshot of REVISION. When unset, the test downloads REVISION.
CHECKPOINT_ENV = "LFM2_MOE_CHECKPOINT_DIR"

# One trn2.48xlarge, TP 16 with EP 16 at LNC 2: 32 Q heads and 8 KV heads of
# 64, so each rank has 2 Q heads and 1 KV head, and 2 of the 32 experts.
TENSOR_PARALLEL_SIZE = 16
LOGICAL_NC_CONFIG = 2

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The model length of both cases.
CONTEXT_LENGTH = 2048

# The prompts to validate. The HF reference logits come from these same
# prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
    "A short summary of the history of the printing press:",
]

# The bf16 dense-golden tolerance map. The argmax (divergence) lower bound stays
# at the strict 1e-5: a nonzero divergence is a real correctness bug and must
# not be widened to hide it.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Per-prompt checks of the three-way validation. Each one compares the
# largest error of one prompt against 1.5x the largest error of the CPU BF16
# reference for the same prompt. ``result.passed`` also accepts an aggregate
# pass when a prompt misses ``TOL_MAP``; these checks still bound every prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# Deterministic results across runs.
torch.manual_seed(42)


def _checkpoint_path() -> str:
    """Return a local directory that holds the pinned checkpoint revision."""
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


def _require_fork_start_method() -> None:
    """Fail unless vLLM's child processes inherit this process's registry.

    A spawned child would resolve vLLM's own ``Lfm2MoeForCausalLM``, which has
    no ``from_configs``, and fail with an error that does not name the cause.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"This test registers {ARCHITECTURE!r} in this process, which reaches "
            f"vLLM's child processes only with the fork start method. "
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. Unset it, or install the "
            f"folder (pip install -e contrib/models/lfm2_moe) and serve the model."
        )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes:

    * It requests all ``config.vocab_size`` (65,536) logprobs and builds every
      row with that width, the width of the HF reference. The plugin helper
      requests ``tokenizer.vocab_size`` and sizes each row from the largest id
      it gets back; when the tokenizer reports fewer ids, a row can miss ids
      or change width between steps.
    * It sets ``ignore_eos=True``, so that vLLM returns exactly
      ``output_length`` tokens for each prompt, as the HF reference does.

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
            ignore_eos=True,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.token_ids) == output_length, (
                f"vLLM returned {len(completion.token_ids)} tokens, expected "
                f"{output_length}."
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


# TP 16 with EP 16 at LNC 2 and the 2,048-token model length, at batch 1 and
# at batch 4. Each pair compiles its own graphs, so the list stays short.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, CONTEXT_LENGTH),
        (4, CONTEXT_LENGTH),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve LFM2-MoE through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, ModelRegistry

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()

    # Register the contrib architecture before the engine builds the model.
    # This replaces vLLM's own entry for the same architecture string.
    #
    # Pass the class object, not the ``"module:Class"`` string form: vLLM
    # inspects a string registration by importing it in a fresh interpreter,
    # which cannot import a module that ``_local_src`` loaded from a file
    # location. A class object is inspected in this process instead.
    ModelRegistry.register_model(ARCHITECTURE, getattr(_local_src.load(), ARCHITECTURE))

    model_path = _checkpoint_path()

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    model_config = AutoConfig.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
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
    # enable_expert_parallel=True places 2 of the 32 routed experts on each of
    # the 16 ranks. The two bucket lists pin compilation to the one shape this
    # case uses.
    llm = LLM(
        model=model_path,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        enable_expert_parallel=True,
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
        for check in PER_PROMPT_CHECKS:
            value = result.aggregate_metrics.get(check)
            assert value == f"{n_prompts}/{n_prompts}", (
                f"{check} is {value} for parameters: {batch_size=}, {seq_len=}"
            )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
