# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the SmolVLM text decoder contrib model on Neuron.

The test serves ``HuggingFaceTB/SmolVLM2-2.2B-Instruct`` (its Llama text
decoder, text prompts only) with the implementation in
``contrib/models/smolvlm/src/`` at TP 16 and LNC 1 on one trn2.48xlarge,
decodes 16 greedy tokens for each of 2 short prompts, and compares the raw
per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``, "How do I register a
custom model with vLLM?"). It loads the factory straight out of this folder,
through ``test/_local_src.py``. vLLM ships its own
``SmolVLMForConditionalGeneration``; the registration replaces it.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default.
``_require_fork_start_method`` fails the test early when
``VLLM_WORKER_MULTIPROC_METHOD`` selects another start method. With
``pip install -e contrib/models/smolvlm`` the plugin entry point registers the
architecture in every process instead, and the test still works.

Running
-------
The configuration below needs 16 logical NeuronCores at LNC 1 (16 physical
cores) on one trn2.48xlarge node:

    SMOLVLM_CHECKPOINT_PATH=/path/to/SmolVLM2-2.2B-Instruct \\
    pytest contrib/models/smolvlm/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Without ``SMOLVLM_CHECKPOINT_PATH`` the test downloads the pinned revision
(about 9 GB of FP32 weights) from the Hugging Face Hub. The HF reference runs
the model on the host CPU, in FP32 and in BF16.

Prompts and context length
--------------------------
Two short prompts of one sentence each, defined below, with no image. Each
case configures a 2048-token model length, and every prompt prefills in one
step (``max_num_batched_tokens`` equals the model length), so the prefill
runs the full-prefill branch of ``SmolVLMTextAttention.forward_prefill``.
The text decoder has full attention in every layer and the default RoPE, with
no sliding window or other position-dependent attention feature, so the test
has no long-prompt case. Longer prompts and longer contexts are not validated
by this test.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits
with the built-in transformers ``SmolVLMForConditionalGeneration`` on text
input: ``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16
pass teacher-forced along the FP32 greedy sequence.
``_full_vocab_generate_fn`` wraps the vLLM ``LLM`` so that it returns dense
per-token logits over the whole vocabulary, and
``multi_prompt_logit_validation`` compares them three ways. The test asserts
``result.passed``, which is true when every prompt passes the two-way check
against the BF16 reference (no argmax divergence and every top-K error within
``TOL_MAP``), OR the aggregate sigma-ratio is at most 1.0, OR the aggregate
Bhattacharyya check passes. So ``TOL_MAP`` alone does not gate the test.
"""

import os

import pytest
import torch

from _local_src import src_package

ARCHITECTURE = "SmolVLMForConditionalGeneration"

MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
# The pinned HuggingFace revision of the checkpoint.
HF_REVISION = "be92141c8d0ceb98596a923c308ac2bbb4a7c466"
# A local snapshot of HF_REVISION. Without it the test downloads HF_REVISION.
CHECKPOINT_ENV = "SMOLVLM_CHECKPOINT_PATH"

# The tensor parallel degree of the test, on one trn2.48xlarge node: 32 Q
# heads and 32 KV heads give 2 Q heads and 2 KV heads on each rank.
TENSOR_PARALLEL_SIZE = 16

# The Logical NeuronCore degree. LNC 1 is the default of vLLM Neuron
# 0.32.0.1.3.0; it is set here so that an inherited NEURON_LOGICAL_NC_CONFIG
# does not change it. At LNC 1 a rank has 12 GiB of HBM, and TP 16 puts about
# 0.23 GB of BF16 text-decoder weights on each rank.
LOGICAL_NC_CONFIG = 1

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


def _checkpoint() -> str:
    """Return a local directory with the pinned checkpoint."""
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes will inherit this registry.

    The registration of this test reaches the engine core and the workers only
    because they are forked from this process (see "Registering the model"
    above). Under ``spawn`` those processes resolve vLLM's own class, which
    has no ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which reaches the engine "
            "core and the workers only when they are forked from it. Unset "
            "the variable (the default is fork), or install the folder with "
            "pip install -e contrib/models/smolvlm."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with one change.
    That helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    from the largest id it gets back. The SmolVLM2 tokenizer has 49,152 base
    tokens, and the model scores 49,280 ids (the added special tokens), so
    each step would return a different subset and rows of different lengths.
    This function requests all ``vocab_size`` ids and builds each row with
    that length, so a row has the same width as the HF reference.
    ``multi_prompt_logit_validation`` and ``TOL_MAP`` do not change.

    Args:
        llm: The running vLLM ``LLM``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (``text_config.vocab_size``).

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


# Batch 1 and batch 4 at a 2048-token model length. Batch 4 runs each prompt
# as four identical sequences. Each pair compiles its own graphs.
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
    checkpoint = _checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for
    # PROMPTS. The checkpoint stores FP32 weights and the engine serves BF16,
    # so the same-dtype reference must be BF16. The checkpoint has no remote
    # code; the built-in transformers SmolVLM class loads it, and a text-only
    # input runs its text decoder and LM head.
    model_config = AutoConfig.from_pretrained(checkpoint)
    model_config.torch_dtype = torch.bfloat16
    vocab_size = model_config.text_config.vocab_size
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
    # weights, the implementation supports only the BF16 served dtype, and
    # its weight load casts each tensor to it.
    #
    # The two bucket lists pin compilation to the one shape this case uses.
    # Without them the defaults compile a power-of-2 ladder up to each limit
    # (for example batch 4 compiles decode graphs for 1, 2 and 4), which costs
    # compile time that the test never uses.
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
        generate_fn = _full_vocab_generate_fn(llm, OUTPUT_LENGTH, vocab_size)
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
