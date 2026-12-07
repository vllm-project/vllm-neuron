# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the GLM-4-0414 contrib model, served through vLLM on Neuron.

The test serves ``zai-org/GLM-4-32B-0414`` with the implementation in
``contrib/models/glm4/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
The test registers the factory with ``ModelRegistry.register_model`` before it
builds the engine (option 1 in ``contrib/README.md``), loading it from this
folder through ``test/_local_src.py``. The registration replaces vLLM's own
GPU ``Glm4ForCausalLM``. It reaches the engine-core and worker processes
because the offline ``LLM(...)`` path forks them, the default for a Python
script. A spawned child would resolve vLLM's class instead, so the test fails
early when ``VLLM_WORKER_MULTIPROC_METHOD`` is set to a method other than
``fork``.

Running
-------
The test runs the serve configuration in ``README.md``: TP 8 at LNC 2 on one
trn2.48xlarge node, a 9216-token model length and 1024-token prefill chunks
(segmented prefill). ``GLM4_0414_CHECKPOINT_PATH`` points at a local copy of
the pinned revision; without it, the test downloads it (about 65 GB).

    pytest contrib/models/glm4/test/integration/test_model.py \
        -v -s --timeout=14400

A first run computes the HuggingFace references on the host CPU and compiles
the 61-layer graphs. The test raises three timeouts for that compile
(``_COMPILE_TIMEOUTS``) unless they are already set in the environment.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a same-dtype pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
returns dense per-token logits over the whole model vocabulary, and
``multi_prompt_logit_validation`` compares them with both references. Each of
the two short prompts prefills in one chunk. The test asserts
``result.passed``: every prompt passes the two-way check against ``TOL_MAP``,
or the aggregate sigma ratio is at most 1.0, or the aggregate Bhattacharyya
check passes.
"""

import os

import pytest
import torch

from _local_src import src_package
from glm4_test_utils import (
    ARCHITECTURE,
    GOLDEN_VARIANT,
    MODEL_ID,
    resolve_checkpoint,
)

# Prompts to validate. The HF reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Model length of both cases and of the serve example in README.md, a multiple
# of the 1024-token prefill chunk and of the KV block size (32).
MAX_MODEL_LEN = 9216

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

# 48 query heads and 2 KV heads: each rank has 6 query heads and one KV head.
TENSOR_PARALLEL_SIZE = 8

# The BF16 weights are about 8 GB per rank at TP 8, which leaves little room
# for the KV cache in the 12 GiB of the LNC 1 default. LNC 2 gives each rank
# 24 GiB of HBM.
LOGICAL_NC_CONFIG = 2

# Below the model length and a supported KV segment size, so vLLM Neuron runs
# segmented prefill with one 1024-token prefill graph and KV segment.
MAX_NUM_BATCHED_TOKENS = 1024

# Engine-start, per-graph compile and model-execution timeouts for the first
# compile of the 61-layer graphs (vLLM's defaults for the first and the third
# are 600 s and 300 s).
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes are forked from this one.

    Under ``spawn`` a child resolves vLLM's own ``Glm4ForCausalLM`` instead of
    this folder's.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") or "fork"
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which reaches the engine "
            "core and the workers only when they are forked from it. Unset "
            "the variable (the default is fork), or install the folder with "
            "pip install -e contrib/models/glm4."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.
    That helper requests ``tokenizer.vocab_size`` logprobs. The GLM-4 tokenizer
    has 151,329 base tokens (151,343 with the special tokens) and the model
    scores 151,552 ids, so this function requests all ``vocab_size`` ids and
    builds each row at that width, the width of the HF reference. It also sets
    ``ignore_eos``, because the HF reference always decodes ``output_length``
    tokens.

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


# Batch 1 and batch 4 (four copies of each prompt) at the 9216-token model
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

    for name, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(name, value)

    _require_fork_start_method()
    _register_model()
    checkpoint = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits on the host
    # CPU: the FP32 model (about 130 GB), then the BF16 model (about 65 GB).
    model_config = AutoConfig.from_pretrained(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` and ``golden_variant`` key the golden cache to the pinned
    # revision; ``model_checkpoint`` is what the reference model loads.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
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
    # The two bucket lists pin compilation to the one prefill shape and decode
    # batch of this case. ``logical_nc_config`` is a top-level key of
    # additional_config, not a neuron_config key.
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [MAX_NUM_BATCHED_TOKENS],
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
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
