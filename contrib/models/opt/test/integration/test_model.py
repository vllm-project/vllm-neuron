# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the OPT contrib model, served through vLLM on Neuron.

The test serves ``facebook/opt-125m`` with the implementation in
``contrib/models/opt/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``), loading the factory
from this folder through ``test/_local_src.py``. The registration replaces the
``OPTForCausalLM`` that vLLM 0.32 ships.

vLLM's engine-core and worker processes inherit the registration because the
offline ``LLM(...)`` path forks them, the default for a Python script.
``_require_fork_start_method`` fails the test early when
``VLLM_WORKER_MULTIPROC_METHOD`` selects another start method. After
``pip install -e contrib/models/opt`` the entry point registers the same
factory in every process, so either way works.

Checkpoint
----------
The test reads ``OPT_CHECKPOINT_PATH`` when it is set (a local snapshot of the
pinned revision). Otherwise it loads ``MODEL_ID`` at the 40-character
``HF_REVISION`` of ``test/opt_test_utils.py`` from the Hugging Face Hub. The
checkpoint stores FP16 weights; the engine serves BF16.

Running
-------
The configuration below runs TP 1 on one trn2.48xlarge node at LNC 1, which
uses 1 logical (and 1 physical) NeuronCore:

    pytest contrib/models/opt/test/integration/test_model.py \\
        -v -s --timeout=3600 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. The reference model is the
``OPTForCausalLM`` built into transformers. ``_full_vocab_generate_fn`` returns
dense per-token logits of the served model, and
``multi_prompt_logit_validation`` compares the three. ``result.passed`` is true
when every prompt passes the two-way check against ``TOL_MAP``, or when the
aggregate sigma ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes. The test asserts ``result.passed``.

Prompts and context length
--------------------------
Two short prompts (25 and 12 tokens with the pinned tokenizer, BOS included),
each followed by ``OUTPUT_LENGTH`` generated tokens. Every case configures the
model's 2,048 positions as ``max_model_len``, but the longest sequence that the
test validates is 25 + 16 = 41 tokens; logit accuracy at longer contexts is
untested.
"""

import os

import pytest
import torch

from _local_src import src_package
from opt_test_utils import ARCHITECTURE, CHECKPOINT_ENV, HF_REVISION, MODEL_ID, TP

# A local snapshot of HF_REVISION, or the Hub id.
MODEL_PATH = os.environ.get(CHECKPOINT_ENV) or MODEL_ID
# Pin the Hub id to HF_REVISION. A local snapshot has no Hub revision.
_REVISION = HF_REVISION if MODEL_PATH == MODEL_ID else None

# Prompts to validate (25 and 12 tokens, BOS included). The HF reference
# logits come from these same prompts, so no expected text or logits are
# hard-coded here.
PROMPTS = [
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The model length of every case: the model's max_position_embeddings.
MAX_MODEL_LEN = 2048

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

# The single-node tensor-parallel size. OPT-125m has 12 Q heads and 12 KV heads
# (multi-head attention), so TP 1 gives 12 Q heads and 12 KV heads per rank.
TENSOR_PARALLEL_SIZE = TP

# The Logical NeuronCore degree. LNC 1 is the default of vLLM Neuron 0.32; the
# test sets it explicitly because some environments (for example the
# Kubernetes Neuron device plugin) set NEURON_LOGICAL_NC_CONFIG=2.
LOGICAL_NC_CONFIG = 1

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

    Pass the class, never a ``"module:Class"`` string: vLLM inspects a string
    entry by importing that module path in a fresh interpreter, which cannot
    import a package that was loaded from a file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This replaces the plugin's ``create_offline_vllm_generate_fn`` for one
    reason: the model scores 50,272 ids, but the tokenizer has 50,265. That
    helper requests ``tokenizer.vocab_size`` logprobs and sizes each row from
    the largest id it gets back, so the rows get different widths. This
    function requests all ``vocab_size`` ids and builds each row with that
    width, the width of the HF reference. It sets ``detokenize=False``, because
    the comparison reads logits, not text, and the 7 padding ids have no token
    string. ``ignore_eos=True`` decodes exactly ``output_length`` tokens, as
    the HF reference does. ``multi_prompt_logit_validation`` and ``TOL_MAP`` do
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


# Batch 1 and batch 4 at the model's 2,048-token length. Batch 4 replicates the
# two prompts to fill the batch. Each pair compiles its own graphs, so the list
# stays short.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve OPT through vLLM on Neuron and validate its logits.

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

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # The checkpoint stores FP16 weights, while the engine serves BF16. The
    # goldens take their target dtype from this config, so it has to say
    # bfloat16.
    model_config = AutoConfig.from_pretrained(MODEL_PATH, revision=_REVISION)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, revision=_REVISION)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when MODEL_PATH points at a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=MODEL_PATH,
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
    # max_num_batched_tokens equals max_model_len, so every prompt prefills in
    # one step (the factory rejects a split prefill without segmented
    # prefill). The two bucket lists pin compilation to the one shape this case
    # uses.
    llm = LLM(
        model=MODEL_PATH,
        revision=_REVISION,
        tokenizer_revision=_REVISION,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=batch_size,
        block_size=32,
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
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
