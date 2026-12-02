# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Granite Speech Plus text decoder, served through vLLM on Neuron.

The test serves the text decoder of ``ibm-granite/granite-speech-4.1-2b-plus``
with the implementation in ``contrib/models/granite_speech_plus/src/`` and
compares the raw per-token logits with a HuggingFace golden reference, as the
template in ``contrib/models/template/test/integration/test_model.py`` does.
The prompts are text only: this folder does not implement the audio encoder.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``, "How do I register a
custom model with vLLM?"). It loads the factory straight out of this folder,
through ``test/_local_src.py``. vLLM ships its own class for
``GraniteSpeechPlusForConditionalGeneration``; the registration replaces it.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. ``_require_fork_start_method`` fails the test early when
``VLLM_WORKER_MULTIPROC_METHOD`` selects another start method. After
``pip install -e contrib/models/granite_speech_plus`` the package's
general-plugin entry point registers the same factory in every process, so
either way works.

Checkpoint and tokenizer
------------------------
The test reads ``GRANITE_SPEECH_PLUS_CHECKPOINT_PATH`` when it is set (a local
copy of the pinned revision). Otherwise it downloads the JSON files, the chat
template and the three safetensors shards of ``MODEL_ID`` at the 40-character
``REVISION`` from the Hugging Face Hub (about 4.2 GB). The engine serves the
local snapshot.

Running
-------
The configuration below runs TP 16 on one trn2.48xlarge node at LNC 1, which
uses 16 logical (and 16 physical) NeuronCores:

    pytest contrib/models/granite_speech_plus/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits
of ``GraniteSpeechPlusForConditionalGeneration`` on text input: ``fp32_logits``
is the FP32 baseline, and ``dtype_logits`` is a BF16 pass teacher-forced along
the FP32 greedy sequence. ``_full_vocab_generate_fn`` wraps the vLLM ``LLM`` so
that it returns dense per-token logits of all 100,353 model ids, and
``multi_prompt_logit_validation`` compares the three. The test asserts
``result.passed``, which is true when every prompt passes the two-way check
against ``TOL_MAP``, or when the aggregate sigma ratio is at most 1.0, or when
the aggregate Bhattacharyya check passes.

Prompts and context length
--------------------------
Two short prompts (6 and 11 tokens with the pinned tokenizer, which adds no
BOS token), each followed by ``OUTPUT_LENGTH`` generated tokens. Every case
configures a 2,048-token ``max_model_len``, but the longest sequence that the
test validates is 11 + 16 = 27 tokens. The decoder has full attention with no
sliding window, no ALiBi and no chunked or local attention, so the test has
no long-prompt case; logit accuracy at longer contexts is untested.
"""

import os

import pytest
import torch

from _local_src import src_package
from granite_speech_plus_test_utils import ARCHITECTURE, MODEL_ID, resolve_checkpoint
from granite_speech_plus_test_utils import HF_REVISION as REVISION
from granite_speech_plus_test_utils import TENSOR_PARALLEL_SIZE as _TP

# 16 Q heads and 4 KV heads. TP 16 gives each rank 1 Q head and 1 KV head; each
# KV head is on 4 ranks.
TENSOR_PARALLEL_SIZE = _TP

# The Logical NeuronCore degree. LNC 1 is the default of vLLM Neuron 0.32; the
# test sets it explicitly, because some environments (for example the
# Kubernetes Neuron device plugin) set NEURON_LOGICAL_NC_CONFIG=2. At LNC 1 a
# rank has 12 GiB of HBM, and the BF16 text decoder weights of one TP 16 rank
# take about 0.3 GB.
LOGICAL_NC_CONFIG = 1

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The model length of every case.
MAX_MODEL_LEN = 2048

# The model scores 100,353 ids (the text vocabulary and the audio placeholder
# id). The tokenizer reports vocab_size 100,352.
VOCAB_SIZE = 100353

# Prompts to validate (6 and 11 tokens). The HF reference logits come from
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

# The first start compiles the 40-layer graphs and computes the HF references
# on the host CPU, and vLLM's defaults (600 s for the engine start, 600 s for
# the compile of one graph, 300 s for one model execution) are too short for
# that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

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

    Pass the class, not a ``"module:Class"`` string: vLLM inspects a string
    entry by importing the module in a new subprocess, which cannot import a
    module loaded from a file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with one change.
    That helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    from the largest id it gets back. The tokenizer of this checkpoint reports
    100,352 ids, and the model scores 100,353. Thus each step leaves out one
    id, the rows can get different lengths, and the helper stops in
    ``torch.stack`` before any validation runs. This function requests all
    ``vocab_size`` ids and builds each row with that length, so a row has the
    same width as the HF reference. ``multi_prompt_logit_validation`` and
    ``TOL_MAP`` do not change.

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


# The (batch_size, seq_len) pairs: batch 1 and batch 4 (through
# replicate_to_batch_size) with the 2,048-token model length. Each pair
# compiles its own graphs, so the list stays short.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the Granite Speech Plus text decoder through vLLM and validate its logits.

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
    for key, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(key, value)
    _register_model()
    model_path = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    model_config = AutoConfig.from_pretrained(model_path)
    assert model_config.dtype == torch.bfloat16
    assert model_config.text_config.vocab_size == VOCAB_SIZE
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when GRANITE_SPEECH_PLUS_CHECKPOINT_PATH points at a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"rev-{REVISION[:12]}",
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
        model=model_path,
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
