# SPDX-License-Identifier: Apache-2.0
"""Integration test for the OLMo contrib model, served through vLLM on Neuron.

The test serves ``allenai/OLMo-1B-hf`` with the implementation in
``contrib/models/olmo/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM 0.32 maps
``OlmoForCausalLM`` to its Transformers modeling backend; the registration
replaces that entry with this implementation.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. ``_require_fork_start_method`` fails the test early when
``VLLM_WORKER_MULTIPROC_METHOD`` selects another start method. After
``pip install -e contrib/models/olmo`` the package's general-plugin entry
point registers the same factory in every process, so either way works.

Checkpoint
----------
The test reads ``OLMO_CHECKPOINT_PATH`` when it is set (a local copy of the
pinned revision). Otherwise it downloads ``MODEL_ID`` at the 40-character
``HF_REVISION`` of ``test/olmo_test_utils.py`` from the Hugging Face Hub
(about 4.7 GB of FP32 weights).

Running
-------
The configuration below runs TP 8 on one trn2.48xlarge node at LNC 1, which
uses 8 logical (and 8 physical) NeuronCores:

    pytest contrib/models/olmo/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence.
``create_offline_vllm_generate_fn`` wraps the vLLM ``LLM`` so that it returns
dense per-token logits, and ``multi_prompt_logit_validation`` compares the
three. ``result.passed`` is true when every prompt passes the two-way check
against ``TOL_MAP``, or when the aggregate sigma ratio is at most 1.0, or when
the aggregate Bhattacharyya check passes. So the test also asserts the
per-prompt checks against the FP32 baseline in ``PER_PROMPT_CHECKS`` for every
prompt.

Prompts and context length
--------------------------
Two short prompts, and one long prompt of at least ``LONG_PROMPT_MIN_TOKENS``
tokens. With its 16 generated tokens the long prompt fills at least 2,000 of
the 2,048 positions of the model's context, so prefill and decode run near
the full ``max_model_len``.

Padded vocabulary
-----------------
The model's vocabulary (50,304 rows) is larger than its tokenizer (50,280
tokens): ids 50,280 and up are padding rows with no token string.
``generate_fn`` requests ``logprobs`` equal to ``get_tokenizer().vocab_size``,
which would give per-step rows of different widths, none of them as wide as
the HF reference. ``_ModelVocabLLM`` reports the model's vocabulary size
instead, so ``generate_fn`` requests every logit and every row is 50,304 wide.
The engine starts with ``skip_tokenizer_init=True``: the prompts reach it as
token ids and the comparison reads only the logits, so the engine never needs
a string for a padding id.
"""

import os
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_package
from olmo_test_utils import (
    HF_REVISION,
    MODEL_ID,
    TENSOR_PARALLEL_SIZE,
    resolve_checkpoint,
)

ARCHITECTURE = "OlmoForCausalLM"

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The model length of every case: the model's max_position_embeddings.
MAX_MODEL_LEN = 2048

# The long prompt must have at least this many tokens. It also must leave room
# for the OUTPUT_LENGTH generated tokens in MAX_MODEL_LEN.
LONG_PROMPT_MIN_TOKENS = 1984
LONG_PROMPT_MAX_TOKENS = MAX_MODEL_LEN - OUTPUT_LENGTH

_STATIONS = ["Bergen", "Valencia", "Krakow", "Porto", "Lyon", "Gdansk", "Turin"]
_WINDS = ["light northerly", "strong westerly", "gusty southerly", "calm easterly"]
_SKIES = ["clear", "cloudy", "foggy", "hazy", "rainy"]


def _station_log(num_days: int) -> str:
    """Return a weather log with one line per day, ending in an open line.

    The lines are deterministic. Each one names a station, a temperature, the
    rainfall, the wind and the sky, so the text does not repeat one sentence.
    The prompt ends in the middle of the next line, so the model continues it.
    """
    lines = [
        "The following is the daily weather log of a network of coastal and "
        "inland stations. Each line gives one day.\n"
    ]
    for day in range(1, num_days + 1):
        station = _STATIONS[day % len(_STATIONS)]
        wind = _WINDS[(3 * day) % len(_WINDS)]
        sky = _SKIES[(3 * day) % len(_SKIES)]
        temperature = 4 + (7 * day) % 23
        rain = (11 * day) % 37
        lines.append(
            f"Day {day}: the station in {station} reported a {sky} sky, "
            f"{temperature} degrees, {rain} millimetres of rain and a {wind} "
            "wind.\n"
        )
    station = _STATIONS[(num_days + 1) % len(_STATIONS)]
    lines.append(f"Day {num_days + 1}: the station in {station} reported a")
    return "".join(lines)


# The number of log days of the long prompt. With the pinned tokenizer, 62
# days give 2,018 tokens, between LONG_PROMPT_MIN_TOKENS and
# LONG_PROMPT_MAX_TOKENS. The test checks the count.
LONG_PROMPT_DAYS = 62

# Prompts to validate. The HF reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The Amazon rainforest is the largest tropical rainforest in the world, "
    "spanning across nine countries and containing approximately ten percent "
    "of all species on Earth.",
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
    _station_log(LONG_PROMPT_DAYS),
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

# Per-prompt checks of the three-way validation. A check passes for one prompt
# when the largest Neuron error against FP32 (over every batch row and
# generated token) is below 1.5x the largest CPU BF16 error against FP32 for
# the same prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# The Logical NeuronCore degree. LNC 1 is the default of vLLM Neuron 0.32; the
# test sets it explicitly, because some environments (for example the
# Kubernetes Neuron device plugin) set NEURON_LOGICAL_NC_CONFIG=2. At LNC 1 a
# rank has 12 GiB of HBM, and the BF16 weights of one TP 8 rank take about
# 0.3 GB.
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
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


class _ModelVocabLLM:
    """Give ``create_offline_vllm_generate_fn`` the model's vocab size.

    ``generate_fn`` reads only ``get_tokenizer().vocab_size`` and
    ``generate(...)``. Reporting the model's vocabulary makes it request the
    logit of every id, padding rows included, so each row has the HF width.
    """

    def __init__(self, llm, vocab_size: int):
        self._llm = llm
        self._vocab_size = vocab_size

    def generate(self, *args, **kwargs):
        return self._llm.generate(*args, **kwargs)

    def get_tokenizer(self):
        return SimpleNamespace(vocab_size=self._vocab_size)


# The (batch_size, seq_len) pairs: batch 1 and batch 4 (through
# replicate_to_batch_size) at the 2,048-token model length. Each pair compiles
# its own graphs, so the list stays short.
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
        create_offline_vllm_generate_fn,
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    _register_model()
    model_path = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # The checkpoint stores FP32 weights and the engine serves BF16, so the
    # same-dtype reference must be BF16.
    model_config = AutoConfig.from_pretrained(model_path)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"rev-{HF_REVISION[:12]}",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    long_prompt_tokens = len(prompts_input_ids[-1][0])
    print(f"Long prompt: {long_prompt_tokens} tokens")
    assert LONG_PROMPT_MIN_TOKENS <= long_prompt_tokens <= LONG_PROMPT_MAX_TOKENS, (
        f"The long prompt has {long_prompt_tokens} tokens. Change "
        f"LONG_PROMPT_DAYS so that it has {LONG_PROMPT_MIN_TOKENS} to "
        f"{LONG_PROMPT_MAX_TOKENS} tokens."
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
    # TENSOR_PARALLEL_SIZE (olmo_test_utils.py) gives 2 Q heads and 2 KV heads
    # per rank.
    # max_num_batched_tokens equals seq_len, so each prompt prefills in one
    # step. The two bucket lists pin compilation to the one shape this case
    # uses. block_size 32 gives 64 blocks for a 2,048-token sequence.
    llm = LLM(
        model=model_path,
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
        skip_tokenizer_init=True,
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
        generate_fn = create_offline_vllm_generate_fn(
            _ModelVocabLLM(llm, model_config.vocab_size), OUTPUT_LENGTH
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
        n_prompts = len(result.per_prompt_results)
        for check in PER_PROMPT_CHECKS:
            value = result.aggregate_metrics.get(check)
            assert value == f"{n_prompts}/{n_prompts}", (
                f"{check} is {value} for parameters: {batch_size=}, {seq_len=}"
            )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
