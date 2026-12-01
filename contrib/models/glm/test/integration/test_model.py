# SPDX-License-Identifier: Apache-2.0
r"""Integration test for the GLM contrib model, served through vLLM on Neuron.

The test serves ``zai-org/glm-4-9b-chat-hf`` with the implementation in
``contrib/models/glm/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, in the shape of the template test in
``contrib/models/template/test/integration/test_model.py``.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM registers
``GlmForCausalLM`` itself (through its Transformers modeling backend); the
registration replaces that entry.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. The test stops early when ``VLLM_WORKER_MULTIPROC_METHOD`` is
set to anything other than ``fork``: a spawned child re-imports from scratch
and resolves vLLM's own ``GlmForCausalLM`` entry instead of this folder's.

Checkpoint
----------
``GLM4_CHECKPOINT_PATH`` points at a local copy of the pinned revision
(``HF_REVISION`` in ``test/glm_test_utils.py``). Without it, the test
downloads the pinned revision (about 19 GB) from the HuggingFace hub.

Long prompts
------------
Both cases run at a 9216-token model length (room for an 8192-token prompt
and 1024 generated tokens) with two prompts of 8000 to 8192 tokens each. The
prompts are built in this file from fixed text: a prose document whose
sections repeat in a fixed order, and a Python module of small generated
functions. Each one is cut at a sentence or function boundary to the longest
prefix that the checkpoint's tokenizer encodes in at most 8192 tokens. The
test checks the token counts of the ids that the reference and vLLM both get.

Prefill runs in 1024-token chunks (segmented prefill), so an 8192-token prompt
takes 8 prefill steps, and every chunk after the first attends to the K/V of
the earlier chunks in the paged KV cache.

Running
-------
The test runs at TP 8 and LNC 1 (``logical_nc_config`` 1, the default of
vLLM Neuron 0.32.0.1.3.0, set explicitly here). That is 8 logical NeuronCores,
which are 8 physical NeuronCores of one trn2.48xlarge node:

    pytest contrib/models/glm/test/integration/test_model.py \
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

A first run computes the HuggingFace references on the host CPU and compiles
the 40-layer graphs, which can take longer than the vLLM and compiler default
timeouts. The test raises those timeouts (see ``_COMPILE_TIMEOUTS``) unless
they are already set in the environment.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits over the whole
model vocabulary, and ``multi_prompt_logit_validation`` compares them three
ways. The test asserts two things:

* ``result.passed``. It is true when every prompt passes the two-way check
  against ``TOL_MAP``, or when the aggregate σ-ratio is at most 1.0, or when
  the aggregate Bhattacharyya check passes.
* Each check in ``PER_PROMPT_CHECKS`` holds for every prompt: the largest
  Neuron error against FP32 (L-inf, and L2) is below 1.5 times the largest
  CPU BF16 error against FP32 for the same prompt.
"""

import os

import pytest
import torch

from _local_src import src_package
from glm_test_utils import (
    ARCHITECTURE,
    GOLDEN_VARIANT,
    MODEL_ID,
    resolve_checkpoint,
)

# Model length of both cases: room for an 8192-token prompt and 1024 generated
# tokens. It is a multiple of the 1024-token prefill chunk.
MAX_MODEL_LEN = 9216

# Token count range of each long prompt, as the reference tokenizes it.
MIN_PROMPT_TOKENS = 8000
MAX_PROMPT_TOKENS = 8192

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the template. The argmax (divergence)
# lower bound stays strict at 1e-5: a nonzero divergence is a real correctness
# bug and must not be widened to hide it. The per-K upper bounds bound the
# allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Per-prompt checks of the three-way validation. Each one compares the
# largest error of one prompt against 1.5x the largest error of the CPU BF16
# reference for the same prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# 32 query heads and 2 KV heads: TP 8 gives each rank 4 query heads and one KV
# head (each KV head replicated on 4 ranks). The README uses the same TP 8.
TENSOR_PARALLEL_SIZE = 8

# LNC 1: one logical NeuronCore is one physical NeuronCore, with 12 GiB of HBM
# per rank on trn2. At TP 8 the BF16 weights take about 2.4 GB per rank. The
# value is set explicitly, because a Neuron device plugin on Kubernetes can set
# NEURON_LOGICAL_NC_CONFIG=2 in the container.
LOGICAL_NC_CONFIG = 1

# The prefill chunk. It is smaller than the model length and is a supported KV
# segment size, so vLLM Neuron turns segmented (chunked) prefill on with one
# 1024-token prefill graph and a 1024-token KV segment.
MAX_NUM_BATCHED_TOKENS = 1024

# The first start compiles the 40-layer graphs, and the defaults (600 s for the
# vLLM engine start, 600 s for the compile of one graph, 300 s for one model
# execution) can be too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "7200",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


# =============================================================================
# Long prompts
# =============================================================================

# The sections of the prose prompt. The document repeats them in this order
# with increasing section numbers, so the text at the cut point continues a
# passage that appears earlier in the prompt, several hundred tokens back.
_SECTIONS = (
    (
        "Coral reefs",
        "Coral reefs grow in warm, shallow seas where sunlight reaches the sea floor.",
        "Each reef is built by colonies of tiny animals that lay down "
        "skeletons of calcium carbonate.",
        "Algae live inside the coral tissue and supply most of its food "
        "through photosynthesis.",
        "A reef shelters fish, crabs, sponges and sea turtles in a small area.",
        "When the water stays too warm for weeks, the coral expels its algae "
        "and turns white.",
    ),
    (
        "The water cycle",
        "Water evaporates from oceans, lakes and leaves, and rises into the air "
        "as vapor.",
        "As the air cools, the vapor condenses into droplets that form clouds.",
        "The droplets merge and fall back to the ground as rain or snow.",
        "Some of the water flows over the land into rivers, and some soaks "
        "into the soil.",
        "Groundwater moves slowly through rock and can stay underground for "
        "thousands of years.",
    ),
    (
        "Mountain ranges",
        "Mountain ranges rise where two plates of the crust push against each other.",
        "The rock folds and breaks, and over millions of years it lifts high "
        "above the plains.",
        "Rain, ice and wind wear the peaks down while the plates keep pushing them up.",
        "The air grows thinner and colder with height, so few trees grow near "
        "the summits.",
        "Many large rivers start as small streams fed by mountain snow.",
    ),
    (
        "Lighthouses",
        "A lighthouse marks a dangerous coast or the entrance to a harbor.",
        "Its lamp sits behind a large lens that bends the light into a narrow, "
        "bright beam.",
        "Each lighthouse flashes in its own pattern, so sailors can tell one "
        "from another at night.",
        "Keepers once lived in the towers and climbed the stairs every evening "
        "to light the lamp.",
        "Today most lighthouses run on their own and are checked by visiting crews.",
    ),
    (
        "Railways",
        "A railway carries heavy loads over long distances with little friction.",
        "Steel wheels roll on steel rails, and the flange on each wheel keeps "
        "the train on the track.",
        "Early trains burned coal to boil water and drive the wheels with steam.",
        "Signals and switches let many trains share the same lines safely.",
        "Freight trains move grain, ore and containers between harbors and "
        "inland cities.",
    ),
    (
        "Paper making",
        "Paper is made from plant fibers that are soaked, beaten and spread "
        "into a thin sheet.",
        "Early paper makers used rags, bark and hemp as the source of fiber.",
        "The wet sheet is pressed to remove water and then dried on felt or "
        "heated rollers.",
        "Modern mills turn wood pulp into paper on machines that run for days "
        "without stopping.",
        "Recycled paper can be pulped again, although its fibers grow shorter "
        "each time.",
    ),
    (
        "Migratory birds",
        "Many birds fly thousands of kilometers each year between their summer "
        "and winter homes.",
        "They follow coastlines, rivers and mountain ridges that guide them "
        "along the way.",
        "Some species read the position of the sun and the stars to keep their "
        "direction.",
        "Others sense the magnetic field of the Earth.",
        "Wetlands along the route give the birds places to rest and feed "
        "before they fly on.",
    ),
    (
        "Deserts",
        "A desert receives so little rain that only hardy plants and animals "
        "can live there.",
        "Days can be very hot, while nights can be cold because dry air holds "
        "little heat.",
        "Cacti store water in their thick stems and protect it with sharp spines.",
        "Many desert animals rest in burrows during the day and come out to "
        "feed at night.",
        "Wind shapes the sand into dunes that slowly move across the land.",
    ),
)

# The four function shapes of the code prompt, used in turn. ``{n}`` is the
# running function number.
_FUNCTIONS = (
    'def double_plus_{n:03d}(values):\n    """Return 2 * value + {n} for each value."""\n'
    "    return [2 * value + {n} for value in values]",
    'def minus_{n:03d}(values):\n    """Return each value decreased by {n}."""\n'
    "    return [value - {n} for value in values]",
    'def floor_{n:03d}(values):\n    """Return each value raised to at least {n}."""\n'
    "    return [max(value, {n}) for value in values]",
    "def count_below_{n:03d}(values):\n"
    '    """Return how many values are smaller than {n}."""\n'
    "    return sum(1 for value in values if value < {n})",
)


def _prose_pieces(num_sections: int) -> list[str]:
    """Return the sentences of the prose prompt, one piece per sentence.

    The first sentence of each section carries the section heading, so every
    prefix of the pieces ends at the end of a sentence.
    """
    pieces = []
    for index in range(num_sections):
        title, first, *rest = _SECTIONS[index % len(_SECTIONS)]
        heading = f"Section {index + 1}. {title}\n\n"
        pieces.append(("\n\n" if index else "") + heading + first)
        pieces.extend(" " + sentence for sentence in rest)
    return pieces


def _code_pieces(num_functions: int) -> list[str]:
    """Return the code prompt, one piece per function after a module docstring.

    Every prefix of the pieces ends at the last line of a function.
    """
    pieces = [
        '"""Helpers for lists of numbers.\n\n'
        "Each function takes a list of numbers and applies one fixed "
        'operation.\n"""'
    ]
    for n in range(1, num_functions + 1):
        pieces.append("\n\n\n" + _FUNCTIONS[n % len(_FUNCTIONS)].format(n=n))
    return pieces


def _num_prompt_tokens(tokenizer, prompt: str) -> int:
    """Return the number of ids the golden reference gets for ``prompt``.

    ``get_cached_reference_goldens`` tokenizes each prompt with this call, and
    the vLLM side gets the same ids.
    """
    return len(tokenizer([prompt], padding=True, truncation=True)["input_ids"][0])


def _fit_prompt(tokenizer, pieces: list[str]) -> str:
    """Join the longest prefix of ``pieces`` with at most MAX_PROMPT_TOKENS tokens."""
    assert _num_prompt_tokens(tokenizer, "".join(pieces)) > MAX_PROMPT_TOKENS, (
        "The prompt text is too short to fill the token budget."
    )
    low, high = 1, len(pieces)
    while low < high:
        mid = (low + high + 1) // 2
        if _num_prompt_tokens(tokenizer, "".join(pieces[:mid])) <= MAX_PROMPT_TOKENS:
            low = mid
        else:
            high = mid - 1
    return "".join(pieces[:low])


def build_long_prompts(tokenizer) -> list[str]:
    """Return the two long prompts, each 8000 to 8192 tokens.

    Args:
        tokenizer: The tokenizer of the checkpoint.

    Returns:
        The prose prompt and the code prompt.
    """
    prompts = [
        _fit_prompt(tokenizer, _prose_pieces(num_sections=120)),
        _fit_prompt(tokenizer, _code_pieces(num_functions=400)),
    ]
    for prompt in prompts:
        num_tokens = _num_prompt_tokens(tokenizer, prompt)
        assert MIN_PROMPT_TOKENS <= num_tokens <= MAX_PROMPT_TOKENS, (
            f"A long prompt has {num_tokens} tokens, expected "
            f"{MIN_PROMPT_TOKENS} to {MAX_PROMPT_TOKENS}."
        )
    return prompts


# =============================================================================
# Test
# =============================================================================


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes will inherit this registry.

    The registration of this test reaches the engine core and the workers only
    because they are forked from this process (see "Registering the model" in
    the module docstring). Under ``spawn`` those processes resolve vLLM's own
    ``GlmForCausalLM`` entry.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which only reaches the engine "
            "core and the workers when they are forked from it. Unset the "
            "variable (the default is fork)."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.
    That helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    from the largest id it gets back. The GLM tokenizer has 151,329 base tokens
    (151,343 with the special tokens), and the model scores 151,552 ids, so each
    step would return a different top-k subset and rows of different lengths.
    This function requests all ``vocab_size`` ids and builds each row with that
    length, the width of the HF reference. The padding ids past the tokenizer
    decode to an empty string, so vLLM's logprob detokenizer accepts them. It
    also sets ``ignore_eos``: the HF reference always decodes ``output_length``
    tokens, so vLLM must not stop early at an end-of-sequence id.
    ``multi_prompt_logit_validation`` and ``TOL_MAP`` do not change.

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


# Batch 1 and batch 4 at the 9216-token model length. Batch 4 runs four copies
# of each prompt and checks the batched decode graph. Each pair compiles its
# own graphs.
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

    # Compute (or load from cache) the HuggingFace reference logits for the
    # long prompts. The checkpoint stores BF16 weights, so the same-dtype
    # reference is BF16. The reference runs on the host CPU: the FP32 model
    # (about 38 GB) and then the BF16 model (about 19 GB), one at a time, one
    # prompt at a time.
    model_config = AutoConfig.from_pretrained(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = build_long_prompts(tokenizer)
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` ties the cached goldens
    # to the pinned checkpoint revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    for prompt_ids in prompts_input_ids:
        num_tokens = len(prompt_ids[0])
        assert MIN_PROMPT_TOKENS <= num_tokens <= MAX_PROMPT_TOKENS, (
            f"A reference prompt has {num_tokens} tokens, expected "
            f"{MIN_PROMPT_TOKENS} to {MAX_PROMPT_TOKENS}."
        )
        assert num_tokens + OUTPUT_LENGTH <= seq_len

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
    # The two bucket lists pin compilation to the one prefill shape and the one
    # decode batch this case uses.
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
