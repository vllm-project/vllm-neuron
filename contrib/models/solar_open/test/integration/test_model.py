# SPDX-License-Identifier: Apache-2.0
"""Integration test for the Solar-Open contrib model, served through vLLM on Neuron.

The test serves ``upstage/Solar-Open-100B`` with the implementation in
``contrib/models/solar_open/src/`` on one trn2.48xlarge node and compares the
raw per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``, "How do I register a
custom model with vLLM?"). It loads the factory straight out of this folder,
through ``test/_local_src.py``, and registers the class object.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. ``_require_fork_start_method`` fails the test early under
``VLLM_WORKER_MULTIPROC_METHOD=spawn``, where a child would not find the
architecture. If this folder is also installed
(``pip install -e contrib/models/solar_open``), its plugin entry point
registers the same implementation in every process.

Checkpoint
----------
``SOLAR_OPEN_CHECKPOINT_DIR`` points at a local copy of the pinned revision.
Without it, the test downloads the pinned revision (about 205 GB) from the
HuggingFace hub.

Long prompts
------------
The test runs at a 9216-token model length (8192 prompt tokens plus 1024
generated tokens) with two prompts of 8000 to 8192 tokens each. The prompts
are built in this file from fixed text: a prose document whose sections repeat
in a fixed order, and a Python module of small generated functions. Each one
is cut at a sentence or function boundary to the longest prefix that the
model's own tokenizer encodes in at most 8192 tokens. The test checks the
token counts of the ids that the reference and vLLM both get.

``max_num_batched_tokens`` equals the model length, so each prompt prefills in
one step (``NF.flash_attention`` over the whole prompt), and segmented prefill
is off. The vLLM Neuron scheduler runs one prefill at a time, so the batch-4
case prefills its four sequences one after the other and decodes them
together.

Running
-------
The configuration below needs 32 logical NeuronCores at LNC 2 (64 physical
NeuronCores, half of a trn2.48xlarge):

    pytest contrib/models/solar_open/test/integration/test_model.py \\
        -v -s --timeout=21600 > /tmp/test_output.txt 2>&1

A first run computes the HuggingFace references on the host CPU (the FP32
model needs about 410 GB of host memory, then the BF16 model about 205 GB, one
at a time) and compiles the 48-layer graphs, which takes longer than the vLLM
and compiler default timeouts. The test raises those timeouts (see
``_COMPILE_TIMEOUTS``) unless they are already set in the environment.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_greedy_generate_fn`` wraps
the vLLM ``LLM`` so that it returns dense per-token logits, and
``multi_prompt_logit_validation`` compares the three. ``result.passed`` is true
when every prompt passes its two-way check against ``TOL_MAP``, or when the
aggregate σ-ratio is at most 1.0, or when the aggregate Bhattacharyya check
passes. The test also asserts the per-prompt FP32 checks
(``PER_PROMPT_CHECKS``) on every prompt.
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
    name = "contrib_solar_open_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("solar_open_test_utils")

# upstage/Solar-Open-100B at the pinned revision. SOLAR_OPEN_CHECKPOINT_DIR
# overrides the download with a local copy of the same revision.
MODEL_ID = utils.MODEL_ID
HF_REVISION = utils.HF_REVISION

# Model length of both cases: room for an 8192-token prompt and 1024 generated
# tokens. It is a multiple of the tensor-parallel size, as the
# sequence-parallel prefill needs.
MAX_MODEL_LEN = 9216

# Token count range of each long prompt, as the reference tokenizes it.
MIN_PROMPT_TOKENS = 8000
MAX_PROMPT_TOKENS = 8192

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the contrib template. The argmax
# (divergence) lower bound stays strict at 1e-5: a nonzero divergence is a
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
# reference for the same prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# One trn2.48xlarge node, single-node TP 32. 64 query heads and 8 KV heads:
# TP 32 gives each rank 2 query heads and one KV head (each KV head
# replicated on 4 ranks). Expert parallelism over the same 32 ranks gives
# each rank 4 complete experts of the 128.
TENSOR_PARALLEL_SIZE = 32

# LNC 2: each rank is one logical NeuronCore of 2 physical NeuronCores with
# 24 GiB of HBM, so TP 32 uses 64 of the 128 physical NeuronCores. The
# blockwise MoE prefill kernel needs 2 physical NeuronCores; at LNC 1 it runs
# its PyTorch fallback.
LOGICAL_NC_CONFIG = 2

# The first start compiles the 48-layer graphs, and vLLM's defaults (600 s for
# the engine start, 600 s for the compile of one graph, 300 s for one model
# execution) are too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "10800",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


# =============================================================================
# Long prompts
# =============================================================================

# The sections of the prose prompt. The document repeats them in this order
# with increasing section numbers, so the text at the cut point continues a
# passage that appears earlier in the prompt.
_SECTIONS = (
    (
        "Coral reefs",
        "Coral reefs grow in warm, shallow seas where sunlight reaches the sea floor.",
        "Each reef is built by colonies of tiny animals that lay down a "
        "skeleton of limestone.",
        "Algae that live inside the corals turn sunlight into food and give "
        "the reef its colors.",
        "Thousands of kinds of fish, crabs and sponges shelter among the "
        "branches of a healthy reef.",
        "When the water stays too warm for weeks, the corals expel their "
        "algae and turn white.",
    ),
    (
        "Railways",
        "The first public railways carried coal from mines to rivers and harbours.",
        "Steam engines soon pulled passenger carriages between growing "
        "industrial towns.",
        "A standard distance between the rails let trains of different "
        "companies share the same track.",
        "Signals and timetables kept trains apart on lines that carried "
        "traffic in both directions.",
        "Electric trains later replaced steam on many busy routes because "
        "they accelerate faster.",
    ),
    (
        "Deserts",
        "A desert is a region that receives very little rain in a typical year.",
        "Some deserts are hot and sandy, while others are cold and covered "
        "with stones.",
        "Plants in a desert store water in thick stems or send long roots "
        "deep into the ground.",
        "Many desert animals stay underground during the day and come out "
        "to feed at night.",
        "Strong winds shape the sand into dunes that move slowly across the land.",
    ),
    (
        "Telescopes",
        "A telescope collects light from distant objects and brings it to a focus.",
        "Lens telescopes bend light with glass, and mirror telescopes "
        "reflect it with curved surfaces.",
        "A larger opening gathers more light, so faint galaxies become visible.",
        "Telescopes in orbit avoid the blurring caused by the moving air "
        "above the ground.",
        "Radio telescopes use large dishes to detect waves that the eye cannot see.",
    ),
    (
        "Bread",
        "Bread is made from flour, water, salt and a leavening agent such as yeast.",
        "Kneading the dough builds a network of gluten that traps the gas "
        "released by the yeast.",
        "The dough rises for an hour or more before it is shaped into loaves.",
        "In a hot oven the crust browns while the inside sets into a soft crumb.",
        "Bakers in different regions use rye, wheat, barley or corn to make "
        "their own kinds of bread.",
    ),
    (
        "Rivers",
        "A river begins at a spring, a lake or a melting glacier high in the hills.",
        "Small streams join together as the water flows downhill toward the sea.",
        "The moving water carries sand and mud and drops it where the current slows.",
        "Floods spread this soil across the valley floor and make the land fertile.",
        "Near the coast many rivers split into channels that form a wide delta.",
    ),
    (
        "Clocks",
        "Early clocks used falling water or burning candles to mark the hours.",
        "Mechanical clocks with gears and weights appeared in the towers of "
        "medieval towns.",
        "A swinging pendulum made clocks far more accurate, because each "
        "swing takes the same time.",
        "Quartz crystals vibrate at a steady rate and keep the time in most "
        "modern watches.",
        "Atomic clocks measure the vibrations of atoms and lose less than a "
        "second in millions of years.",
    ),
    (
        "Forests in winter",
        "In cold climates many trees drop their leaves before winter arrives.",
        "The trees slow their growth and store sugar in their roots and stems.",
        "Evergreen trees keep narrow needles that lose little water in the "
        "frozen months.",
        "Snow covers the ground and protects small plants and animals from "
        "the coldest air.",
        "In spring the days grow longer, the sap rises and new buds open on "
        "the branches.",
    ),
)

# The four function shapes of the code prompt, used in turn. ``{n}`` is the
# running function number.
_FUNCTIONS = (
    'def scale_{n:03d}(values):\n    """Return each value multiplied by {n}."""\n'
    "    return [value * {n} for value in values]",
    'def shift_{n:03d}(values):\n    """Return each value increased by {n}."""\n'
    "    return [value + {n} for value in values]",
    'def clip_{n:03d}(values):\n    """Return each value limited to at most {n}."""\n'
    "    return [min(value, {n}) for value in values]",
    "def count_above_{n:03d}(values):\n"
    '    """Return how many values are greater than {n}."""\n'
    "    return sum(1 for value in values if value > {n})",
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
    because they are forked from this process (see the module docstring).
    Under ``spawn`` the architecture is absent in those processes and the run
    fails inside a worker.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            "SolarOpenForCausalLM in the test process, which only reaches the "
            "engine core and the workers when they are forked from it. Unset "
            "the variable (the default is fork), or install this folder with "
            "pip install -e contrib/models/solar_open."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        utils.ARCHITECTURE, getattr(_local_src.load(), utils.ARCHITECTURE)
    )


def _greedy_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that decodes exactly ``output_length`` tokens.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.
    It sets ``ignore_eos``: the HF reference always decodes ``output_length``
    tokens, and the checkpoint's generation config stops at three end ids (2,
    24 and 25), so vLLM must not stop early. It also gives every logits row
    the width ``vocab_size`` (``config.vocab_size``, 196608, the width of the
    HF reference). The tokenizer of this checkpoint has the same 196608 ids,
    so the request asks for all of them. ``multi_prompt_logit_validation`` and
    ``TOL_MAP`` do not change.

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
            assert len(completion.logprobs) == output_length, (
                f"vLLM returned {len(completion.logprobs)} logprob steps, "
                f"expected {output_length}."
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
    """Serve Solar-Open through vLLM and validate its logits.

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
    checkpoint = utils.resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for the
    # long prompts. The checkpoint stores BF16 weights, so the same-dtype
    # reference is BF16. The reference runs on the host CPU: the FP32 model
    # and then the BF16 model, one at a time, one prompt at a time.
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
        golden_variant=utils.GOLDEN_VARIANT,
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
    # enable_expert_parallel=True places 4 complete experts on each of the 32
    # ranks; the model requires it. The two bucket lists pin compilation to the
    # one prefill shape (the whole 9216-token model length in one step) and the
    # one decode batch of this case.
    llm = LLM(
        model=checkpoint,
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
        generate_fn = _greedy_generate_fn(llm, OUTPUT_LENGTH, model_config.vocab_size)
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
