# SPDX-License-Identifier: Apache-2.0
"""Integration test for the HyperCLOVAX contrib model, served through vLLM on Neuron.

The test serves ``naver-hyperclovax/HyperCLOVAX-SEED-Think-14B`` with the
implementation in ``contrib/models/hyperclovax/src/`` and compares the raw
per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM maps
``HyperCLOVAXForCausalLM`` to its own implementation, so the call replaces that
entry. If this folder is also installed with
``pip install -e contrib/models/hyperclovax``, the plugin entry point registers
the same factory again in every process, which is equivalent.

The registration has to reach vLLM's engine-core and worker processes. Without
the installed entry point it reaches them by inheritance: the offline
``LLM(...)`` path starts those processes with the ``fork`` start method, so
they inherit this process's ``sys.modules`` and the populated
``ModelRegistry``. The test fails early if ``VLLM_WORKER_MULTIPROC_METHOD``
selects another start method (see ``_require_fork_start_method``).

Cases
-----
* ``[1-2048]`` and ``[4-2048]``: the two prompts of ``PROMPTS`` at a
  2,048-token model length, with one sequence and with a 4-sequence batch.
  The token budget of one step is the model length, so each prompt prefills
  in one step (full prefill: flash attention over the prompt).
* ``[4-9216]``: two long prompts of 8,000 to 8,192 tokens each
  (``build_long_prompts``) at a 9,216-token model length, in a 4-sequence
  batch. The token budget of one step is 1,024 tokens, which turns segmented
  prefill on: each prompt prefills in 8 steps, and each step after the first
  attends to the K/V of the earlier steps in the paged KV cache.

Checkpoint
----------
``HYPERCLOVAX_CHECKPOINT_PATH`` points at a local snapshot of the pinned
revision (``HF_REVISION`` in ``test/hyperclovax_test_utils.py``). Without it,
the test downloads that revision (about 59 GB, float32) from the HuggingFace
hub.

Running
-------
The configuration below needs 8 NeuronCores at LNC 1 (8 physical NeuronCores)
on one trn2.48xlarge:

    pytest contrib/models/hyperclovax/test/integration/test_model.py \
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
(below) wraps the vLLM ``LLM`` so that it returns dense per-token logits over
the whole model vocabulary, and ``multi_prompt_logit_validation`` compares the
three. ``result.passed`` holds when every prompt is within ``TOL_MAP`` against
the BF16 reference, or when an aggregate check passes (the sigma ratio or the
Bhattacharyya check). The test then also asserts ``PER_PROMPT_CHECKS`` for every
prompt: the largest Neuron error against FP32 stays below 1.5 times the largest
CPU BF16 error against FP32, for L-inf and for L2.
"""

import os

import pytest
import torch
from _local_src import src_package
from hyperclovax_test_utils import (
    ARCHITECTURE,
    MODEL_ID,
    resolve_checkpoint,
    use_native_hf_classes,
)

# The two prompts of the 2,048-token cases. The HF reference logits come from
# these same prompts, so no expected text or logits are hard-coded here.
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

# Per-prompt checks of the three-way validation. Each one compares the
# largest error of one prompt against 1.5x the largest error of the CPU BF16
# reference for the same prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# 48 Q heads and 8 KV heads: TP 8 gives 6 Q heads and 1 KV head per rank. All
# cases run on one node.
TENSOR_PARALLEL_SIZE = 8

# The LNC degree, set explicitly because a Kubernetes device plugin can set
# another one. At LNC 1, TP 8 uses 8 physical NeuronCores with 12 GiB of HBM
# per rank. The BF16 weights take about 3.7 GB per rank.
LOGICAL_NC_CONFIG = 1

# The long-context case: room for an 8,192-token prompt and 1,024 generated
# tokens. It is a multiple of the 1,024-token prefill chunk.
LONG_SEQ_LEN = 9216

# Token count range of each long prompt, as the reference tokenizes it.
MIN_PROMPT_TOKENS = 8000
MAX_PROMPT_TOKENS = 8192

# The token budget of one step in the long-context case. It is smaller than
# the model length and is a supported KV segment size, so vLLM Neuron turns
# segmented prefill on with a 1,024-token prefill graph and a 1,024-token KV
# segment.
LONG_MAX_NUM_BATCHED_TOKENS = 1024

# The first start compiles the prefill and decode graphs of the 14B model,
# and vLLM's defaults (600 s for the engine start, 300 s for one model
# execution) are too short for that. The test sets these values unless the
# environment already sets them.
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
# passage that appears earlier in the prompt.
_SECTIONS = (
    (
        "Tropical rainforests",
        "Tropical rainforests grow in a belt near the equator and receive heavy "
        "rain all year.",
        "They cover a small part of the land but hold more than half of the "
        "known plant and animal species.",
        "Their trees release water vapor that forms clouds and carries rain far "
        "inland.",
        "Scientists study these forests to understand how carbon moves between "
        "the land and the air.",
        "Rivers that wind through the forests carry sediment, fish and seeds "
        "over thousands of kilometers.",
    ),
    (
        "The human genome",
        "The human genome contains about three billion base pairs of DNA.",
        "These pairs encode the instructions for building and maintaining a "
        "human body.",
        "Only a small part of the sequence codes for proteins, while the rest "
        "helps control when genes are active.",
        "Researchers compare genomes to trace ancestry and to find variants "
        "linked to disease.",
        "Sequencing a genome once took years, and today it can be done in about a day.",
    ),
    (
        "Ocean currents",
        "Ocean currents move heat from the equator toward the poles.",
        "Wind, the rotation of the Earth and differences in salt and "
        "temperature drive them.",
        "The Gulf Stream carries warm water along the coast of North America "
        "and across the Atlantic.",
        "Deep currents sink near the poles and rise again in other basins over "
        "centuries.",
        "Changes in these currents can shift rainfall patterns on several continents.",
    ),
    (
        "Volcanoes",
        "A volcano forms where molten rock reaches the surface of the Earth.",
        "Many volcanoes sit along the edges of tectonic plates, where one plate "
        "slides beneath another.",
        "Some eruptions release slow rivers of lava, while others throw ash "
        "high into the sky.",
        "Volcanic soil is rich in minerals, so farms often grow on the slopes "
        "of old volcanoes.",
        "Monitoring stations measure ground movement and gas to warn nearby "
        "towns before an eruption.",
    ),
    (
        "Bridges",
        "Engineers choose the shape of a bridge from the distance it must span "
        "and the load it must carry.",
        "Arch bridges push their weight outward into the ground at each end.",
        "Suspension bridges hang the deck from cables that run over tall towers.",
        "Wind and temperature change the length of the steel, so joints let "
        "the deck expand and contract.",
        "Regular inspections look for cracks, corrosion and worn bearings.",
    ),
    (
        "The printing press",
        "The printing press made it possible to copy text faster than any scribe.",
        "Movable metal type let printers arrange letters, print a page and "
        "reuse the letters for the next page.",
        "Books became cheaper, and more people learned to read.",
        "Printed pamphlets spread news and ideas across cities within weeks.",
        "Libraries grew as printers produced the same work in hundreds of "
        "identical copies.",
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
    """Return the two long prompts, each 8,000 to 8,192 tokens.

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
    because they are forked from this process (see the "Registering the model"
    section of the module docstring). Under ``spawn`` the architecture resolves
    to vLLM's own class in those processes, and the run fails inside a worker.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which reaches the engine core "
            "and the workers only when they are forked from it. Unset the "
            "variable (the default is fork), or install the folder with "
            "pip install -e contrib/models/hyperclovax (option 3 in "
            "contrib/README.md)."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with three changes,
    all needed for this checkpoint:

    * The model scores 110,592 ids, but the tokenizer reports a base
      ``vocab_size`` of 110,491 (and 110,524 entries with the added tokens).
      The plugin helper requests ``tokenizer.vocab_size`` logprobs and sizes
      each row from the largest id it gets back, so the rows get different
      lengths and ``torch.stack`` fails before any validation runs. This
      function requests all ``vocab_size`` ids of the model config and builds
      each row with that width, the width of the HF reference.
    * ``detokenize=False``: vLLM would otherwise decode every one of the
      110,592 logprob ids to a string at each step, including the 68 padding
      ids past the tokenizer, which have no token string. The comparison reads
      only the logits.
    * ``ignore_eos=True``: the HF reference decodes exactly ``output_length``
      tokens, so the vLLM run must not stop early on an end-of-sequence token.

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
                f"Got {len(completion.logprobs)} logprob steps, expected "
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


def _reference_config(model_path: str):
    """Return the HF config for the reference, with BF16 as the reference dtype.

    The checkpoint stores FP32 weights and the engine serves BF16, so the
    same-dtype reference must be BF16 (``get_cached_reference_goldens`` reads
    ``torch_dtype``). The checkpoint's ``auto_map`` names a remote-code file
    that the checkpoint does not ship; ``use_native_hf_classes`` makes the
    reference loader pick the transformers built-in ``HyperCLOVAXForCausalLM``.
    """
    from transformers import AutoConfig

    config = use_native_hf_classes(AutoConfig.from_pretrained(model_path))
    config.torch_dtype = torch.bfloat16
    if hasattr(config, "dtype"):
        config.dtype = torch.bfloat16
    return config


# Batch 1 and batch 4 at a 2,048-token model length with the short prompts
# (full prefill), and batch 4 at the 9,216-token model length with the long
# prompts (segmented prefill). Each pair compiles its own graphs.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 2048),
        (4, 2048),
        (4, LONG_SEQ_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the contributed model through vLLM and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    for name, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(name, value)

    _register_model()
    model_path = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits.
    model_config = _reference_config(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    long_context = seq_len == LONG_SEQ_LEN
    prompts = build_long_prompts(tokenizer) if long_context else PROMPTS
    # The long case prefills in 1,024-token steps (segmented prefill). The
    # short cases prefill each prompt in one step.
    max_num_batched_tokens = LONG_MAX_NUM_BATCHED_TOKENS if long_context else seq_len
    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    for prompt_ids in prompts_input_ids:
        num_tokens = len(prompt_ids[0])
        assert num_tokens + OUTPUT_LENGTH <= seq_len
        if long_context:
            assert MIN_PROMPT_TOKENS <= num_tokens <= MAX_PROMPT_TOKENS, (
                f"A reference prompt has {num_tokens} tokens, expected "
                f"{MIN_PROMPT_TOKENS} to {MAX_PROMPT_TOKENS}."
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
    # dtype="bfloat16" is model-specific: the checkpoint stores FP32 weights,
    # and the implementation computes in BF16 (the loader casts each weight).
    #
    # The two bucket lists pin compilation to the one prefill shape and the one
    # decode batch this case uses.
    llm = LLM(
        model=model_path,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [max_num_batched_tokens],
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
