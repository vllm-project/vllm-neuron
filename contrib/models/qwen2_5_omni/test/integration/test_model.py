# SPDX-License-Identifier: Apache-2.0
"""Integration test for the Qwen2.5-Omni thinker contrib model on Neuron.

The test serves ``Qwen/Qwen2.5-Omni-7B`` (the thinker text decoder) through
vLLM with the ``vllm-neuron`` plugin and compares the raw per-token logits with
a HuggingFace golden reference, as ``contrib/models/template`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py``, which loads
that folder by file location, and registers the class with vLLM's
``ModelRegistry`` before it builds the engine (option 1 of
``contrib/README.md``, "How do I register a custom model with vLLM?"). vLLM
ships its own class for ``Qwen2_5OmniModel``; the registration replaces it.
The registration reaches the engine core and the workers because they are
forked from this process and inherit its registry. A spawned process would
resolve vLLM's own class, so the test requires the ``fork`` start method.

Prompts
-------
The two prompts are long documents built in this file from fixed text: a
travel journal and a Python module. Each one is cut at a line boundary to the
longest prefix that the checkpoint's tokenizer encodes in at most 8192
tokens, and the test checks that it has 8000 to 8192 tokens. The model length
is 9216 tokens, so each case reaches a context of more than 8000 tokens.

Prefill runs in 1024-token chunks (segmented prefill): an 8192-token prompt
takes 8 prefill steps, and every chunk after the first attends to the K/V of
the earlier chunks in the paged KV cache.

Golden reference
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits
on the host CPU: ``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a
BF16 pass teacher-forced along the FP32 greedy sequence. The reference model is
the HF ``Qwen2_5OmniThinkerTextModel`` with the separate thinker ``lm_head``
(``test/qwen2_5_omni_reference.py``), because the full HF thinker class also
builds the audio and vision towers. ``golden_variant`` keeps its cache key
apart from a reference of the full model.

The test asserts ``result.passed`` of ``multi_prompt_logit_validation`` and
the per-prompt FP32 checks ``PER_PROMPT_CHECKS`` for every prompt.

Running
-------
The test needs 4 NeuronCores at LNC 1 on one trn2.48xlarge:

    pytest contrib/models/qwen2_5_omni/test/integration/test_model.py \
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Set ``QWEN2_5_OMNI_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, vLLM and the reference download the checkpoint (about 22 GB) from
the HuggingFace Hub. A first run computes the HF references on the host CPU and
compiles the graphs, which takes longer than the vLLM and compiler default
timeouts, so the test raises them (``_COMPILE_TIMEOUTS``) unless they are set.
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
    name = "contrib_qwen2_5_omni_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qwen2_5_omni_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Qwen2_5OmniModel"

MODEL_ID = "Qwen/Qwen2.5-Omni-7B"
# The HF revision that the tests and the README pin.
REVISION = "ae9e1690543ffd5c0221dc27f79834d0294cba00"
# A local snapshot of REVISION, or the Hub id.
MODEL_PATH = os.environ.get("QWEN2_5_OMNI_CHECKPOINT_DIR", MODEL_ID)
# Pin the Hub id to REVISION. A local snapshot has no Hub revision, so use None.
_REVISION = REVISION if MODEL_PATH == MODEL_ID else None

# 28 Q heads and 4 KV heads. TP 4 gives each rank 7 Q heads and 1 KV head.
TENSOR_PARALLEL_SIZE = 4
# The LNC degree. vLLM Neuron 0.32 defaults to 1, but a Kubernetes device
# plugin can set NEURON_LOGICAL_NC_CONFIG=2, so the test sets it explicitly.
# At LNC 1 each rank has one physical NeuronCore and 12 GiB of HBM; the BF16
# thinker weights take about 4 GB per rank at TP 4.
LOGICAL_NC_CONFIG = 1

# Model length of both cases: room for an 8192-token prompt and up to 1024
# generated tokens. It is a multiple of the prefill chunk and of 128.
MAX_MODEL_LEN = 9216
# The prefill chunk. It is smaller than the model length and is a supported KV
# segment size, so the prefill is segmented with one 1024-token KV segment.
MAX_NUM_BATCHED_TOKENS = 1024

# Token count range of each prompt, as the reference tokenizes it.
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

# The first start compiles the 28-layer graphs and computes the HF references,
# and vLLM's defaults (600 s for the engine start, 600 s for the compile of one
# graph, 300 s for one model execution) are too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


# =============================================================================
# Long prompts
# =============================================================================

_PLACES = (
    "a fishing village",
    "a mountain pass",
    "a river delta",
    "an old market town",
    "a pine forest",
    "a limestone valley",
    "a harbor city",
    "a desert oasis",
    "a lake shore",
    "a terraced hillside",
    "a salt marsh",
    "a university town",
)
_WEATHER = (
    "clear and cold",
    "warm with a light wind",
    "grey with steady rain",
    "foggy until noon",
    "hot and dry",
    "windy with short showers",
    "mild and bright",
    "humid before a storm",
)
_SIGHTS = (
    "a stone bridge with five arches",
    "a row of wooden boats pulled onto the sand",
    "a bakery that opened before sunrise",
    "a flock of geese crossing the fields",
    "a museum of old clocks",
    "a narrow road cut into the cliff",
    "a festival with music in the square",
    "a lighthouse painted red and white",
    "a garden of herbs behind a monastery",
    "a train station with a glass roof",
    "a field of sunflowers",
    "a workshop where a man repaired bicycles",
)
_FOODS = (
    "bread with olive oil",
    "a bowl of lentil soup",
    "grilled fish and lemon",
    "rice with vegetables",
    "a plate of dumplings",
    "fresh cheese and figs",
    "noodles in a clear broth",
    "roasted potatoes and salad",
)
_THOUGHTS = (
    "The people here measure distance in hours of walking, not in kilometers.",
    "I wrote down the names of the streets so that I can find them again.",
    "A woman at the inn told me how the town changed after the new road.",
    "The map in my bag is old, and two of the villages on it no longer exist.",
    "I counted the bells at noon and lost track after the ninth one.",
    "Tomorrow I plan to leave early to avoid the heat of the afternoon.",
    "My boots are wearing thin, and I will look for a cobbler.",
    "I traded two postcards for a small book of local songs.",
)

_UNITS = ("meters", "seconds", "grams", "liters", "volts", "pixels")
_OPS = (
    ("scaled", "value * {k}"),
    ("shifted", "value + {k}"),
    ("clamped", "min(max(value, -{k}), {k})"),
    ("halved", "value / 2 + {k}"),
)


def _lcg(state: int) -> int:
    return (1103515245 * state + 12345) % 2**31


def _pick(state: int, options):
    # The high bits of the LCG state: its low bits repeat with a short period.
    return options[(state >> 16) % len(options)]


def _journal_lines(num_days: int) -> list[str]:
    """Return the lines of a travel journal, one paragraph per day."""
    lines = ["The following pages are from the travel journal of a walker.\n\n"]
    state = 7
    for day in range(1, num_days + 1):
        picks = []
        for options in (_PLACES, _WEATHER, _SIGHTS, _FOODS, _THOUGHTS):
            state = _lcg(state)
            picks.append(_pick(state, options))
        place, weather, sight, food, thought = picks
        state = _lcg(state)
        hours = (state >> 16) % 9 + 2
        lines.append(
            f"Day {day}. I reached {place} after {hours} hours on the road. "
            f"The weather was {weather}. On the way I saw {sight}. "
            f"For dinner I had {food}. {thought}\n"
        )
    return lines


def _module_lines(num_functions: int) -> list[str]:
    """Return the lines of a Python module of small conversion functions."""
    lines = ['"""Conversion helpers for sensor readings."""\n\n']
    state = 11
    for n in range(1, num_functions + 1):
        state = _lcg(state)
        unit = _pick(state, _UNITS)
        state = _lcg(state)
        verb, expr = _pick(state, _OPS)
        state = _lcg(state)
        k = (state >> 16) % 97 + 2
        lines.append(
            f"\ndef convert_{unit}_{n:04d}(readings):\n"
            f'    """Return the readings in {unit}, {verb} with the constant {k}."""\n'
            f"    result = []\n"
            f"    for value in readings:\n"
            f"        result.append({expr.format(k=k)})\n"
            f"    return result\n"
        )
    return lines


def _num_tokens(tokenizer, text: str) -> int:
    # The golden reference tokenizes each prompt with the default special
    # tokens. The Qwen2 tokenizer adds none, so this is the prompt length.
    return len(tokenizer(text)["input_ids"])


def _longest_prefix(tokenizer, lines: list[str]) -> str:
    """Join the longest prefix of ``lines`` with at most MAX_PROMPT_TOKENS tokens."""
    assert _num_tokens(tokenizer, "".join(lines)) > MAX_PROMPT_TOKENS, (
        "The source text is too short for the prompt length."
    )
    lo, hi = 1, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _num_tokens(tokenizer, "".join(lines[:mid])) <= MAX_PROMPT_TOKENS:
            lo = mid
        else:
            hi = mid - 1
    return "".join(lines[:lo])


def build_prompts(tokenizer) -> list[str]:
    """Return the two long prompts, each 8000 to 8192 tokens long."""
    prompts = [
        _longest_prefix(tokenizer, _journal_lines(400)),
        _longest_prefix(tokenizer, _module_lines(400)),
    ]
    for i, prompt in enumerate(prompts):
        num_tokens = _num_tokens(tokenizer, prompt)
        assert MIN_PROMPT_TOKENS <= num_tokens <= MAX_PROMPT_TOKENS, (
            f"Prompt {i} has {num_tokens} tokens, expected "
            f"{MIN_PROMPT_TOKENS} to {MAX_PROMPT_TOKENS}."
        )
    return prompts


# =============================================================================
# Test helpers
# =============================================================================


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``Qwen2_5OmniModel`` class, which has no
    ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r})."
        )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    The plugin's ``create_offline_vllm_generate_fn`` requests
    ``tokenizer.vocab_size`` logprobs and sizes each row from the largest id it
    gets back. The Qwen2.5-Omni tokenizer has 151,643 base tokens, and the
    model scores 152,064 ids, so each step would return a different subset and
    rows of different lengths. This function requests all ``vocab_size`` ids
    and builds each row with that length, the width of the HF reference.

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
                assert len(logprob_dict) >= vocab_size, (
                    f"Step {step} returned {len(logprob_dict)} logprobs, expected "
                    f"all {vocab_size}. Check max_logprobs=-1."
                )
                row = torch.full((vocab_size,), -float("inf"))
                ids = torch.tensor(list(logprob_dict.keys()))
                values = torch.tensor([lp.logprob for lp in logprob_dict.values()])
                keep = ids < vocab_size
                row[ids[keep]] = values[keep]
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# Batch 1 and batch 4 at the 9216-token model length. Each pair compiles its
# own graphs, so the list stays short.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the Qwen2.5-Omni thinker through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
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
    for key, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(key, value)

    # Register the contrib architecture before the engine builds the model.
    # Pass the class, not a "module:Class" string: vLLM inspects a string
    # entry by importing the module in a new subprocess, which cannot import a
    # module loaded from a file location.
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().Qwen2_5OmniModel)

    model_config = AutoConfig.from_pretrained(MODEL_PATH, revision=_REVISION)
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = model_config.thinker_config.text_config.vocab_size
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, revision=_REVISION)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = build_prompts(tokenizer)

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when MODEL_PATH points at a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=_reference.resolve_checkpoint_dir(),
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        golden_variant="thinker_text",
        model_loader=_reference.load_thinker_text_reference,
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    for ids in prompts_input_ids:
        assert MIN_PROMPT_TOKENS <= len(ids[0]) <= MAX_PROMPT_TOKENS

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
    # The bucket lists pin compilation to the shapes this case uses: one
    # 1024-token prefill chunk with a 1024-token KV segment, and one decode
    # batch size.
    llm = LLM(
        model=MODEL_PATH,
        revision=_REVISION,
        tokenizer_revision=_REVISION,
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
                "kv_segment_size_buckets": [MAX_NUM_BATCHED_TOKENS],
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
        n_prompts = len(result.per_prompt_results)
        for check in PER_PROMPT_CHECKS:
            value = result.aggregate_metrics.get(check)
            assert value == f"{n_prompts}/{n_prompts}", (
                f"{check} is {value} for parameters: {batch_size=}, {seq_len=}"
            )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
