# SPDX-License-Identifier: Apache-2.0
"""Integration test for the Falcon contrib model, served through vLLM on Neuron.

The test serves ``tiiuae/falcon-40b`` with the implementation in
``contrib/models/falcon/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``, "How do I register a
custom model with vLLM?"). It loads the factory straight out of this folder,
through ``test/_local_src.py``. vLLM ships its own ``FalconForCausalLM``, so the
registration replaces the built-in entry.

The registration reaches vLLM's engine-core and worker processes by
inheritance: the offline ``LLM(...)`` path starts them with the ``fork`` start
method, so they inherit this process's ``sys.modules`` and the populated
``ModelRegistry``. ``_require_fork_start_method`` stops the test if
``VLLM_WORKER_MULTIPROC_METHOD`` selects another method. If this folder is also
installed (``pip install -e contrib/models/falcon``), its plugin entry point
registers the same implementation in every process.

Checkpoint
----------
``FALCON_CHECKPOINT_PATH`` points at a local copy of the checkpoint. Without
it, the test downloads the JSON and safetensors files of the pinned revision
(``HF_REVISION`` in ``test/falcon_test_utils.py``) from the HuggingFace Hub,
about 84 GB.

Running
-------
The configuration runs on one trn2.48xlarge node: TP 32 at LNC 1 uses 32 of
its 128 logical NeuronCores. The HF FP32 and BF16 references of the two
prompts run on the host CPU first, which takes a while:

    pytest contrib/models/falcon/test/integration/test_model.py \\
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Context
-------
Each case serves a 2048-token model length, the ``max_position_embeddings``
of the checkpoint. The test builds two prompts from fixed text, cuts them to
1990 tokens with the checkpoint's tokenizer, and checks that each has 1950 to
2032 tokens, so a prompt and its 16 decoded tokens fill at least 1966 of the
2048 positions.
``max_num_batched_tokens`` equals the model length, so each prompt is
prefilled in one step on the full-prefill path, and decode reads the KV cache
of the whole prompt.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``create_offline_vllm_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits, and
``multi_prompt_logit_validation`` compares the two. ``result.passed`` is true
when every prompt is within ``TOL_MAP``, or when an aggregate check passes
(``agg_sigma_ratio`` at most 1.0, or ``agg_bc``). The test therefore also
asserts the per-prompt checks ``PER_PROMPT_CHECKS`` for every prompt.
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
    name = "contrib_falcon_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("falcon_test_utils")

# The model length of both cases: max_position_embeddings of the checkpoint.
MAX_MODEL_LEN = 2048

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The prompts are cut to PROMPT_TOKENS tokens with the checkpoint's tokenizer.
# get_cached_reference_goldens tokenizes the cut text again, and that count
# must stay in [MIN_PROMPT_TOKENS, MAX_PROMPT_TOKENS], so that a prompt and
# its decoded tokens fit in MAX_MODEL_LEN.
PROMPT_TOKENS = 1990
MIN_PROMPT_TOKENS = 1950
MAX_PROMPT_TOKENS = MAX_MODEL_LEN - OUTPUT_LENGTH

# 128 Q heads and 8 KV heads: TP 32 gives 4 Q heads and 1 KV head per rank
# (each KV head is on 4 ranks). One trn2.48xlarge node, LNC 1.
TENSOR_PARALLEL_SIZE = 32
LOGICAL_NC_CONFIG = 1

# The bf16 dense-golden tolerance map of the contrib template. The argmax
# (divergence) lower bound stays strict at 1e-5: a nonzero divergence is a real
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

_TEAMS = ("north", "river", "harbor", "valley", "summit", "forest", "canyon", "meadow")
_ITEMS = (
    "pump",
    "valve",
    "boiler",
    "conveyor",
    "generator",
    "compressor",
    "filter",
    "turbine",
    "crane",
    "heat exchanger",
)
_PLACES = (
    "hall A",
    "hall B",
    "the east yard",
    "the west yard",
    "the loading dock",
    "the north tunnel",
    "the main tower",
    "the old mill",
    "the pump house",
)
_VERDICTS = (
    "which is within the normal range",
    "so a follow-up check was planned",
    "and the part was replaced the same day",
    "which matched the previous reading",
    "so the unit was taken out of service",
    "and no action was needed",
)
_CITIES = (
    "Arlen",
    "Bexley",
    "Corvin",
    "Dunmore",
    "Elsworth",
    "Fairhaven",
    "Glenrock",
    "Harwick",
    "Islay",
    "Jarrow",
    "Kelso",
    "Lindale",
    "Marston",
)
_RIVERS = (
    "Ness",
    "Tamar",
    "Avon",
    "Calder",
    "Wye",
    "Eden",
    "Tees",
    "Ouse",
    "Severn",
    "Lune",
    "Exe",
)
_FEATURES = (
    "bridge",
    "library",
    "market hall",
    "harbor wall",
    "clock tower",
    "observatory",
    "cathedral",
)
_BUILDERS = (
    "a guild of masons",
    "the city council",
    "a shipping company",
    "a group of farmers",
    "a local bishop",
    "an engineering school",
)
_KNOWN = (
    "its long stone arches",
    "a collection of old maps",
    "a weekly fish market",
    "the storms it has survived",
    "a bell that rings every hour",
    "the clear view of the night sky",
    "its painted ceiling",
)


def _maintenance_log(i: int) -> str:
    return (
        f"Entry {i + 1}: on day {(i * 37) % 365 + 1}, the {_TEAMS[i % 8]} team "
        f"inspected the {_ITEMS[(i * 3) % 10]} in {_PLACES[(i * 5) % 9]}. The "
        f"reading was {(i * 7919) % 900 + 100} units, {_VERDICTS[(i * 7) % 6]}. "
    )


def _city_notes(i: int) -> str:
    return (
        f"{_CITIES[i % 13]} (record {i + 1}) lies on the river "
        f"{_RIVERS[(i * 4) % 11]} and had about {(i * 104729) % 90000 + 10000} "
        f"residents in {1700 + (i * 13) % 300}. Its {_FEATURES[(i * 3) % 7]} "
        f"was built by {_BUILDERS[(i * 5) % 6]} and is known for "
        f"{_KNOWN[(i * 2) % 7]}. "
    )


def _long_prompts(tokenizer) -> list[str]:
    """Return the two prompts: fixed text cut to PROMPT_TOKENS tokens.

    The text is the same on every run (no randomness). Cutting with the
    checkpoint's own tokenizer makes the token count independent of how many
    characters a token holds.
    """
    prompts = []
    for header, line in (
        (
            "Maintenance log of the water works, one entry per inspection.\n\n",
            _maintenance_log,
        ),
        ("Notes on towns of the river country, one record per town.\n\n", _city_notes),
    ):
        text = header + "".join(line(i) for i in range(200))
        ids = tokenizer(text)["input_ids"]
        assert len(ids) > PROMPT_TOKENS, f"The fixed text has only {len(ids)} tokens."
        prompts.append(tokenizer.decode(ids[:PROMPT_TOKENS]))
    return prompts


# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Stop unless the engine processes inherit the registration by fork."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method}: the in-process registration "
            "reaches the engine core and the workers only through fork. Unset the "
            "variable, or install the folder (pip install -e contrib/models/falcon)."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        utils.ARCHITECTURE, _local_src.load().FalconForCausalLM
    )


# The (batch_size, seq_len) pairs. Batch 1 and batch 4 run the same prompts
# (batch 4 runs four copies of each prompt). Each pair compiles its own graphs.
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

    from transformers import AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        create_offline_vllm_generate_fn,
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    _register_model()
    checkpoint = utils.resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for the
    # prompts. The checkpoint stores BF16 weights, so the same-dtype reference
    # is BF16. The transformers FalconConfig and FalconForCausalLM load the
    # checkpoint; the remote code of its auto_map is not used.
    model_config = utils.hf_config(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = _long_prompts(tokenizer)
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` keys the cache on the
    # pinned revision and on the reference loader.
    cached_goldens = get_cached_reference_goldens(
        model_id=utils.MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"transformers-sdpa-rev-{utils.HF_REVISION[:12]}",
        model_loader=utils.reference_loader,
    )

    # The goldens tokenize the prompt strings again. Check that count.
    prompt_lengths = [len(prompt[0]) for prompt in cached_goldens["input_ids"]]
    for length in prompt_lengths:
        assert MIN_PROMPT_TOKENS <= length <= MAX_PROMPT_TOKENS, (
            f"Prompt lengths {prompt_lengths} are not all in "
            f"[{MIN_PROMPT_TOKENS}, {MAX_PROMPT_TOKENS}]."
        )
    print(f"Prompt lengths: {prompt_lengths}")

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
    # max_num_batched_tokens equals the model length, so a whole prompt is
    # prefilled in one step (the full-prefill path; segmented prefill stays
    # off). The two bucket lists pin compilation to the one prefill shape and
    # the one decode batch this case uses. logical_nc_config sets the LNC degree
    # of the run, whatever NEURON_LOGICAL_NC_CONFIG the environment holds.
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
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
        generate_fn = create_offline_vllm_generate_fn(llm, OUTPUT_LENGTH)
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
