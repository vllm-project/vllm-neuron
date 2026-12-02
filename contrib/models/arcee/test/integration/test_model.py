# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Arcee contrib model, served through vLLM on Neuron.

The test serves ``arcee-ai/AFM-4.5B`` with the implementation in
``contrib/models/arcee/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Long prompts and chunked prefill
--------------------------------
Each prompt has 8000 to 8192 tokens, and the engine has a 9216-token model
length (8192 prompt tokens and 1024 generated tokens). The prompts are built in
this file from fixed text and cut with the checkpoint's tokenizer (see
``_long_prompts``), so they are the same in every run.

The engine prefills in chunks of ``PREFILL_CHUNK_TOKENS`` tokens (chunked
prefill), so each prompt takes two prefill steps. ``kv_segment_size_buckets``
turns on segmented prefill: every prefill step runs the segmented-attention
branch of ``ArceeAttention.forward_prefill``, and the second step attends to
the KV cache that the first step wrote. Each case compiles one prefill graph
(4096 tokens, KV segment 4096) and one decode graph.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM registers
``ArceeForCausalLM`` itself (its Transformers backend class), and this
registration replaces that entry.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. The test stops early when ``VLLM_WORKER_MULTIPROC_METHOD`` is set
to another method. If this folder is also installed
(``pip install -e contrib/models/arcee``), its plugin entry point registers the
same implementation in every process.

Checkpoint
----------
``AFM_4_5B_CHECKPOINT`` points at a local copy of the checkpoint. Without it,
the test downloads the pinned revision (``HF_REVISION``) from the HuggingFace
hub, about 9.3 GB.

Running
-------
The engine runs at TP 4 and LNC 1 (``logical_nc_config`` 1), so it uses 4
logical NeuronCores, which are 4 physical NeuronCores, of one trn2 node. The HF
reference runs on the host CPU, in FP32 and in BF16, over two 8k-token prompts,
so allow a long timeout:

    VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/arcee/test/integration/test_model.py \\
        -v -s --timeout=14400

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence.
``create_offline_vllm_generate_fn`` wraps the vLLM ``LLM`` so that it returns
dense per-token logits, and ``multi_prompt_logit_validation`` compares the
three. Its ``result.passed`` is true when every prompt passes the two-way
check against ``TOL_MAP`` and the argmax bound, or when the aggregate
sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya check passes.
So the test also asserts ``PER_PROMPT_CHECKS`` on every prompt: the largest
L-inf and L2 errors of Neuron against FP32 must be smaller than 1.5x those of
the BF16 HF reference.
"""

import pytest
import torch

from _local_src import src_package
from arcee_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    HF_REVISION,
    MODEL_ID,
    resolve_checkpoint,
)

# Model length of every case: an 8192-token prompt and 1024 generated tokens.
MAX_MODEL_LEN = 9216

# Token count of each prompt, as the golden reference tokenizes it (with the
# BOS token). ``_long_prompts`` aims at PROMPT_TARGET_TOKENS and the test
# checks the range.
PROMPT_MIN_TOKENS = 8000
PROMPT_MAX_TOKENS = 8192
PROMPT_TARGET_TOKENS = 8160

# Prefill chunk: the largest number of tokens in one prefill step, the one
# prefill bucket and the KV segment size of segmented prefill.
PREFILL_CHUNK_TOKENS = 4096

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the template. The argmax
# (divergence) lower bound stays strict at 1e-5 — a nonzero divergence is a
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

# Single-node TP. 20 Q heads and 4 KV heads: TP 4 gives 5 Q heads and 1 KV
# head on each rank, and the decode kernel writes the new K/V itself.
TENSOR_PARALLEL_SIZE = DEVICE_TP

# The LNC degree, set explicitly. It is the 0.32.0.1.3.0 default. At LNC 1 a
# rank has 12 GiB of HBM; AFM-4.5B has about 2.3 GB of BF16 weights per rank
# at TP 4.
LOGICAL_NC_CONFIG = 1

# Deterministic results across runs.
torch.manual_seed(42)

# -----------------------------------------------------------------------------
# Fixed text of the two long prompts
# -----------------------------------------------------------------------------

# Prompt 1: a warehouse log, then a question about shelves near the start of
# the log. The answer is about 8000 tokens before the question, in the first
# prefill chunk, so the second chunk has to read it from the KV cache.
_LOG_HEADER = (
    "The warehouse log below has one line for each shelf. Each line gives the "
    "shelf number, the item on the shelf and the color of the item.\n\n"
)
_LOG_COLORS = ("red", "blue", "green", "yellow", "black", "white", "brown")
_LOG_ITEMS = (
    "lamp",
    "kettle",
    "ladder",
    "compass",
    "lantern",
    "basket",
    "barrel",
    "bucket",
    "hammer",
    "saddle",
    "teapot",
)
_LOG_LINES = 2000
_LOG_QUESTION = (
    "\n\nQuestion: List the items on shelves 3, 7, 11, 15, 19 and 23, with "
    "their colors.\nAnswer: Shelf 3 holds a"
)

# Prompt 2: a report of numbered parts that cycle through these paragraphs,
# then a request for a part-by-part summary.
_REPORT_HEADER = "A short report on the history of everyday technology.\n\n"
_REPORT_PARAGRAPHS = (
    "The printing press with movable metal type spread across Europe in the "
    "second half of the fifteenth century. Printers in many cities produced "
    "books, pamphlets and calendars in large numbers, and the price of a book "
    "fell sharply. More people learned to read, and new ideas travelled "
    "faster than ever before.",
    "Mechanical clocks first appeared in church towers, where they rang bells "
    "at fixed hours. Over the following centuries clockmakers added springs, "
    "pendulums and balance wheels. Each change made clocks smaller and more "
    "accurate, until a household could own one and a sailor could carry one "
    "to sea.",
    "The magnetic compass let sailors keep a steady course when clouds hid "
    "the sun and the stars. Together with better charts and the log line, "
    "which measured the speed of a ship, it made long voyages across open "
    "water far safer than before.",
    "Canals carried heavy goods such as coal, stone and grain before the "
    "railways were built. A single horse on a towpath could pull a barge "
    "that carried many times the load of a cart, and locks lifted the boats "
    "over hills.",
    "The steam engine changed mines, mills and transport. Early engines "
    "pumped water out of deep mines. Later engines drove looms and "
    "locomotives, and the railways joined distant towns into one market.",
    "The electric telegraph sent messages along wires in a few seconds. "
    "Operators tapped out codes of short and long signals, and news, prices "
    "and weather reports moved between cities on the same day.",
    "Electric light replaced candles and gas lamps in streets, factories and "
    "homes. Power stations were built near rivers and coal fields, and "
    "copper lines carried the current to the buildings that used it.",
    "Refrigeration kept food fresh for weeks instead of days. Ships with "
    "cold holds carried meat and fruit across oceans, and later a small "
    "machine in the kitchen did the same work for a single family.",
)
_REPORT_PARTS = 240
_REPORT_REQUEST = (
    "\n\nA summary of the report above, part by part, one sentence for each "
    "part:\nPart 1:"
)


def _log_text() -> str:
    lines = [
        f"Shelf {i}: a {_LOG_COLORS[(3 * i) % len(_LOG_COLORS)]} "
        f"{_LOG_ITEMS[(5 * i) % len(_LOG_ITEMS)]}.\n"
        for i in range(1, _LOG_LINES + 1)
    ]
    return _LOG_HEADER + "".join(lines)


def _report_text() -> str:
    parts = [
        f"Part {n}. {_REPORT_PARAGRAPHS[(n - 1) % len(_REPORT_PARAGRAPHS)]}\n\n"
        for n in range(1, _REPORT_PARTS + 1)
    ]
    return _REPORT_HEADER + "".join(parts)


def _num_prompt_tokens(tokenizer, prompt: str) -> int:
    """Token count of ``prompt``, tokenized as the golden reference does."""
    ids = tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)
    return ids["input_ids"].shape[1]


def _fit_prompt(tokenizer, body: str, ending: str) -> str:
    """Cut ``body`` so that ``body + ending`` has about PROMPT_TARGET_TOKENS tokens.

    The cut is at a token boundary, then back to the end of the last whole
    line, so the kept text ends with a whole log line or paragraph.
    """
    num_special = len(tokenizer("")["input_ids"])
    num_ending = len(tokenizer(ending, add_special_tokens=False)["input_ids"])
    budget = PROMPT_TARGET_TOKENS - num_special - num_ending
    body_ids = tokenizer(body, add_special_tokens=False)["input_ids"]
    assert len(body_ids) > budget, (
        f"The fixed text has {len(body_ids)} tokens, fewer than {budget}."
    )
    kept = tokenizer.decode(body_ids[:budget])
    return kept[: kept.rfind("\n")].rstrip("\n") + ending


def _long_prompts(tokenizer) -> list[str]:
    """Build the two long prompts and check their token counts."""
    prompts = [
        _fit_prompt(tokenizer, _log_text(), _LOG_QUESTION),
        _fit_prompt(tokenizer, _report_text(), _REPORT_REQUEST),
    ]
    for i, prompt in enumerate(prompts):
        n = _num_prompt_tokens(tokenizer, prompt)
        assert PROMPT_MIN_TOKENS <= n <= PROMPT_MAX_TOKENS, (
            f"Prompt {i + 1} has {n} tokens, outside "
            f"[{PROMPT_MIN_TOKENS}, {PROMPT_MAX_TOKENS}]."
        )
        assert n > PREFILL_CHUNK_TOKENS, (
            f"Prompt {i + 1} has {n} tokens and fits in one prefill chunk."
        )
    return prompts


def _require_fork_start_method() -> None:
    """Stop early unless vLLM starts its processes with ``fork``.

    The in-process registration reaches the engine core and the workers only
    by fork inheritance.
    """
    import os

    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
    if method not in (None, "", "fork"):
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}: the test registers the "
            f"model in this process, and only a forked engine core and forked "
            f"workers inherit that. Unset the variable, or set it to 'fork'."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


# The (batch_size, seq_len) pairs: batch 1 and batch 4 at a 9216-token model
# length. Batch 4 runs the same prompts as four sequences. Each pair compiles
# its own graphs.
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
        batch_size: Number of sequences in one batch. Each prompt runs as
            ``batch_size`` identical sequences.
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
    checkpoint = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for the
    # prompts. The checkpoint stores BF16 weights, so the same-dtype reference
    # is BF16.
    model_config = AutoConfig.from_pretrained(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = _long_prompts(tokenizer)
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` keys the cache on the
    # pinned revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"rev-{HF_REVISION[:12]}",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    # These token ids are what vLLM receives.
    for i, prompt_ids in enumerate(prompts_input_ids):
        n = len(prompt_ids[0])
        assert PROMPT_MIN_TOKENS <= n <= PROMPT_MAX_TOKENS, (
            f"Prompt {i + 1} has {n} reference tokens, outside "
            f"[{PROMPT_MIN_TOKENS}, {PROMPT_MAX_TOKENS}]."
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
    # Chunked prefill with max_num_batched_tokens=PREFILL_CHUNK_TOKENS splits
    # each prompt into two prefill steps. kv_segment_size_buckets selects the
    # segmented-attention prefill for every step. The bucket lists pin
    # compilation to the one prefill shape and the one decode shape of this
    # case. logical_nc_config sets the LNC degree of the engine and its
    # workers.
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=PREFILL_CHUNK_TOKENS,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        async_scheduling=False,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [PREFILL_CHUNK_TOKENS],
                "kv_segment_size_buckets": [PREFILL_CHUNK_TOKENS],
                "num_seqs_buckets": [batch_size],
            },
        },
    )
    try:
        generate_fn = create_offline_vllm_generate_fn(llm, OUTPUT_LENGTH)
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
