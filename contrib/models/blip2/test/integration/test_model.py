# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the BLIP-2 contrib model on Neuron.

The test serves ``Salesforce/blip2-opt-2.7b`` through vLLM with the
``vllm-neuron`` plugin and compares the raw per-token logits with a CPU golden
reference, in the shape of the template test in
``contrib/models/template/test/integration/test_model.py``.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py``, which loads
that folder by file location, and registers the class with vLLM's
``ModelRegistry`` before it builds the engine (option 1 of
``contrib/README.md``, "How do I register a custom model with vLLM?"). vLLM
ships its own class for ``Blip2ForConditionalGeneration``; the registration
replaces it. The registration reaches the engine core and the workers because
they are forked from this process and inherit its registry. A spawned process
would resolve vLLM's own class, so the test requires the ``fork`` start
method. With ``pip install -e contrib/models/blip2`` the plugin entry point
registers the architecture in every process instead, and the test still works.

Prompts and lengths
-------------------
Three prompts, each followed by ``OUTPUT_LENGTH`` generated tokens:

1. and 2. The two text prompts of ``PROMPTS`` (25 and 12 tokens with BOS),
   with no image. They run the OPT text decoder of the checkpoint.
3. An image prompt: ``IMAGE_QUESTION`` with one 224 x 224 picture that
   ``test/blip2_reference.py`` draws in code (``make_image``), 44 tokens.
   vLLM's BLIP-2 processor puts the 32 image tokens first, then BOS and the
   11 tokens of the question. The
   image encoder (vision tower, Q-Former, language projection) runs the image
   in one 32-token block, and the prefill merges the 32 image embeddings into
   the prompt.

Both cases configure a 2048-token model length, the ``max_position_embeddings``
of the OPT text model. ``max_num_batched_tokens`` is also 2048, so each prompt
prefills in one step. The text model has full causal attention on every layer
(no sliding window, no ALiBi, no chunked or local attention), so the test has
no long-prompt case. The longest prompt has 44 tokens; logit accuracy at
longer prompts is untested.

Golden reference
----------------
``get_cached_reference_goldens`` gets a ``compute_fn`` of
``test/blip2_reference.py``, which runs the transformers
``Blip2ForConditionalGeneration`` (eager attention) on the host CPU: its OPT
language model for a text prompt, and the whole model with the picture for the
image prompt. ``fp32_logits`` is the FP32 greedy baseline, and
``dtype_logits`` is a BF16 pass teacher-forced along the FP32 greedy sequence.
The cache key holds the SHA-256 of the picture pixels, and ``golden_variant``
keeps the key apart from goldens of other reference code.

CPU threads
-----------
vLLM forks the engine core from the test process. Torch runs its CPU threads
on GNU OpenMP, which does not survive a fork: after the parent has run a torch
op on more than one thread, a forked child that runs one waits forever for
threads that the fork did not copy. When the engine core builds its scheduler,
it processes a dummy image of the largest size to size its encoder budget, on
``OMP_NUM_THREADS`` threads. So the test process runs torch on one thread and
sets ``OMP_NUM_THREADS=1`` for vLLM's own threads (``_single_cpu_thread``),
also for the pixels of the test picture, and the reference runs in a forked
child with the default thread count (``_run_in_forked_child``).

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It is
true when every prompt passes the two-way check against ``TOL_MAP`` (no argmax
divergence and every top-K error within its bound), or when the aggregate
sigma ratio is at most 1.0, or when the aggregate Bhattacharyya check passes.
So ``TOL_MAP`` alone does not gate the test. The test also asserts that vLLM
puts the image tokens at the same positions as the reference prompt.

Running
-------
The test runs at TP 16 and LNC 1 (``logical_nc_config`` 1) on one
trn2.48xlarge: 16 of the 128 logical NeuronCores, with 12 GiB of HBM per rank
(the BF16 weights are about 7.5 GB, under 1 GB per rank). Run the test in its
own pytest process, so that no earlier test has run torch on several threads
in the process that vLLM forks:

    pytest contrib/models/blip2/test/integration/test_model.py \\
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Set ``BLIP2_CHECKPOINT_PATH`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision (about 15 GB of FP32
weights) from the Hugging Face Hub. A first run computes the references on the
host CPU and compiles the graphs, which takes longer than the vLLM and
compiler default timeouts, so the test raises them (``_COMPILE_TIMEOUTS``)
unless they are set.
"""

import importlib.util
import json
import os
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_blip2_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("blip2_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Blip2ForConditionalGeneration"

MODEL_ID = "Salesforce/blip2-opt-2.7b"
# The HF revision that the tests and the README pin. Without
# BLIP2_CHECKPOINT_PATH, the test downloads this revision and serves the local
# snapshot.
REVISION = "59a1ef6c1e5117b3f65523d1c6066825bcf315e3"
assert REVISION == _reference.REVISION

# Text model: 32 Q heads and 32 KV heads (no GQA). TP 16 gives each rank 2 Q
# heads and 2 KV heads. Vision tower: 16 heads, so encoder TP 16 gives each
# rank 1 head.
TENSOR_PARALLEL_SIZE = 16
# The LNC degree. vLLM Neuron 0.32 defaults to 1, where a rank has 12 GiB of
# HBM. The BF16 weights are under 1 GB per rank at TP 16, so LNC 1 fits. The
# test sets the degree explicitly, so that a different environment default
# does not change the setup.
LOGICAL_NC_CONFIG = 1

# The model length of both cases.
MAX_MODEL_LEN = 2048
# One prefill step holds a whole prompt.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# One image is one 32-token block of the encoder (the 32 query tokens), and
# the encoder runs one image at a time.
ENCODER_NEURON_CONFIG = {
    "tp_size": TENSOR_PARALLEL_SIZE,
    "num_encoder_input_buckets": [32],
    "encoder_attention_block_size": 32,
}

# Text prompts to validate. The reference logits come from these same prompts,
# so no expected text or logits are hard-coded here. The genome sentence
# replaces the template prompt "The color of the sky is", on which the CPU BF16
# reference of this checkpoint is itself off FP32: at the fifth generated token
# FP32 scores "It" 16.4246 and "I" 16.4216, and BF16 (ULP 0.125 there) gives
# both 16.375 and picks "I".
PROMPTS = [
    (
        "The human genome contains approximately three billion base pairs of DNA, "
        "encoding the genetic instructions for building and maintaining a human "
        "organism."
    ),
    "A short summary of the history of the printing press:",
]
# The question of the image prompt, in the BLIP-2 question-answer format. With
# "What is shown in this image?" the CPU BF16 reference of this checkpoint is
# off FP32 at the second generated token: FP32 scores " square" 14.6734 and
# " red" 14.6343, and BF16 (ULP 0.0625 there) gives both 14.625 and picks
# " red". With this question the two references agree on all 16 tokens.
IMAGE_QUESTION = "Question: What colors are in this image? Answer:"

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

# The first start compiles the 32-layer text graphs and the 39-layer encoder
# graph, and the references run first. vLLM's defaults (600 s for the engine
# start, 600 s for the compile of one graph, 300 s for one model execution)
# are too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "10800",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)

# The torch thread count of this process before ``_single_cpu_thread`` sets it
# to 1. The reference runs on this many threads in a forked child.
_REFERENCE_THREADS = torch.get_num_threads()


@pytest.fixture
def _single_cpu_thread(monkeypatch):
    """Run torch on one thread in this process, and vLLM's threads too.

    vLLM forks the engine core from this process. A forked child hangs in its
    first multi-threaded torch op once the parent has run one (GNU OpenMP does
    not survive a fork), and the engine core runs such an op when it builds
    its scheduler: it processes a dummy image of the largest size to size its
    encoder budget, on ``OMP_NUM_THREADS`` threads. This process makes the
    pixels of the test picture before the engine starts, and vLLM's front end
    processes each request image here on ``OMP_NUM_THREADS`` threads too. The
    Neuron platform sets the variable (to at most 8) when it is unset, so the
    batch-4 engine would hang after the batch-1 requests unless the variable
    is 1. Both settings are restored after the test.
    """
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(_REFERENCE_THREADS)


def _run_in_forked_child(fn):
    """Return ``fn()``, computed in a forked child on ``_REFERENCE_THREADS``.

    The child starts its own OpenMP threads, and this process starts none, so
    the engine core that vLLM forks later does not hang (``_single_cpu_thread``).
    The child saves the result with ``torch.save`` to a temporary file, and
    this process loads it.

    Raises:
        RuntimeError: If the child exits with an error. The child prints the
            traceback.
    """
    import multiprocessing
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "result.pt")

        def child():
            torch.set_num_threads(_REFERENCE_THREADS)
            torch.save(fn(), path)

        process = multiprocessing.get_context("fork").Process(target=child)
        process.start()
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(
                "The reference failed in its child process (exit code "
                f"{process.exitcode}). The traceback is above."
            )
        return torch.load(path)


def _forked_compute_fn(compute_fn):
    """Return ``compute_fn`` of ``get_cached_reference_goldens``, run in a
    forked child (``_run_in_forked_child``)."""

    def forked(model_checkpoint, dtype, output_length, prompts, tokenizer):
        return _run_in_forked_child(
            lambda: compute_fn(
                model_checkpoint, dtype, output_length, prompts, tokenizer
            )
        )

    return forked


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``Blip2ForConditionalGeneration`` class, which
    has no ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r}), or install "
            "the folder with pip install -e contrib/models/blip2."
        )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    The plugin's ``create_offline_vllm_generate_fn`` requests
    ``tokenizer.vocab_size`` logprobs and sizes each row from the largest id it
    gets back. The tokenizer has 50,266 ids (with ``<image>``), and the LM head
    scores 50,304, so each step would return rows of different lengths. This
    function requests all ``vocab_size`` ids and builds each row with that
    length, the width of the reference. An id above the tokenizer has no token
    text, so the request skips the detokenization (``detokenize=False``). The
    function always decodes ``output_length`` tokens (``ignore_eos``), as the
    reference does: the checkpoint's EOS is the newline token, which a short
    answer reaches.

    For the image prompt it sends the prompt ids without the image tokens and
    the picture; vLLM inserts the image tokens again, and the function checks
    that the resulting ids are the reference ids. A teacher-forced re-entry
    appends tokens after the prompt, and the function sends them after the
    prompt ids.

    Returns:
        ``generate_fn(input_ids, multimodal_inputs=None) -> (logits,
        sampled_token_ids)``. ``logits`` has the shape
        ``[output_length, num_prompts, vocab_size]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(
        input_ids: list[list[int]], multimodal_inputs: list[dict] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = []
        for i, ids in enumerate(input_ids):
            mm = multimodal_inputs[i] if multimodal_inputs is not None else None
            if mm is None:
                prompts.append(TokensPrompt(prompt_token_ids=list(ids)))
                continue
            expanded = mm["expanded_ids"]
            assert list(ids[: len(expanded)]) == expanded
            prompts.append(
                TokensPrompt(
                    prompt_token_ids=mm["collapsed_ids"] + list(ids[len(expanded) :]),
                    multi_modal_data={"image": mm["image"]},
                )
            )
        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            ignore_eos=True,
            logprobs=vocab_size,
            detokenize=False,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output, ids in zip(outputs, input_ids):
            assert list(output.prompt_token_ids) == list(ids), (
                "vLLM's prompt ids differ from the reference prompt ids. Check "
                "the image token insertion."
            )
            completion = output.outputs[0]
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                assert len(logprob_dict) >= vocab_size, (
                    f"Step {step} returned {len(logprob_dict)} logprobs, expected "
                    f"all {vocab_size}. Check max_logprobs=-1."
                )
                row = torch.full((vocab_size,), -float("inf"))
                token_ids = torch.tensor(list(logprob_dict.keys()))
                values = torch.tensor([lp.logprob for lp in logprob_dict.values()])
                keep = token_ids < vocab_size
                row[token_ids[keep]] = values[keep]
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# Batch 1 and batch 4 at the 2048-token model length. Batch 4 runs each prompt
# as four identical sequences. Each pair compiles its own graphs, so the list
# stays short.
@pytest.mark.integration
@pytest.mark.usefixtures("_single_cpu_thread")
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve BLIP-2 through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
    from transformers import AutoTokenizer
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
    ModelRegistry.register_model(
        ARCHITECTURE, _local_src.load().Blip2ForConditionalGeneration
    )

    model_path = _reference.resolve_checkpoint_dir()
    with open(os.path.join(model_path, "config.json")) as f:
        config = json.load(f)
    assert config["architectures"] == [ARCHITECTURE]
    assert config["num_query_tokens"] == _reference.NUM_QUERY_TOKENS
    # The goldens take their target dtype from this config. The checkpoint
    # stores FP32 weights, and the engine serves BF16.
    model_config = SimpleNamespace(torch_dtype=torch.bfloat16)
    vocab_size = config["text_config"]["vocab_size"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    image = _reference.make_image()
    collapsed_ids = list(tokenizer(IMAGE_QUESTION)["input_ids"])
    assert collapsed_ids[0] == _reference.BOS_TOKEN_ID
    image_ids = _reference.expand_prompt(collapsed_ids)
    items = [{"ids": tokenizer(prompt)["input_ids"]} for prompt in PROMPTS]
    items.append(
        {"ids": image_ids, "pixel_values": _reference.pixel_values(model_path, image)}
    )
    # The cache key: a text prompt is keyed by its text, the image prompt by
    # its text and the SHA-256 of the picture pixels.
    prompt_keys = list(PROMPTS) + [
        f"{IMAGE_QUESTION} [image sha256 {_reference.image_digest(image)}]"
    ]

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompt_keys,
        output_length=OUTPUT_LENGTH,
        compute_fn=_forked_compute_fn(_reference.make_compute_fn(items)),
        golden_variant=f"blip2_hf_text_and_image_rev-{REVISION}",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    assert prompts_input_ids == [[list(item["ids"])] for item in items], (
        "The cached goldens hold other prompt ids. Change golden_variant."
    )
    for index, prompt_ids in enumerate(prompts_input_ids):
        print(f"Prompt {index + 1}: {len(prompt_ids[0])} tokens")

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
    # ``dtype="bfloat16"`` is model-specific: the checkpoint stores FP32
    # weights, the implementation supports only the BF16 served dtype, and its
    # weight load casts each tensor to it.
    #
    # The bucket lists pin compilation to the shapes this case uses: one
    # 2048-token prefill, one decode batch size, and one 32-token encoder block.
    llm = LLM(
        model=model_path,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        limit_mm_per_prompt={"image": 1},
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [MAX_NUM_BATCHED_TOKENS],
                "num_seqs_buckets": [batch_size],
            },
            "encoder_neuron_config": ENCODER_NEURON_CONFIG,
        },
    )
    try:
        generate_fn = _full_vocab_generate_fn(llm, OUTPUT_LENGTH, vocab_size)
        image_inputs = {
            "image": image,
            "collapsed_ids": collapsed_ids,
            "expanded_ids": image_ids,
        }
        result = multi_prompt_logit_validation(
            prompts_input_ids=prompts_input_ids,
            generate_fn=generate_fn,
            prompts_expected_logits=cached_goldens["dtype_logits"],
            prompts_baseline_logits=cached_goldens["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=batch_size,
            tol_map=TOL_MAP,
            prompts_multimodal_inputs=[None] * len(PROMPTS) + [[image_inputs]],
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
