# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Idefics3 contrib model on Neuron.

The test serves ``HuggingFaceM4/Idefics3-8B-Llama3`` through vLLM with the
``vllm-neuron`` plugin and compares the raw per-token logits with a CPU
golden reference, in the shape of the template test in
``contrib/models/template/test/integration/test_model.py``.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py``, which loads
that folder by file location, and registers the class with vLLM's
``ModelRegistry`` before it builds the engine (option 1 of
``contrib/README.md``, "How do I register a custom model with vLLM?"). vLLM
ships its own class for ``Idefics3ForConditionalGeneration``; the
registration replaces it. The registration reaches the engine core and the
workers because they are forked from this process and inherit its registry.
A spawned process would resolve vLLM's own class, so the test requires the
``fork`` start method.

Prompts and lengths
-------------------
Three prompts, each followed by ``OUTPUT_LENGTH`` generated tokens:

1. and 2. The two short text prompts of ``PROMPTS`` (7 and 12 tokens).
3. An image prompt: the chat-template text of one user turn with one image
   and ``IMAGE_QUESTION``, and the 728 x 728 picture that
   ``idefics3_reference.make_image`` draws in code. The image processor
   (``size={"longest_edge": 728}``) cuts it into 2 x 2 tiles of 364 x 364 and
   one global tile, and vLLM's processor expands the one ``<image>`` of the
   prompt to the 5 x 169 = 845 image tokens and the tile tags (904 prompt
   tokens). The vision encoder runs the 5 tiles in one 5408-patch bucket (8
   tiles, 3 of them padding), and the prefill merges the image tokens into
   the prompt.

Both cases use a 2048-token model length. ``max_num_batched_tokens`` is also
2048, so each prompt prefills in one step and segmented prefill stays off. The
text decoder has full causal attention on every layer, with no sliding window,
no ALiBi and no chunked or local attention, so the test has no long-prompt
case. The longest prompt has 904 tokens; logit accuracy at longer prompts is
untested.

Golden reference
----------------
``get_cached_reference_goldens`` gets a ``compute_fn`` of this file, which runs
the transformers ``Idefics3ForConditionalGeneration`` of the pinned checkpoint
on the host CPU (``idefics3_reference.compute_goldens``). ``fp32_logits`` is
the FP32 greedy baseline, and ``dtype_logits`` is a BF16 pass teacher-forced
along the FP32 greedy sequence. The image prompt gets the pixels of the
checkpoint's processor, the same pixels that vLLM's processor gives the model.
Both reference passes compute the patch position coordinates of the vision
embeddings in FP32; ``idefics3_reference`` explains why. The cache key holds
the SHA-256 of the picture, and ``golden_variant`` keeps the key apart from
goldens of other reference code.

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It is
true when every prompt passes the two-way check against ``TOL_MAP``, or when
the aggregate sigma ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes. The generate function also asserts that vLLM expands the image
placeholder to the token ids of the reference prompt.

CPU threads
-----------
vLLM forks the engine core from the test process. Torch runs its CPU threads
on GNU OpenMP, which does not survive a fork: after the parent has run a torch
op on more than one thread, a forked child that runs one waits forever for
threads that the fork did not copy. When the engine core builds its scheduler,
it processes a dummy image of the largest size through the HF processor to
size its encoder budget, on ``OMP_NUM_THREADS`` threads. So the test process
runs torch on one thread and sets ``OMP_NUM_THREADS=1`` for vLLM's own threads
(``_single_cpu_thread``), and the reference runs in a forked child with the
default thread count (``_run_in_forked_child``).

Running
-------
The test runs at TP 16 and LNC 2 (``logical_nc_config`` 2) on one
trn2.48xlarge: 16 of the 64 logical NeuronCores, which are 32 physical
NeuronCores, with 24 GiB of HBM per rank. The vision encoder runs at encoder
TP 4 x encoder DP 4 on the same 16 ranks. Run the test in its own pytest
process, so that no earlier test has run torch on several threads in the
process that vLLM forks:

    pytest contrib/models/idefics3/test/integration/test_model.py \
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Set ``IDEFICS3_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision (about 17 GB) from the
HuggingFace Hub. A first run computes the references on the host CPU (FP32
and BF16 passes of the 8B model) and compiles the graphs, which takes longer
than the vLLM and compiler default timeouts, so the test raises them
(``_COMPILE_TIMEOUTS``) unless they are set.
"""

import importlib.util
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
    name = "contrib_idefics3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("idefics3_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Idefics3ForConditionalGeneration"

MODEL_ID = "HuggingFaceM4/Idefics3-8B-Llama3"
# The HF revision that the tests and the README pin. Without
# IDEFICS3_CHECKPOINT_DIR, the test downloads this revision and serves the
# local snapshot.
REVISION = "fddb4ff79181e55a994674777e06cd5456ce3dc3"
assert (MODEL_ID, REVISION) == (_reference.MODEL_ID, _reference.REVISION)

# Text decoder: 32 Q heads and 8 KV heads. TP 16 gives each rank 2 Q heads and
# 1 KV head, and 2 ranks share each KV head. Vision encoder: 16 heads at
# encoder TP 4, 4 on each rank.
TENSOR_PARALLEL_SIZE = 16
# The LNC degree, set explicitly: vLLM Neuron 0.32 defaults to 1. At LNC 2 a
# rank has 2 physical NeuronCores and 24 GiB of HBM; the BF16 weights are
# 17 GB, about 1.1 GB per rank at TP 16. The encoder DP groups have a rank
# stride of 4.
LOGICAL_NC_CONFIG = 2

# The model length of both cases.
MAX_MODEL_LEN = 2048
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# The vision encoder holds one 364 x 364 tile (676 patches) in each attention
# block. One bucket of 8 tiles holds the 5 tiles of the test image, at encoder
# TP 4 x encoder DP 4 (2 tiles on each encoder DP rank).
ENCODER_NEURON_CONFIG = {
    "num_encoder_input_buckets": [8 * _reference.PATCHES_PER_TILE],
    "encoder_attention_block_size": _reference.PATCHES_PER_TILE,
    "tp_size": 4,
    "dp_size": 4,
}
LIMIT_MM_PER_PROMPT = {"image": 1}
MM_PROCESSOR_KWARGS = _reference.MM_PROCESSOR_KWARGS

# Text prompts to validate. The reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]
# The question of the image prompt.
IMAGE_QUESTION = "Describe the shapes in the picture."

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

# The first start compiles the 32-layer text graphs and the 27-layer encoder
# graph, and the references run first. vLLM's defaults (600 s for the engine
# start, 600 s for the compile of one graph, 300 s for one model execution)
# are too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "7200",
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
    encoder budget, on ``OMP_NUM_THREADS`` threads. vLLM's front end processes
    each request image in this process on ``OMP_NUM_THREADS`` threads too, and
    the Neuron platform sets the variable (to at most 8) when it is unset. So
    the batch-4 engine would hang after the batch-1 requests unless the
    variable is 1. The Neuron workers set it to 1 themselves. Both settings are
    restored after the test.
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


# =============================================================================
# Test helpers
# =============================================================================


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``Idefics3ForConditionalGeneration`` class,
    which has no ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r})."
        )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    The plugin's ``create_offline_vllm_generate_fn`` requests
    ``tokenizer.vocab_size`` logprobs and sizes each row from the largest id it
    gets back. The tokenizer reports 128000 base ids, and the LM head scores
    128259 ids, so each step would return rows of different lengths. This
    function requests all ``vocab_size`` ids and builds each row with that
    length, the width of the reference. The request skips the detokenization
    (``detokenize=False``), and it always decodes ``output_length`` tokens
    (``ignore_eos``), as the reference does.

    For the image prompt it sends the prompt ids with the one ``<image>`` and
    the picture; vLLM expands the placeholder again, and the function checks
    that the expanded ids are the reference ids. A teacher-forced re-entry
    appends tokens after the prompt, and the function sends them after the
    placeholder ids.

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
                "the image placeholder expansion."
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


# Batch 1 and batch 4 at the 2048-token model length. Each pair compiles its
# own graphs, so the list stays short.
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
    """Serve Idefics3 through vLLM on Neuron and validate its logits.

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
        ARCHITECTURE, _local_src.load().Idefics3ForConditionalGeneration
    )

    model_path = _reference.resolve_checkpoint_dir()
    config = _reference.read_config(model_path)
    assert config["architectures"] == [ARCHITECTURE]
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    model_config = SimpleNamespace(torch_dtype=getattr(torch, config["torch_dtype"]))
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = config["text_config"]["vocab_size"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    processor = _reference.load_processor(model_path)

    image = _reference.make_image()
    image_prompt = _reference.image_prompt(processor, IMAGE_QUESTION, image)
    assert image_prompt["ids"].count(_reference.IMAGE_TOKEN_ID) == (
        _reference.IMAGE_TOKENS
    )
    items = [{"ids": tokenizer(prompt)["input_ids"]} for prompt in PROMPTS]
    items.append(image_prompt)
    # The cache key: a text prompt is keyed by its text, the image prompt by
    # its question, the processor resize and the SHA-256 of the picture.
    prompt_keys = list(PROMPTS) + [
        f"{IMAGE_QUESTION} [image sha256 {_reference.image_digest(image)}, "
        f"longest_edge {_reference.LONGEST_EDGE}]"
    ]

    # The FP32 and BF16 passes run in a forked child (``_run_in_forked_child``).
    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(items)
        return _run_in_forked_child(
            lambda: _reference.compute_goldens(
                model_checkpoint, items, output_length, dtype
            )
        )

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompt_keys,
        output_length=OUTPUT_LENGTH,
        compute_fn=compute_fn,
        golden_variant="idefics3_hf_fp32_patch_positions_text_and_image",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    assert prompts_input_ids == [[list(item["ids"])] for item in items], (
        "The cached goldens hold other prompt ids. Change golden_variant."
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
    # The bucket lists pin compilation to the shapes this case uses: one
    # 2048-token prefill, one decode batch size, and one 8-tile vision encoder
    # bucket.
    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        limit_mm_per_prompt=LIMIT_MM_PER_PROMPT,
        mm_processor_kwargs=MM_PROCESSOR_KWARGS,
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
            "collapsed_ids": image_prompt["collapsed_ids"],
            "expanded_ids": image_prompt["ids"],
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
