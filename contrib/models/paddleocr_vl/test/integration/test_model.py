# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the PaddleOCR-VL contrib model on Neuron.

The test serves ``PaddlePaddle/PaddleOCR-VL-1.6`` through vLLM with the
``vllm-neuron`` plugin and compares the raw per-token logits with a
HuggingFace golden reference, as ``contrib/models/template`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py``, which loads
that folder by file location, and registers the class with vLLM's
``ModelRegistry`` before it builds the engine (option 1 of
``contrib/README.md``, "How do I register a custom model with vLLM?"). vLLM
ships its own class for ``PaddleOCRVLForConditionalGeneration``; the
registration replaces it. The registration reaches the engine core and the
workers because they are forked from this process and inherit its registry. A
spawned process would resolve vLLM's own class, so the test requires the
``fork`` start method.

Prompts
-------
Three prompts, all built in this file and in ``test/paddleocr_vl_reference.py``:

1. ``"The color of the sky is"`` (text, no chat template).
2. ``"A short summary of the history of the printing press:"`` (text).
3. An OCR request in the checkpoint's chat format: the 448 x 448 test page
   of ``paddleocr_vl_reference.make_ocr_image`` (two lines of text drawn in
   code) and the task prompt ``"OCR:"``. The processor keeps the size, so the
   vision encoder runs 32 x 32 = 1024 patches in one 1024-row block and the
   prompt has 256 image tokens and ``OCR_PROMPT_TOKENS`` tokens in all.

With the 16 generated tokens the OCR prompt reaches a context of
``OCR_PROMPT_TOKENS + 16`` tokens at the model length of 2048. Longer contexts
are untested. Each prompt prefills in one step: ``max_num_batched_tokens``
equals the model length, so segmented prefill is off.

Golden reference
----------------
``get_cached_reference_goldens`` caches the reference logits, which a
``compute_fn`` of this file computes on the host CPU with the transformers
``PaddleOCRVLForConditionalGeneration``. Its loader unties the LM head and
sets the half-pixel position grid of the checkpoint's own code (see
``test/paddleocr_vl_reference.py``). ``fp32_logits`` is the FP32 greedy
baseline, and ``dtype_logits`` is a BF16 pass teacher-forced along the FP32
greedy sequence. The cache key holds the SHA-256 of the page pixels, and
``golden_variant`` keeps the key apart from other references.

CPU threads
-----------
vLLM forks the engine core from the test process. Torch runs its CPU threads
on GNU OpenMP, which does not survive a fork: after the parent has run a torch
op on more than one thread, a forked child that runs one waits forever for
threads that the fork did not copy. At startup the engine core processes a
dummy image of the largest size to size its encoder budget, on
``OMP_NUM_THREADS`` threads. So the test process runs torch on one thread and
sets ``OMP_NUM_THREADS=1`` for vLLM's own threads (``_single_cpu_thread``),
and the HF reference runs in a forked child with the default thread count
(``_run_in_forked_child``).

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It is
true when every prompt passes the two-way check against ``TOL_MAP``, or when
the aggregate sigma ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes. Because that can pass on the aggregate alone, the test then
asserts the per-prompt FP32 checks of ``PER_PROMPT_CHECKS`` for every prompt.
Its ``generate_fn`` also asserts that vLLM expands the image placeholder to the
token ids of the HF processor.

Running
-------
The test needs 8 NeuronCores at LNC 1 on one trn2.48xlarge. Run it in its
own pytest process, so that no earlier test has run torch on several threads
in the process that vLLM forks:

    pytest contrib/models/paddleocr_vl/test/integration/test_model.py \
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Set ``PADDLEOCR_VL_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision (about 1.9 GB) from the
HuggingFace Hub. A first run computes the HF references on the host CPU and
compiles the graphs, which can take longer than the vLLM and compiler default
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
    name = "contrib_paddleocr_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("paddleocr_vl_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "PaddleOCRVLForConditionalGeneration"

MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.6"
# The HF revision that the tests and the README pin. Without
# PADDLEOCR_VL_CHECKPOINT_DIR, the test downloads this revision and serves the
# local snapshot.
REVISION = "132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd"

# Text decoder: 16 Q heads and 2 KV heads. TP 8 gives each rank 2 Q heads and
# 1 KV head (each KV head on 4 ranks). The vision encoder runs at encoder DP 8
# (encoder TP 1): each rank encodes one 1024-row block with all 16 heads.
TENSOR_PARALLEL_SIZE = 8
# The LNC degree. vLLM Neuron 0.32 defaults to 1, but a Kubernetes device
# plugin can set NEURON_LOGICAL_NC_CONFIG=2, so the test sets it explicitly.
# At LNC 1 each rank has one physical NeuronCore and 12 GiB of HBM. The BF16
# weights take about 1.0 GB per rank: one eighth of the text decoder (0.93 GB
# in all) and the full vision encoder and projector (0.88 GB) on every rank.
LOGICAL_NC_CONFIG = 1

# The model length of both cases. The checkpoint's max_position_embeddings is
# 131072; contexts above the OCR prompt plus the generated tokens are untested.
MAX_MODEL_LEN = 2048
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# One image takes one 1024-row encoder block. The 8192-row bucket compiles one
# encoder graph of 8 blocks, one on each encoder DP rank.
VISION_BLOCK = 1024
ENCODER_NEURON_CONFIG = {
    "num_encoder_input_buckets": [8 * VISION_BLOCK],
    "encoder_attention_block_size": VISION_BLOCK,
}

TEXT_PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]
# The tokens of the OCR prompt: the chat template, 256 image tokens and the
# task prompt.
OCR_PROMPT_TOKENS = 269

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

# Per-prompt checks of the three-way validation. Each one is true for a prompt
# when the largest Neuron error against FP32 is below 1.5x the largest CPU
# BF16 error against FP32 for the same prompt (L-inf and L2).
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# The first start compiles the graphs and computes the HF references, and
# vLLM's defaults (600 s for the engine start, 600 s for the compile of one
# graph, 300 s for one model execution) can be too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)

# The torch thread count of this process before ``_single_cpu_thread`` sets it
# to 1. The HF reference runs on this many threads in a forked child.
_REFERENCE_THREADS = torch.get_num_threads()


@pytest.fixture
def _single_cpu_thread(monkeypatch):
    """Run torch on one thread in this process, and vLLM's threads too.

    vLLM forks the engine core from this process. A forked child hangs in its
    first multi-threaded torch op once the parent has run one (GNU OpenMP does
    not survive a fork), and the engine core runs such an op at startup: it
    processes a dummy image of the largest size on ``OMP_NUM_THREADS``
    threads. vLLM's front end processes each request image in this process on
    ``OMP_NUM_THREADS`` threads too, and the Neuron platform sets the variable
    (to at most 8) when it is unset. So the batch-4 engine would hang after the
    batch-1 requests unless the variable is 1. The Neuron workers set it to 1
    themselves. Both settings are restored after the test.
    """
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(_REFERENCE_THREADS)


# =============================================================================
# Golden reference
# =============================================================================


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
                "The HF reference failed in its child process (exit code "
                f"{process.exitcode}). The traceback is above."
            )
        return torch.load(path)


def _make_compute_fn(inputs: list[dict]):
    """Return the ``compute_fn`` of ``get_cached_reference_goldens``.

    The HF passes run in a forked child (``_run_in_forked_child``).

    Args:
        inputs: One processor output per prompt (``input_ids`` and, for the
            OCR prompt, ``pixel_values``, ``image_grid_thw`` and
            ``mm_token_type_ids``).
    """
    import gc

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(inputs)

        def compute():
            fp32 = _reference.load_hf_model(model_checkpoint, torch.float32)
            fp32_logits = [
                _reference.hf_logits(fp32, item, output_length) for item in inputs
            ]
            del fp32
            gc.collect()
            teachers = [logits.argmax(dim=-1)[:, 0] for logits in fp32_logits]
            target = _reference.load_hf_model(model_checkpoint, dtype)
            dtype_logits = [
                _reference.hf_logits(target, item, output_length, teacher=teacher)
                for item, teacher in zip(inputs, teachers)
            ]
            del target
            gc.collect()
            return {
                "input_ids": [item["input_ids"].tolist() for item in inputs],
                "fp32_logits": fp32_logits,
                "dtype_logits": dtype_logits,
            }

        return _run_in_forked_child(compute)

    return compute_fn


# =============================================================================
# Test helpers
# =============================================================================


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``PaddleOCRVLForConditionalGeneration`` class,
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
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    The plugin's ``create_offline_vllm_generate_fn`` requests
    ``tokenizer.vocab_size`` logprobs and sends text prompts only. This
    function requests all ``vocab_size`` ids of the model and builds each row
    with that length, the width of the HF reference. It also sends the image of
    the OCR prompt: it collapses the image token run of the HF prompt ids to
    one token, vLLM expands it again, and the function checks that the
    expanded ids are the HF ids.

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
            else:
                prompts.append(
                    TokensPrompt(
                        prompt_token_ids=_reference.collapse_image_runs(list(ids)),
                        multi_modal_data={"image": mm["image"]},
                    )
                )
        sampling_params = SamplingParams(
            temperature=0, max_tokens=output_length, logprobs=vocab_size
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output, ids in zip(outputs, input_ids):
            assert list(output.prompt_token_ids) == list(ids), (
                "vLLM's prompt ids differ from the HF prompt ids. Check the "
                "image placeholder expansion."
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
    """Serve PaddleOCR-VL through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
    from transformers import AutoConfig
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
        ARCHITECTURE, _local_src.load().PaddleOCRVLForConditionalGeneration
    )

    model_path = _reference.resolve_checkpoint_dir()
    model_config = AutoConfig.from_pretrained(model_path)
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = model_config.text_config.vocab_size
    processor = _reference.load_processor(model_path)
    tokenizer = processor.tokenizer

    page = _reference.make_ocr_image()
    ocr_inputs = _reference.chat_inputs(processor, _reference.OCR_INSTRUCTION, page)
    ocr_ids = ocr_inputs["input_ids"][0].tolist()
    assert ocr_ids.count(_reference.IMAGE_TOKEN_ID) == _reference.IMAGE_TOKENS
    assert len(ocr_ids) == OCR_PROMPT_TOKENS
    inputs = [_reference.text_inputs(tokenizer, p) for p in TEXT_PROMPTS]
    inputs.append(ocr_inputs)
    # The cache key: a text prompt is keyed by its text, the OCR prompt by its
    # instruction and the SHA-256 of the page pixels.
    prompt_keys = TEXT_PROMPTS + [
        f"{_reference.OCR_INSTRUCTION} [page sha256 {_reference.image_digest(page)}]"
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
        compute_fn=_make_compute_fn(inputs),
        golden_variant="paddleocr_vl_untied_head_half_pixel_grid",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    assert prompts_input_ids == [item["input_ids"].tolist() for item in inputs], (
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
    # 2048-token prefill, one decode batch size, and one 8-block vision
    # encoder graph. max_pixels caps an image at 1024 patches, one encoder
    # block.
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
        mm_processor_kwargs={"max_pixels": _reference.MAX_PIXELS},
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
        result = multi_prompt_logit_validation(
            prompts_input_ids=prompts_input_ids,
            generate_fn=generate_fn,
            prompts_expected_logits=cached_goldens["dtype_logits"],
            prompts_baseline_logits=cached_goldens["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=batch_size,
            tol_map=TOL_MAP,
            prompts_multimodal_inputs=[None] * len(TEXT_PROMPTS) + [[{"image": page}]],
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
        n_prompts = len(result.per_prompt_results)
        assert n_prompts == len(inputs)
        for check in PER_PROMPT_CHECKS:
            value = result.aggregate_metrics.get(check)
            assert value == f"{n_prompts}/{n_prompts}", (
                f"{check} is {value} for parameters: {batch_size=}, {seq_len=}"
            )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
