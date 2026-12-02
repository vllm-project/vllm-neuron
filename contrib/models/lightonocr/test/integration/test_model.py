# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the LightOnOCR contrib model on Neuron.

The test serves ``lightonai/LightOnOCR-1B-1025`` through vLLM with the
``vllm-neuron`` plugin and compares the raw per-token logits with a
HuggingFace golden reference, as ``contrib/models/template`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py``, which loads
that folder by file location, and registers the class with vLLM's
``ModelRegistry`` before it builds the engine (option 1 of
``contrib/README.md``, "How do I register a custom model with vLLM?"). vLLM
ships its own class for ``LightOnOCRForConditionalGeneration``; the
registration replaces it. The registration reaches the engine core and the
workers because they are forked from this process and inherit its registry. A
spawned process would resolve vLLM's own class, so the test requires the
``fork`` start method.

Prompts
-------
Both prompts are built in this file and in ``test/lightonocr_reference.py``
from fixed text:

1. An OCR request: a document page of 1176 x 1540 pixels, drawn in code (a
   title and four paragraphs), and the instruction "Read the text in the
   image." The processor keeps the size, so the vision encoder runs 9240
   patches (84 x 110, the largest patch row count of a 1540-pixel image) in
   its 12288-row attention block, and the prompt has 2310 image tokens.
2. A short text prompt, ``TEXT_PROMPT``.

The OCR prompt has 2329 tokens, so with the 16 generated tokens the test
reaches a context of 2345 tokens at the model length of 4096. Longer contexts
are untested. Each prompt prefills in one step: ``max_num_batched_tokens``
equals the model length, so segmented prefill is off.

Golden reference
----------------
``get_cached_reference_goldens`` caches the HF reference logits, which a
``compute_fn`` of this file computes on the host CPU with the HF
``LightOnOcrForConditionalGeneration`` (the checkpoint's ``model_type`` is
"mistral3", so the auto classes resolve to other classes): ``fp32_logits`` is
the FP32 greedy baseline, and ``dtype_logits`` is a BF16 pass teacher-forced
along the FP32 greedy sequence. The cache key holds the SHA-256 of the page
pixels, and ``golden_variant`` keeps the key apart from a text-only reference.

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

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It
also asserts that vLLM expands the image placeholder to the same token ids as
the HF processor.

Running
-------
The test needs 8 NeuronCores at LNC 1 on one trn2.48xlarge:

    pytest contrib/models/lightonocr/test/integration/test_model.py \
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Set ``LIGHTONOCR_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision (about 2.3 GB) from the
HuggingFace Hub. A first run computes the HF references on the host CPU and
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
    name = "contrib_lightonocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("lightonocr_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "LightOnOCRForConditionalGeneration"

MODEL_ID = "lightonai/LightOnOCR-1B-1025"
# The HF revision that the tests and the README pin. Without
# LIGHTONOCR_CHECKPOINT_DIR, the test downloads this revision and serves the
# local snapshot.
REVISION = "7e3e7b0cb83e237e7d237af5a583a002ea632547"

# Text decoder: 16 Q heads and 8 KV heads. TP 8 gives each rank 2 Q heads and
# 1 KV head. Vision encoder: 16 heads, so encoder TP 8 gives each rank 2 heads.
TENSOR_PARALLEL_SIZE = 8
# The LNC degree. vLLM Neuron 0.32 defaults to 1, but a Kubernetes device
# plugin can set NEURON_LOGICAL_NC_CONFIG=2, so the test sets it explicitly.
# At LNC 1 each rank has one physical NeuronCore and 12 GiB of HBM; the BF16
# weights (about 2.3 GB) take about 0.3 GB per rank at TP 8.
LOGICAL_NC_CONFIG = 1

# The model length of both cases. It holds the 2329-token OCR prompt and the
# generated tokens. The checkpoint's max_position_embeddings is 8192; contexts
# above the 2345 tokens of the OCR case are untested.
MAX_MODEL_LEN = 4096
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# The vision encoder runs one image in one attention block of this many patch
# rows. A 1540 x 1540 image has 110 x 110 = 12100 patches.
VISION_BLOCK = 12288
ENCODER_NEURON_CONFIG = {
    "num_encoder_input_buckets": [VISION_BLOCK],
    "encoder_attention_block_size": VISION_BLOCK,
    "tp_size": TENSOR_PARALLEL_SIZE,
}

OCR_INSTRUCTION = "Read the text in the image."
# The page of the OCR prompt: 84 x 110 patches, 42 x 55 merged image tokens.
PAGE_IMAGE_TOKENS = 2310

# The text prompt, without an image.
TEXT_PROMPT = "The color of the sky is"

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

# The first start compiles the graphs and computes the HF references, and
# vLLM's defaults (600 s for the engine start, 600 s for the compile of one
# graph, 300 s for one model execution) are too short for that.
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


def _hf_logits(model, ids, pixel_values, image_sizes, output_length, teacher=None):
    """Run the HF model for ``output_length`` steps with its KV cache.

    The first step prefills the prompt (and the image). Each later step feeds
    the argmax of the previous step, or the ``teacher`` token when it is given.

    Returns:
        FP32 logits ``[output_length, 1, vocab]``.
    """
    kwargs = {}
    if pixel_values is not None:
        kwargs = {
            "pixel_values": pixel_values.to(model.dtype),
            "image_sizes": image_sizes,
        }
    steps = []
    with torch.inference_mode():
        out = model(
            input_ids=torch.tensor([ids]), use_cache=True, return_dict=True, **kwargs
        )
        for step in range(output_length):
            logits = out.logits[:, -1, :].float()
            steps.append(logits)
            if step == output_length - 1:
                break
            if teacher is not None:
                next_token = teacher[step].view(1, 1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)
            out = model(
                input_ids=next_token,
                past_key_values=out.past_key_values,
                use_cache=True,
                return_dict=True,
            )
    return torch.stack(steps, dim=0)


def _make_compute_fn(inputs: list[dict]):
    """Return the ``compute_fn`` of ``get_cached_reference_goldens``.

    The HF passes run in a forked child (``_run_in_forked_child``).

    Args:
        inputs: One dict per prompt with ``ids`` (the HF prompt ids) and, for
            the OCR prompt, ``pixel_values`` and ``image_sizes``.
    """
    import gc

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(inputs)

        def compute():
            fp32 = _reference.load_hf_model(model_checkpoint, torch.float32)
            fp32_logits = [
                _hf_logits(
                    fp32,
                    item["ids"],
                    item.get("pixel_values"),
                    item.get("image_sizes"),
                    output_length,
                )
                for item in inputs
            ]
            del fp32
            gc.collect()
            teachers = [logits.argmax(dim=-1)[:, 0] for logits in fp32_logits]
            target = _reference.load_hf_model(model_checkpoint, dtype)
            dtype_logits = [
                _hf_logits(
                    target,
                    item["ids"],
                    item.get("pixel_values"),
                    item.get("image_sizes"),
                    output_length,
                    teacher=teacher,
                )
                for item, teacher in zip(inputs, teachers)
            ]
            del target
            gc.collect()
            return {
                "input_ids": [[list(item["ids"])] for item in inputs],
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
    it and resolves vLLM's own ``LightOnOCRForConditionalGeneration`` class,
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
    ``tokenizer.vocab_size`` logprobs and sizes each row from the largest id it
    gets back. The Qwen3 tokenizer has 151,643 base tokens, and the model
    scores 151,936 ids, so each step would return a different subset and rows
    of different lengths. This function requests all ``vocab_size`` ids and
    builds each row with that length, the width of the HF reference. It also
    sends the image of an OCR prompt: it collapses the image token run of the
    HF prompt ids to one token, vLLM expands it again, and the function checks
    that the expanded ids are the HF ids.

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


# Batch 1 and batch 4 at the 4096-token model length. Each pair compiles its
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
    """Serve LightOnOCR through vLLM on Neuron and validate its logits.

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
        ARCHITECTURE, _local_src.load().LightOnOCRForConditionalGeneration
    )

    model_path = _reference.resolve_checkpoint_dir()
    model_config = AutoConfig.from_pretrained(model_path)
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = model_config.text_config.vocab_size
    processor = _reference.load_processor(model_path)
    tokenizer = processor.tokenizer

    page = _reference.make_page_image()
    pixel_values, image_sizes = _reference.preprocess_image(processor, page)
    page_ids = _reference.image_prompt_ids(processor, page, OCR_INSTRUCTION)
    assert page_ids.count(_reference.IMAGE_TOKEN_ID) == PAGE_IMAGE_TOKENS
    # The Qwen3 tokenizer adds no special tokens, so these are the prompt ids.
    inputs = [
        {"ids": page_ids, "pixel_values": pixel_values, "image_sizes": image_sizes},
        {"ids": tokenizer(TEXT_PROMPT)["input_ids"]},
    ]
    # The cache key: the OCR prompt is keyed by its instruction and the SHA-256
    # of the page pixels, the text prompt by its text.
    prompt_keys = [
        f"{OCR_INSTRUCTION} [page sha256 {_reference.image_digest(page)}]",
        TEXT_PROMPT,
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
        golden_variant="lightonocr_page_and_text",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    assert prompts_input_ids == [[item["ids"]] for item in inputs], (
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
    # 4096-token prefill, one decode batch size, and one 12288-patch vision
    # encoder block.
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
        result = multi_prompt_logit_validation(
            prompts_input_ids=prompts_input_ids,
            generate_fn=generate_fn,
            prompts_expected_logits=cached_goldens["dtype_logits"],
            prompts_baseline_logits=cached_goldens["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=batch_size,
            tol_map=TOL_MAP,
            prompts_multimodal_inputs=[[{"image": page}], None],
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
