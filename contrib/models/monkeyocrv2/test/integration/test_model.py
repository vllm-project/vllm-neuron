# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the MonkeyOCRv2 contrib model on Neuron.

The test serves ``zenosai/MonkeyOCRv2-B-Parsing`` through vLLM with the
``vllm-neuron`` plugin and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test loads
the factory from ``src/`` through ``test/_local_src.py`` and registers it with
vLLM's ``ModelRegistry`` before it builds the engine (option 1 in
``contrib/README.md``). vLLM has no class for ``MonkeyOCRv2ForCausalLM``. The
registration reaches the engine core and the workers because they are forked
from this process; a spawned process would not find the architecture, so the
test requires the ``fork`` start method.

Prompts
-------
1. ``"The color of the sky is"`` as a text-only request in the checkpoint's
   chat format, as ``/v1/chat/completions`` sends it. The model gives the text
   of the message back.
2. ``"A short summary of the history of the printing press:"`` as a raw
   completion prompt (no chat template), as ``/v1/completions`` sends it.
3. An OCR request in the checkpoint's chat format: the 448 x 448 page of
   ``monkeyocrv2_reference.make_ocr_image`` and the instruction
   ``monkeyocrv2_reference.OCR_INSTRUCTION``. The vision encoder runs
   32 x 32 = 1024 patches in one 1024-row block, and the prompt has 256 image
   tokens and ``OCR_PROMPT_TOKENS`` tokens in all.

Each prompt prefills in one step (``max_num_batched_tokens`` equals the model
length) and generates 16 tokens.

Golden reference
----------------
``get_cached_reference_goldens`` caches the reference logits, which
``_make_compute_fn`` computes on the host CPU with the checkpoint's own HF
model (``trust_remote_code``), with the eager vision attention and the
vision RoPE frequencies set again after the load (see
``test/monkeyocrv2_reference.py``). ``fp32_logits`` is the FP32 greedy
baseline, and ``dtype_logits`` is a BF16 pass teacher-forced along the FP32
greedy sequence. The cache key holds the SHA-256 of the page pixels.

CPU threads
-----------
Torch runs its CPU threads on GNU OpenMP, which does not survive a fork: once
the parent has run a multi-threaded torch op, a forked child that runs one
hangs. vLLM forks the engine core from this process, and the engine core
processes a dummy image at startup. So this process runs torch on one thread
(``_single_cpu_thread``), and the HF reference runs in a forked child with the
default thread count (``_run_in_forked_child``).

Validation
----------
The test asserts ``result.passed`` of ``multi_prompt_logit_validation``, which
is true when every prompt passes the two-way check against ``TOL_MAP``, or
when the aggregate sigma ratio or the aggregate Bhattacharyya check passes.
Its ``generate_fn`` asserts that vLLM expands the image placeholder to the
token ids of the HF processor.

Running
-------
The test needs 8 NeuronCores at LNC 1 on one trn2.48xlarge. Run it in its
own pytest process:

    pytest contrib/models/monkeyocrv2/test/integration/test_model.py \\
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Set ``MONKEYOCRV2_CHECKPOINT_DIR`` to a local snapshot of the pinned
revision; without it the test downloads that revision (about 1.8 GB) from the
HuggingFace Hub. The first run compiles the graphs, which can exceed the vLLM
and compiler default timeouts, so the test raises them (``_COMPILE_TIMEOUTS``)
unless they are set.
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
    name = "contrib_monkeyocrv2_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("monkeyocrv2_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "MonkeyOCRv2ForCausalLM"

MODEL_ID = "zenosai/MonkeyOCRv2-B-Parsing"
# The HF revision that the tests and the README pin. Without
# MONKEYOCRV2_CHECKPOINT_DIR, the test downloads this revision and serves the
# local snapshot.
REVISION = "e8871a0057c98378219b369f924a25ba10f392bf"

# Text decoder: 16 Q heads and 8 KV heads. TP 8 gives each rank 2 Q heads and
# 1 KV head. The vision encoder runs at encoder DP 8 (encoder TP 1): each rank
# encodes one 1024-row block with all 12 vision heads.
TENSOR_PARALLEL_SIZE = 8
# The LNC degree. vLLM Neuron 0.32 defaults to 1, but a Kubernetes device
# plugin can set NEURON_LOGICAL_NC_CONFIG=2, so the test sets it explicitly.
LOGICAL_NC_CONFIG = 1

# The model length of both cases. The checkpoint's max_position_embeddings is
# 40960; contexts above the OCR prompt plus the generated tokens are untested.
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

# The text prompts and their format: "chat" applies the checkpoint's chat
# template with no image, "raw" tokenizes the text alone. The checkpoint is
# trained on chat-format requests: as a raw prompt, the sky sentence gets FP32
# logits whose top two are 0.36 apart at the first generated token, and the
# CPU BF16 reference picks the other one.
TEXT_PROMPTS = [
    ("The color of the sky is", "chat"),
    ("A short summary of the history of the printing press:", "raw"),
]
# The tokens of the OCR prompt: the chat template, 256 image tokens and the
# instruction.
OCR_PROMPT_TOKENS = 275

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map. The argmax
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

    The engine core is forked from this process (see "CPU threads" in the
    module docstring). vLLM's front end also processes each request image in
    this process on ``OMP_NUM_THREADS`` threads, and the Neuron platform sets
    that variable (to at most 8) when it is unset, so the test sets it to 1.
    Both settings are restored after the test.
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
            OCR prompt, ``pixel_values`` and ``image_grid_thw``).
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
    it and cannot resolve ``MonkeyOCRv2ForCausalLM``, which vLLM does not ship.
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
    ``tokenizer.vocab_size`` logprobs (151643, without the added tokens) and
    sends text prompts only. This function requests all ``vocab_size``
    (151936) ids of the model and builds each row with that length, the width
    of the HF reference. It also sends the image of the OCR prompt: it
    collapses the image token run of the HF prompt ids to one token, vLLM
    expands it again, and the function checks that the expanded ids are the HF
    ids. It sets ``ignore_eos``, so that every prompt generates
    ``output_length`` tokens, as the HF reference does, and checks the count.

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
            temperature=0,
            max_tokens=output_length,
            ignore_eos=True,
            logprobs=vocab_size,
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
            assert len(completion.logprobs) == output_length, (
                f"vLLM returned {len(completion.logprobs)} steps, expected "
                f"{output_length}."
            )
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
    """Serve MonkeyOCRv2 through vLLM on Neuron and validate its logits.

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
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().MonkeyOCRv2ForCausalLM)

    model_path = _reference.resolve_checkpoint_dir()
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = model_config.vocab_size
    processor = _reference.load_processor(model_path)
    tokenizer = processor.tokenizer

    page = _reference.make_ocr_image()
    ocr_inputs = _reference.chat_inputs(processor, _reference.OCR_INSTRUCTION, page)
    ocr_ids = ocr_inputs["input_ids"][0].tolist()
    assert ocr_ids.count(_reference.IMAGE_TOKEN_ID) == _reference.IMAGE_TOKENS
    assert len(ocr_ids) == OCR_PROMPT_TOKENS
    inputs = [
        _reference.chat_inputs(processor, text)
        if fmt == "chat"
        else _reference.text_inputs(tokenizer, text)
        for text, fmt in TEXT_PROMPTS
    ]
    inputs.append(ocr_inputs)
    # The cache key: a raw text prompt is keyed by its text, a chat text prompt
    # by its text and the format, and the OCR prompt by its instruction and the
    # SHA-256 of the page pixels.
    prompt_keys = [
        f"{text} [chat template]" if fmt == "chat" else text
        for text, fmt in TEXT_PROMPTS
    ]
    prompt_keys.append(
        f"{_reference.OCR_INSTRUCTION} [page sha256 {_reference.image_digest(page)}]"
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
        compute_fn=_make_compute_fn(inputs),
        golden_variant="monkeyocrv2_remote_code_eager_vision",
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
        trust_remote_code=True,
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
        assert len(result.per_prompt_results) == len(inputs)
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
