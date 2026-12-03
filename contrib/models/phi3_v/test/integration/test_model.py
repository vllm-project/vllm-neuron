# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Phi-3-Vision contrib model, served through vLLM on Neuron.

The test serves ``microsoft/Phi-3-vision-128k-instruct`` with the implementation
in ``contrib/models/phi3_v/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test loads
the factory from ``src/`` through ``test/_local_src.py`` and registers it with
``ModelRegistry`` before it builds the engine (option 1 in
``contrib/README.md``). The registration replaces vLLM's own
``Phi3VForCausalLM``. It reaches the engine core and the workers because they
are forked from this process; a spawned process would resolve vLLM's class, so
the test requires the ``fork`` start method.

Prompts
-------
Two text prompts (``PROMPTS``) and one image request in the checkpoint's chat
format: the 640 x 480 test image of ``phi3_v_reference.make_test_image`` and
``IMAGE_QUESTION``. The processor resizes the image to a 3 x 4 grid of
336-pixel crops, so the encoder runs 13 crops in its 20-crop bucket and the
prompt has 1921 image tokens and 1939 tokens in all. With 16 generated tokens
the longest context is 1955 tokens. Each prompt prefills in one step.

Golden reference
----------------
``compute_fn`` computes the reference on the host CPU: the ``transformers``
``Phi3ForCausalLM`` for the text decoder (the checkpoint's remote modeling code
targets an older ``transformers``), with the checkpoint's own
``image_embedding_phi3_v.py`` for the image tokens.
``get_cached_reference_goldens`` caches it: ``fp32_logits`` is the FP32 greedy
baseline, and ``dtype_logits`` is a BF16 pass teacher-forced along the FP32
greedy sequence. The cache key holds the SHA-256 of the image pixels.
``multi_prompt_logit_validation`` passes a case when every prompt is within the
argmax and top-K bounds of ``TOL_MAP`` (the per-prompt two-way check), or when
the aggregate σ-ratio is at most 1.0 or ``agg_bc`` passes. ``generate_fn``
asserts that vLLM expands the ``<|image_1|>`` placeholder to the HF
processor's token ids.

The test process runs torch on one thread and the reference runs in a forked
child (``_single_cpu_thread``, ``_run_in_forked_child``), so that the engine
core that vLLM forks later does not hang.

Running
-------
The test needs 16 NeuronCores at LNC 1 on one trn2.48xlarge. Run it in its
own pytest process:

    pytest contrib/models/phi3_v/test/integration/test_model.py \
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Set ``PHI3V_CHECKPOINT_DIR`` to a local snapshot of the pinned revision;
without it the test downloads that revision (about 8.3 GB) from the HuggingFace
Hub. A first run compiles the graphs, so the test raises the vLLM and compiler
timeouts (``_COMPILE_TIMEOUTS``) unless they are set.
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
    name = "contrib_phi3_v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("phi3_v_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Phi3VForCausalLM"

MODEL_ID = "microsoft/Phi-3-vision-128k-instruct"
# The HF revision that the tests and the README pin. Without
# PHI3V_CHECKPOINT_DIR, the test downloads this revision and serves the local
# snapshot.
REVISION = "ed2772fabe9dc9acd0caad54b62761d92520cc44"
assert REVISION == _reference.REVISION

# TP 16 gives each rank 2 of the 32 Q heads and 2 of the 32 KV heads of the
# text decoder, and 1 of the 16 CLIP heads, so 16 is the largest TP degree.
TENSOR_PARALLEL_SIZE = 16
# Set explicitly, in case the environment sets NEURON_LOGICAL_NC_CONFIG=2. At
# LNC 1 each rank has one physical NeuronCore and 12 GiB of HBM.
LOGICAL_NC_CONFIG = 1

# The checkpoint's original_max_position_embeddings: every position uses the
# short LongRoPE factors.
MAX_MODEL_LEN = 4096
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# The image encoder runs one call of 20 crops. One image has at most 17 crops
# (the global crop and up to 16 sub crops) with the checkpoint's num_crops 16.
ENCODER_NEURON_CONFIG = {
    "num_encoder_input_buckets": [20],
    "tp_size": TENSOR_PARALLEL_SIZE,
}

# The two text prompts. The reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]
# The image prompt: its question, and the crop grid and image-token count that
# the processor gives the test image.
IMAGE_QUESTION = "What shapes are in this image?"
IMAGE_GRID = (3, 4)
IMAGE_TOKENS = 1921

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map. The argmax (divergence) lower bound
# stays strict at 1e-5: a nonzero divergence is a real correctness bug and must
# not be widened to hide it. The per-K upper bounds bound the allowed top-K
# logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# vLLM's defaults (600 s for the engine start, 600 s for the compile of one
# graph, 300 s for one model execution) are too short for a first start.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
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
    not survive a fork), and the engine core runs such an op at startup: it
    processes a dummy image of the largest size on ``OMP_NUM_THREADS``
    threads. vLLM's front end also processes each request image in this
    process on ``OMP_NUM_THREADS`` threads, and the Neuron platform sets the
    variable (to at most 8) when it is unset, so it must be 1 here too. Both
    settings are restored after the test.
    """
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(_REFERENCE_THREADS)


def _run_in_forked_child(fn):
    """Return ``fn()``, computed in a forked child on ``_REFERENCE_THREADS``.

    The child starts its own OpenMP threads and this process starts none (see
    ``_single_cpu_thread``). The child saves the result with ``torch.save`` to a
    temporary file, and this process loads it.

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


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``Phi3VForCausalLM`` class, which has no
    ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r})."
        )


def _resolve_checkpoint() -> str:
    """Return ``PHI3V_CHECKPOINT_DIR``, or download the pinned revision."""
    path = _reference.local_checkpoint_dir()
    if path is not None:
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=_reference.CHECKPOINT_PATTERNS
    )


def _make_compute_fn(inputs: list[dict]):
    """Return the ``compute_fn`` of ``get_cached_reference_goldens``.

    The reference passes run in a forked child (``_run_in_forked_child``).

    Args:
        inputs: One dict per prompt with ``input_ids`` (``[1, L]`` HF ids) and,
            for the image prompt, ``pixel_values`` and ``image_sizes``.
    """

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(inputs)
        return _run_in_forked_child(
            lambda: _reference.three_way_goldens(
                model_checkpoint, dtype, output_length, inputs
            )
        )

    return compute_fn


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    The plugin's ``create_offline_vllm_generate_fn`` requests
    ``tokenizer.vocab_size`` logprobs and sizes each row from the largest id it
    gets back. The model scores 32064 ids, more than the tokenizer's base
    vocabulary, so this function requests all ids and builds each row with the
    width of the reference. It also sends the image of the image prompt: it
    gives vLLM the chat ids before the image expansion and appends the ids
    that follow the expanded prompt (the teacher-forced tokens of a rerun).
    vLLM expands the placeholder again, and the function checks that the
    expanded ids are the HF processor's ids.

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
                suffix = list(ids[mm["prompt_len"] :])
                prompts.append(
                    TokensPrompt(
                        prompt_token_ids=list(mm["prompt_token_ids"]) + suffix,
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
    """Serve Phi-3-Vision through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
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
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().Phi3VForCausalLM)

    model_path = _resolve_checkpoint()
    raw = _reference.read_config(model_path)
    assert raw["architectures"] == [ARCHITECTURE]
    # The goldens take their target dtype from this config: BF16, the dtype of
    # the checkpoint and the dtype that the engine serves.
    model_config = _reference.build_hf_text_config(raw, torch.bfloat16)
    vocab_size = raw["vocab_size"]
    processor = _reference.load_processor(model_path)
    tokenizer = processor.tokenizer

    image = _reference.make_test_image()
    image_prompt = _reference.encode_image_prompt(processor, IMAGE_QUESTION, image)
    h, w = (int(v) for v in image_prompt["image_sizes"][0])
    assert (h // 336, w // 336) == IMAGE_GRID
    hf_image_ids = image_prompt["input_ids"]
    assert sum(1 for i in hf_image_ids[0].tolist() if i < 0) == IMAGE_TOKENS
    inputs = [
        {"input_ids": tokenizer(prompt, return_tensors="pt")["input_ids"]}
        for prompt in PROMPTS
    ]
    inputs.append(
        {
            "input_ids": hf_image_ids,
            "pixel_values": image_prompt["pixel_values"],
            "image_sizes": image_prompt["image_sizes"],
        }
    )
    # The cache key: the text prompts by their text, the image prompt by its
    # chat text and the SHA-256 of the image pixels.
    prompt_keys = PROMPTS + [
        f"{_reference.chat_text(IMAGE_QUESTION)} "
        f"[image sha256 {_reference.image_digest(image)}]"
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
        golden_variant="phi3_v_text_and_image_transformers_phi3",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    expected_ids = [
        [_reference.to_vllm_ids(item["input_ids"][0].tolist())] for item in inputs
    ]
    assert prompts_input_ids == expected_ids, (
        "The cached goldens hold other prompt ids. Change golden_variant."
    )
    image_mm = {
        "image": image,
        "prompt_token_ids": image_prompt["prompt_token_ids"],
        "prompt_len": len(expected_ids[-1][0]),
    }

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
    # 4096-token prefill, one decode batch size, and one 20-crop image encoder
    # call. trust_remote_code loads the checkpoint's config and processor code.
    llm = LLM(
        model=model_path,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        trust_remote_code=True,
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
            prompts_multimodal_inputs=[None, None, [image_mm]],
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
