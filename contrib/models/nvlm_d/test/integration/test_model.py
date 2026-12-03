# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the NVLM-D contrib model on Neuron.

The test serves ``nvidia/NVLM-D-72B`` through vLLM with the ``vllm-neuron``
plugin and compares the raw per-token logits with a CPU golden reference, in
the shape of ``contrib/models/template/test/integration/test_model.py``.

Registering the model
---------------------
The test loads the factory from this folder's ``src/`` through
``test/_local_src.py`` and registers it with vLLM's ``ModelRegistry`` before it
builds the engine (option 1 of ``contrib/README.md``), replacing vLLM's own
``NVLM_D`` class. The engine core and the workers inherit the registration
because they are forked from this process, so the test requires the ``fork``
start method.

Prompts
-------
The two text prompts of ``PROMPTS`` and ``IMAGE_PROMPT`` with one 896x448
picture drawn in code (``nvlm_d_reference.make_image``). vLLM's processor cuts
the picture into 2 tiles and a thumbnail tile and expands ``<image>`` to the
tile tags and 768 ``<|vision_pad|>`` tokens. Each prompt prefills in one step
at a 2048-token model length. The decoder has full causal attention on every
layer, and its dynamic NTK RoPE equals the default RoPE below 32768 positions,
so there is no long-prompt case; the longest prompt has fewer than 900 tokens.

Golden reference
----------------
The checkpoint's model code is remote code, so ``get_cached_reference_goldens``
gets a ``compute_fn`` that runs on the host CPU: the transformers
``Qwen2ForCausalLM`` with the ``language_model.*`` tensors, fed the image rows
of a torch transcription of InternViT-6B and ``mlp1``
(``test/nvlm_d_reference.py``). ``fp32_logits`` is the FP32 greedy baseline and
``dtype_logits`` a BF16 pass teacher-forced along the FP32 sequence. The cache
key holds the SHA-256 of the picture pixels.

vLLM forks the engine core from this process, and torch's CPU threads (GNU
OpenMP) do not survive a fork. So this process runs torch on one thread
(``_single_cpu_thread``), and the reference runs in a forked child on the
default thread count (``_run_in_forked_child``).

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``, which
is true when every prompt passes the two-way check against ``TOL_MAP``, or the
aggregate sigma ratio is at most 1.0, or the aggregate Bhattacharyya check
passes. It also asserts that vLLM expands the image placeholder to the
reference prompt ids.

Running
-------
TP 64 at LNC 1 on one trn2.48xlarge (64 of the 128 logical NeuronCores, 12 GiB
of HBM per rank). Run the test in its own pytest process:

    pytest contrib/models/nvlm_d/test/integration/test_model.py \\
        -v -s --timeout=28800 > /tmp/test_output.txt 2>&1

Set ``NVLM_D_CHECKPOINT_PATH`` to a local snapshot of the pinned revision, or
the test downloads it (about 177 GB). A first run computes the references on
the host CPU and compiles the graphs, so the test raises the vLLM and compiler
timeouts (``_COMPILE_TIMEOUTS``) unless they are set.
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
    name = "contrib_nvlm_d_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("nvlm_d_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "NVLM_D"

MODEL_ID = "nvidia/NVLM-D-72B"
# The HF revision that the tests and the README pin. Without
# NVLM_D_CHECKPOINT_PATH, the test downloads this revision and serves the
# local snapshot.
REVISION = "11e9e0f8d265d65ddaa8f9445b6f55fdec9d686f"
assert REVISION == _reference.REVISION

# Text decoder: 64 Q heads and 8 KV heads. TP 64 gives each rank 1 Q head and
# 1 KV head. Vision tower: 25 heads and 7 zero heads (32) at encoder TP 8 with
# encoder DP 8, so each rank holds 4 heads.
TENSOR_PARALLEL_SIZE = 64
# LNC 1 (the 0.32 default, set explicitly) gives a rank 12 GiB of HBM. The
# BF16 weights take about 2.6 GB per rank for the text decoder and 1.7 GB per
# rank for the vision tower and mlp1.
LOGICAL_NC_CONFIG = 1

# The model length of both cases.
MAX_MODEL_LEN = 2048
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# One 448x448 tile (1025 rows, padded to 1152) per attention block. The
# 9216-row bucket compiles 8 blocks, one per encoder DP rank, which holds the
# 7 tiles of the largest image (6 tiles and the thumbnail).
ENCODER_NEURON_CONFIG = {
    "tp_size": 8,
    "num_encoder_input_buckets": [9216],
    "encoder_attention_block_size": 1152,
}

# Text prompts to validate. The reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]
# The image prompt. ``<image>\n`` marks the picture of make_image().
IMAGE_PROMPT = "<image>\nThe picture shows"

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

# vLLM's defaults (600 s for the engine start, 600 s for one graph compile,
# 300 s for one model execution) are too short for the first start.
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

    A forked child hangs in its first multi-threaded torch op once the parent
    has run one (GNU OpenMP does not survive a fork). The engine core runs
    such an op when it builds its scheduler (a dummy image of the largest
    size), and vLLM's front end processes each request image in this process
    on ``OMP_NUM_THREADS`` threads, which the Neuron platform sets to at most 8
    when it is unset. Both settings are restored after the test.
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

    The child starts its own OpenMP threads and this process starts none, so
    the engine core that vLLM forks later runs normally. The result passes
    through a temporary ``torch.save`` file.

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


def _make_compute_fn(config: dict, items: list[dict]):
    """Return the ``compute_fn`` of ``get_cached_reference_goldens``.

    The reference passes run in a forked child (``_run_in_forked_child``).

    Args:
        config: The ``config.json`` of the checkpoint.
        items: One dict per prompt with ``ids`` (the reference prompt ids) and,
            for the image prompt, ``pixel_values``.
    """
    import gc

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(items)

        def run(pass_dtype, teachers):
            image_rows = [
                _reference.image_features(
                    model_checkpoint, config, item["pixel_values"], pass_dtype
                )
                if "pixel_values" in item
                else None
                for item in items
            ]
            gc.collect()
            model = _reference.build_text_model(
                model_checkpoint, config["llm_config"], pass_dtype
            )
            logits = [
                _reference.text_logits(
                    model,
                    item["ids"],
                    output_length,
                    image_embeds=rows,
                    image_token_id=_reference.IMAGE_PAD_TOKEN_ID,
                    teacher=None if teachers is None else teachers[i],
                )
                for i, (item, rows) in enumerate(zip(items, image_rows))
            ]
            del model
            gc.collect()
            return logits

        def compute():
            fp32_logits = run(torch.float32, None)
            teachers = [logits.argmax(dim=-1)[:, 0].tolist() for logits in fp32_logits]
            dtype_logits = run(dtype, teachers)
            return {
                "input_ids": [[list(item["ids"])] for item in items],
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
    it and resolves vLLM's own ``NVLM_D_Model`` class, which has no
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
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    The plugin's ``create_offline_vllm_generate_fn`` sizes each row from the
    largest returned id, and the tokenizer has fewer ids than the 152064 rows
    of the LM head. This function requests all ``vocab_size`` ids and builds
    rows of that width, the width of the reference, with ``detokenize=False``
    (ids above the tokenizer have no text) and ``ignore_eos``.

    For the image prompt it sends the ids with the one ``<image>\\n``
    placeholder and the picture, and checks that vLLM's expanded ids are the
    reference ids. Teacher-forced tokens go after the placeholder ids.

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
    """Serve NVLM-D through vLLM on Neuron and validate its logits.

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
        ARCHITECTURE, _local_src.load().NVLMDForConditionalGeneration
    )

    model_path = _reference.resolve_checkpoint_dir()
    config = _reference.read_config(model_path)
    assert config["architectures"] == [ARCHITECTURE]
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    model_config = SimpleNamespace(torch_dtype=getattr(torch, config["torch_dtype"]))
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = config["llm_config"]["vocab_size"]
    # The config class of the checkpoint is remote code. The tokenizer is the
    # Qwen2 tokenizer, the one that vLLM loads.
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # vLLM's processor makes the same tiles and passes them to the engine in
    # BF16. The FP32 reference pass reads the FP32 pixels, and the BF16 pass
    # reads them in BF16, as the engine does.
    image = _reference.make_image()
    pixels = _reference.pixel_values(image, config)
    assert pixels.shape[0] == 3, f"The picture gives {pixels.shape[0]} tiles"
    collapsed_ids, image_ids = _reference.image_prompt_ids(
        tokenizer, IMAGE_PROMPT, pixels.shape[0], config["use_thumbnail"]
    )
    assert image_ids.count(_reference.IMAGE_PAD_TOKEN_ID) == (
        pixels.shape[0] * _reference.TOKENS_PER_TILE
    )
    items = [{"ids": tokenizer(prompt)["input_ids"]} for prompt in PROMPTS]
    items.append({"ids": image_ids, "pixel_values": pixels})
    # The cache key: a text prompt is keyed by its text, the image prompt by
    # its text and the SHA-256 of the picture pixels.
    prompt_keys = list(PROMPTS) + [
        f"{IMAGE_PROMPT} [image sha256 {_reference.image_digest(image)}]"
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
        compute_fn=_make_compute_fn(config, items),
        golden_variant="nvlm_d_qwen2_internvit_reference",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    assert prompts_input_ids == [[item["ids"]] for item in items], (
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
    # encoder graph.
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
