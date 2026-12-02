# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Audio Flamingo 3 contrib model on Neuron.

The test serves ``nvidia/music-flamingo-hf`` through vLLM with the
``vllm-neuron`` plugin and compares the raw per-token logits with a
HuggingFace golden reference, as ``contrib/models/template`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py``, which loads
that folder by file location, and registers the class with vLLM's
``ModelRegistry`` before it builds the engine (option 1 of
``contrib/README.md``, "How do I register a custom model with vLLM?"). vLLM
ships its own class for ``AudioFlamingo3ForConditionalGeneration``; the
registration replaces it. The registration reaches the engine core and the
workers because they are forked from this process and inherit its registry. A
spawned process would resolve vLLM's own class, so the test requires the
``fork`` start method.

The front end and the engine core each run the Whisper feature extractor
(``torch.stft``) on the dummy audio of vLLM's multimodal budget. The engine
core is forked after the front end ran it, and a forked process that starts
an OpenMP parallel region after its parent ran one stops there. So the test
sets ``OMP_NUM_THREADS=1`` and one torch thread before it builds the engine
(``_fork_safe_threads``). The HF reference runs before that, with all host
CPUs.

Prompts
-------
Three prompts, built in this file and in ``test/audioflamingo3_reference.py``
from fixed inputs:

1. An audio prompt: the test clip (four notes of one second each, made in
   code at 16 kHz) and the instruction ``AUDIO_INSTRUCTION`` in the chat
   template of the checkpoint. The clip gives 400 mel frames in one 30-second
   window, so the audio encoder runs one 1536-token block, and the prompt has
   100 ``<sound>`` tokens.
2. and 3. The two short text prompts of ``TEXT_PROMPTS``.

The audio prompt has 123 tokens, so with the 16 generated tokens the test
reaches a context of 139 tokens at the model length of 1024. Longer contexts
and clips longer than 30 seconds are untested. Each prompt prefills in one
step: ``max_num_batched_tokens`` equals the model length, so segmented prefill
is off. The text decoder has full attention in every layer, with no sliding
window and no chunked or local attention, so the test has no long-prompt
case.

Golden reference
----------------
``get_cached_reference_goldens`` caches the HF reference logits, which a
``compute_fn`` of this file computes on the host CPU with the HF
``AudioFlamingo3ForConditionalGeneration``: ``fp32_logits`` is the FP32 greedy
baseline, and ``dtype_logits`` is a BF16 pass teacher-forced along the FP32
greedy sequence. The cache key holds the SHA-256 of the clip samples, and
``golden_variant`` keeps the key apart from a text-only reference.

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It
also asserts that vLLM expands the ``<sound>`` placeholder to the same token
ids as the HF processor.

Running
-------
The test needs 2 logical NeuronCores (4 physical) at LNC 2 on one
trn2.48xlarge:

    pytest contrib/models/audioflamingo3/test/integration/test_model.py \\
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Set ``MUSIC_FLAMINGO_CHECKPOINT_DIR`` to a local snapshot of the pinned
revision. Without it, the test downloads the pinned revision (about 16.5 GB)
from the HuggingFace Hub. A first run computes the HF references on the host
CPU and compiles the graphs, which takes longer than the vLLM and compiler
default timeouts, so the test raises them (``_COMPILE_TIMEOUTS``) unless they
are set.
"""

import contextlib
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
    name = "contrib_audioflamingo3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("audioflamingo3_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = _reference.ARCHITECTURE

MODEL_ID = _reference.MODEL_ID
# The HF revision that the tests and the README pin
# (e560c33247f20e2f735c87ce9adebb8e53befe69). Without
# MUSIC_FLAMINGO_CHECKPOINT_DIR, the test downloads this revision and serves
# the local snapshot.
REVISION = _reference.REVISION

# Text decoder: 28 Q heads and 4 KV heads. TP 2 gives each rank 14 Q heads and
# 2 KV heads. Audio encoder: 20 heads, so encoder TP 2 gives each rank 10 heads.
TENSOR_PARALLEL_SIZE = 2
# The LNC degree. vLLM Neuron 0.32 defaults to 1, where a rank has 12 GiB of
# HBM. The BF16 weights (16.5 GB) take about 8.3 GB per rank at TP 2, so the
# test runs at LNC 2, where a rank has 24 GiB, and sets it explicitly.
LOGICAL_NC_CONFIG = 2

# The model length of both cases. It holds the 123-token audio prompt and the
# generated tokens. Contexts above the 139 tokens of the audio case are
# untested.
MAX_MODEL_LEN = 1024
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# One audio encoder block of 1536 tokens holds one 30-second window (1500
# encoder tokens). One graph of one block.
ENCODER_NEURON_CONFIG = {
    "encoder_graph_shapes": [[1536, 1]],
    "tp_size": TENSOR_PARALLEL_SIZE,
}

AUDIO_INSTRUCTION = "Describe this audio."

# The two text prompts, without audio.
TEXT_PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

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


# =============================================================================
# Golden reference
# =============================================================================


def _hf_logits(model, item: dict, output_length: int, teacher=None):
    """Run the HF model for ``output_length`` steps with its KV cache.

    The first step prefills the prompt (and the audio). Each later step feeds
    the argmax of the previous step, or the ``teacher`` token when it is given.

    Returns:
        FP32 logits ``[output_length, 1, vocab]``.
    """
    kwargs = {}
    if "input_features" in item:
        kwargs = {
            "input_features": item["input_features"].to(model.dtype),
            "input_features_mask": item["input_features_mask"],
        }
    steps = []
    with torch.inference_mode():
        out = model(
            input_ids=torch.tensor([item["ids"]]),
            use_cache=True,
            return_dict=True,
            **kwargs,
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

    Args:
        inputs: One dict per prompt with ``ids`` (the HF prompt ids) and, for
            the audio prompt, ``input_features`` and ``input_features_mask``.
    """
    import gc

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(inputs)
        fp32 = _reference.load_hf_model(model_checkpoint, torch.float32)
        fp32_logits = [_hf_logits(fp32, item, output_length) for item in inputs]
        del fp32
        gc.collect()
        teachers = [logits.argmax(dim=-1)[:, 0] for logits in fp32_logits]
        target = _reference.load_hf_model(model_checkpoint, dtype)
        dtype_logits = [
            _hf_logits(target, item, output_length, teacher=teacher)
            for item, teacher in zip(inputs, teachers)
        ]
        del target
        gc.collect()
        return {
            "input_ids": [[list(item["ids"])] for item in inputs],
            "fp32_logits": fp32_logits,
            "dtype_logits": dtype_logits,
        }

    return compute_fn


# =============================================================================
# Test helpers
# =============================================================================


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``AudioFlamingo3ForConditionalGeneration``
    class, which has no ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r})."
        )


@contextlib.contextmanager
def _reference_threads():
    """Run the HF reference with one torch thread for each host CPU.

    ``_fork_safe_threads`` sets one thread for the engine, and a rerun of a
    case would otherwise compute an uncached reference with one thread.
    """
    old = torch.get_num_threads()
    torch.set_num_threads(max(old, os.cpu_count() or 1))
    try:
        yield
    finally:
        torch.set_num_threads(old)


def _fork_safe_threads() -> None:
    """Start the engine with one OpenMP thread (see the module docstring).

    The forked engine core reads ``OMP_NUM_THREADS`` for its multimodal budget
    and inherits the torch thread count of this process.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    The plugin's ``create_offline_vllm_generate_fn`` requests
    ``tokenizer.vocab_size`` logprobs and sizes each row from the largest id it
    gets back. The tokenizer of the checkpoint has 151,643 base tokens, and the
    model scores 151,672 ids, so each step would return a different subset and
    rows of different lengths. This function requests all ``vocab_size`` ids
    and builds each row with that length, the width of the HF reference. It
    also sends the clip of the audio prompt: it collapses the ``<sound>`` run
    of the HF prompt ids to one token, vLLM expands it again, and the function
    checks that the expanded ids are the HF ids.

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
                        prompt_token_ids=_reference.collapse_sound_runs(list(ids)),
                        multi_modal_data={"audio": mm["audio"]},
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
                "<sound> placeholder expansion."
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


# Batch 1 and batch 4 at the 1024-token model length. Each pair compiles its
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
    """Serve Audio Flamingo 3 through vLLM on Neuron and validate its logits.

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
        ARCHITECTURE, _local_src.load().AudioFlamingo3ForConditionalGeneration
    )

    model_path = _reference.resolve_checkpoint_dir()
    model_config = AutoConfig.from_pretrained(model_path)
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = model_config.text_config.vocab_size
    processor = _reference.load_processor(model_path)
    tokenizer = processor.tokenizer

    clip = _reference.make_audio_clip()
    audio = _reference.audio_prompt(processor, clip, AUDIO_INSTRUCTION)
    assert audio["ids"].count(_reference.AUDIO_TOKEN_ID) == (
        _reference.CLIP_AUDIO_TOKENS
    )
    # The Qwen2 tokenizer adds no special tokens, so these are the prompt ids.
    inputs = [audio] + [{"ids": tokenizer(p)["input_ids"]} for p in TEXT_PROMPTS]
    # The cache key: the audio prompt is keyed by its instruction and the
    # SHA-256 of the clip samples, the text prompts by their text.
    prompt_keys = [
        f"{AUDIO_INSTRUCTION} [clip sha256 {_reference.audio_digest(clip)}]",
        *TEXT_PROMPTS,
    ]

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when the checkpoint is a local snapshot.
    with _reference_threads():
        cached_goldens = get_cached_reference_goldens(
            model_id=MODEL_ID,
            model_checkpoint=model_path,
            model_config=model_config,
            tokenizer=tokenizer,
            prompts=prompt_keys,
            output_length=OUTPUT_LENGTH,
            compute_fn=_make_compute_fn(inputs),
            golden_variant=f"rev-{REVISION[:12]}-audio-and-text",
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
    # 1024-token prefill, one decode batch size, and one 1536-token audio
    # encoder block.
    _fork_safe_threads()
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
        limit_mm_per_prompt={"audio": 1},
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [MAX_NUM_BATCHED_TOKENS],
                "num_seqs_buckets": [batch_size],
            },
            "encoder_neuron_config": dict(ENCODER_NEURON_CONFIG),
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
            prompts_multimodal_inputs=[
                [{"audio": (clip, _reference.SAMPLING_RATE)}],
                None,
                None,
            ],
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
