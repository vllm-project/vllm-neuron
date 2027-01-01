# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the LLaVA-NeXT-Video contrib model on Neuron.

The test serves ``llava-hf/LLaVA-NeXT-Video-7B-hf`` with the implementation in
``contrib/models/llava_next_video/src/`` and compares the raw per-token logits
with a CPU golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test loads
the factory from ``src/`` through ``test/_local_src.py`` and registers it with
vLLM's ``ModelRegistry`` before it builds the engine (option 1 in
``contrib/README.md``), in place of vLLM's own class for the architecture. The
engine core and the workers inherit the registration because they are forks
of this process, so the test requires the ``fork`` start method.

Prompts
-------
The text prompt of ``PROMPTS`` (13 tokens) and one video prompt: one user turn
with ``VIDEO_QUESTION`` and the four 336 x 336 frames that
``llava_next_video_reference.make_video`` draws. vLLM expands its ``<video>``
token to 4 x 144 = 576 video tokens (595 prompt tokens), and the vision
encoder runs the four frames in one call of its 2304-patch bucket. Both
prompts hold the first sentence delimiter of the sequence (see ``PROMPTS``)
before their last token. Each prompt generates ``OUTPUT_LENGTH`` tokens at a
2048-token model length and prefills in one step. The text decoder has full
causal attention on every layer, so there is no long-prompt case; logit
accuracy past 595 prompt tokens is untested.

Logit validation
----------------
``compute_fn`` runs the ``transformers`` model of the checkpoint on the host
CPU (``test/llava_next_video_reference.py``) with the pixels of the
checkpoint's video processor, the same pixels that vLLM's processor gives the
model. ``fp32_logits`` is the FP32 greedy baseline, and ``dtype_logits`` is a
BF16 pass teacher-forced along the FP32 greedy sequence. The golden cache key
holds the SHA-256 of the video pixels.

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``: every
prompt within ``TOL_MAP``, or an aggregate sigma ratio of at most 1.0, or a
passing aggregate Bhattacharyya check. The generate function also asserts that
vLLM expands the video token to the token ids of the reference prompt.

Running
-------
TP 16 at LNC 1 on one trn2.48xlarge (16 of the 128 logical NeuronCores, 12 GiB
of HBM per rank), with the vision encoder at encoder TP 16 on the same ranks:

    pytest contrib/models/llava_next_video/test/integration/test_model.py \
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Set ``LLAVA_NEXT_VIDEO_CHECKPOINT_DIR`` to a local snapshot of the pinned
revision, or the test downloads it (about 14 GB) from the HuggingFace Hub. A
first run computes the CPU references and compiles the graphs, which takes
longer than the vLLM and compiler default timeouts, so the test raises them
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
    name = "contrib_llava_next_video_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("llava_next_video_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "LlavaNextVideoForConditionalGeneration"

MODEL_ID = "llava-hf/LLaVA-NeXT-Video-7B-hf"
# The pinned HF revision. Without LLAVA_NEXT_VIDEO_CHECKPOINT_DIR, the test
# downloads it and serves the local snapshot.
REVISION = "f417d9edeb69a9eaa88283780332d00ce3c66593"
CHECKPOINT_ENV = "LLAVA_NEXT_VIDEO_CHECKPOINT_DIR"
assert (MODEL_ID, REVISION, CHECKPOINT_ENV) == (
    _reference.MODEL_ID,
    _reference.REVISION,
    _reference.CHECKPOINT_ENV,
)

# Text decoder: 32 Q heads and 32 KV heads. TP 16 gives each rank 2 Q heads
# and 2 KV heads. Vision encoder: 16 heads at encoder TP 16, 1 on each rank.
TENSOR_PARALLEL_SIZE = 16
# Set explicitly: vLLM Neuron 0.32 defaults to LNC 1, but a Kubernetes device
# plugin can set NEURON_LOGICAL_NC_CONFIG=2.
LOGICAL_NC_CONFIG = 1

# The model length of both cases.
MAX_MODEL_LEN = 2048
# One prefill step holds a whole prompt.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# The vision encoder runs one 336 x 336 frame (576 patches) in each attention
# block, and the 2304-patch bucket holds the 4 frames of the video.
ENCODER_NEURON_CONFIG = {
    "num_encoder_input_buckets": [4 * 576],
    "encoder_attention_block_size": 576,
    "tp_size": TENSOR_PARALLEL_SIZE,
}
# vLLM's processor of this model takes one video per prompt.
LIMIT_MM_PER_PROMPT = {"video": 1}

# Text prompts to validate. The reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
#
# The vicuna-7b decoder writes a residual activation of about 2,500 on the
# first "." or newline of a sequence (and on the newlines right after it), and
# its layer 30 cancels it again. At such a token the BF16 logits depend on how
# that cancellation rounds: the CPU BF16 reference is up to 0.12 (max |error| /
# max |FP32 logit|) away from FP32 there, against about 0.006 at other tokens.
# "The color of the sky is", "A short summary of the history of the printing
# press:" and "The human genome contains approximately three billion base
# pairs of DNA, ..." each score such a token (generated token 13, tokens 1 to
# 3, token 0). For the printing-press prompt, 13 of 15 CPU BF16
# runs that differ only in how the tensor-parallel partial sums are split and
# added (TP 2 to 32) fail TOL_MAP against the CPU BF16 reference. This prompt,
# like the video prompt, has its first delimiter before its last token, so
# none of the validated logits is computed at it.
PROMPTS = [
    "[INST] Name three prime numbers. [/INST]",
]
# The question of the video prompt.
VIDEO_QUESTION = _reference.VIDEO_QUESTION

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

# The CPU references run first, then the first start compiles the 32-layer
# text graphs and the 23-layer encoder graph. vLLM's defaults (600 s for the
# engine start, 600 s per graph compile, 300 s per model execution) are too
# short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "7200",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


# =============================================================================
# Test helpers
# =============================================================================


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    A spawned child does not inherit the in-process registration and resolves
    vLLM's own class for the architecture, which has no ``from_configs``.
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
    gets back. The tokenizer reports 32000 ids and the LM head scores 32064, so
    this function requests all ``vocab_size`` ids and builds every row at that
    width, the width of the reference. An id above the tokenizer has no token
    text, so the request skips detokenization. It always decodes
    ``output_length`` tokens (``ignore_eos``), as the reference does.

    For the video prompt it sends the ids with the one ``<video>`` id and the
    frames, plus any teacher-forced tokens after the prompt; vLLM expands the
    video token again, and the function checks the result against the
    reference ids.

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
                    multi_modal_data={"video": mm["video"]},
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
                "the video token expansion."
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
# own graphs.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve LLaVA-NeXT-Video through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
    from transformers import AutoProcessor, AutoTokenizer
    from vllm import LLM, ModelRegistry

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")
    _require_fork_start_method()
    for key, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(key, value)

    # Pass the class, not a "module:Class" string: vLLM inspects a string
    # entry by importing it in a new subprocess, which cannot import a module
    # loaded from a file location.
    ModelRegistry.register_model(
        ARCHITECTURE, _local_src.load().LlavaNextVideoForConditionalGeneration
    )

    model_path = _reference.resolve_checkpoint_dir()
    config = _reference.read_config(model_path)
    assert config["architectures"] == [ARCHITECTURE]
    # The goldens take their target dtype from this config: bfloat16, the
    # dtype that the engine serves.
    model_config = SimpleNamespace(torch_dtype=getattr(torch, config["torch_dtype"]))
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = config["text_config"]["vocab_size"]
    video_token_id = config["video_token_index"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained(model_path)

    video = _reference.make_video()
    pixel_values_videos, hf_video_ids = _reference.processor_pixels(processor, video)
    num_video_tokens = _reference.VIDEO_NUM_FRAMES * 144
    collapsed_ids, video_ids = _reference.video_prompt_ids(
        tokenizer, video_token_id, num_video_tokens
    )
    assert hf_video_ids == video_ids, "The processor expands <video> differently."
    items = [{"ids": tokenizer(prompt)["input_ids"]} for prompt in PROMPTS]
    items.append({"ids": video_ids, "pixel_values_videos": pixel_values_videos})
    # The cache key: a text prompt is keyed by its text, the video prompt by
    # its question and the SHA-256 of the video pixels.
    prompt_keys = list(PROMPTS) + [
        f"{VIDEO_QUESTION} [video sha256 {_reference.video_digest(video)}]"
    ]

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(items)
        return _reference.compute_goldens(model_checkpoint, items, output_length, dtype)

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
        golden_variant="llava_next_video_transformers_text_and_video",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    assert prompts_input_ids == [[list(item["ids"])] for item in items], (
        "The cached goldens hold other prompt ids. Change golden_variant."
    )

    # The engine core is a fork of this process, which ran the CPU reference
    # with many OpenMP threads. Its startup run of the video processor on a
    # dummy video hung in libgomp with more than one thread (in CPU mode).
    os.environ["OMP_NUM_THREADS"] = "1"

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
    # 2048-token prefill, one decode batch size, and one 4-frame vision
    # encoder bucket.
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
        limit_mm_per_prompt=LIMIT_MM_PER_PROMPT,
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
        video_inputs = {
            "video": video,
            "collapsed_ids": collapsed_ids,
            "expanded_ids": video_ids,
        }
        result = multi_prompt_logit_validation(
            prompts_input_ids=prompts_input_ids,
            generate_fn=generate_fn,
            prompts_expected_logits=cached_goldens["dtype_logits"],
            prompts_baseline_logits=cached_goldens["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=batch_size,
            tol_map=TOL_MAP,
            prompts_multimodal_inputs=[None] * len(PROMPTS) + [[video_inputs]],
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
