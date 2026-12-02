# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Keye-VL-1.5 contrib model on Neuron.

The test serves ``Kwai-Keye/Keye-VL-1_5-8B`` through vLLM with the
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
ships its own class for ``KeyeVL1_5ForConditionalGeneration``; the
registration replaces it. The registration reaches the engine core and the
workers because they are forked from this process and inherit its registry.
A spawned process would resolve vLLM's own class, so the test requires the
``fork`` start method.

Prompts and lengths
-------------------
Three prompts, each followed by ``OUTPUT_LENGTH`` generated tokens:

1. and 2. The two short text prompts of ``PROMPTS``.
3. An image prompt: the chat-template text of one user turn with one image
   and ``IMAGE_QUESTION``, and the 448 x 448 picture that
   ``keye_vl1_5_reference.make_image`` draws in code. The image processor
   keeps the size (32 x 32 patches of 14 x 14 pixels), and vLLM's processor
   expands the one ``<|image_pad|>`` of the prompt to the 256 image tokens.
   The vision encoder runs the 1024 patches in one attention block, and the
   prefill merges the 256 image tokens into the prompt, with their M-RoPE
   (temporal, height, width) positions.

Both cases use a 2048-token model length. ``max_num_batched_tokens`` is also
2048, so each prompt prefills in one step and segmented prefill stays off. The
text decoder has full causal attention on every layer (``use_sliding_window``
is false, and there is no ALiBi and no chunked or local attention), so the
test has no long-prompt case. The longest prompt has fewer than 300 tokens;
logit accuracy at longer prompts is untested.

Golden reference
----------------
The checkpoint's own model code is remote code, so
``get_cached_reference_goldens`` gets a ``compute_fn`` of this file, which runs
on the host CPU: ``test/keye_vl1_5_reference.py`` is an independent torch
transcription of the checkpoint's vision encoder, projector and text decoder
that reads the checkpoint tensors. The reference takes the image pixels from
the checkpoint's image processor, the same pixels that vLLM's processor gives
the model. ``fp32_logits`` is the FP32 greedy baseline, and ``dtype_logits`` is
a BF16 pass (vision encoder and text decoder) teacher-forced along the FP32
greedy sequence. The cache key holds the SHA-256 of the picture pixels, and
``golden_variant`` keeps the key apart from goldens of other reference code.

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It is
true when every prompt passes the two-way check against ``TOL_MAP``, or when
the aggregate sigma ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes. The full-vocabulary generate function also asserts that vLLM
expands the image placeholder to the token ids of the reference prompt.

Running
-------
The test runs at TP 8 and LNC 1 (``logical_nc_config`` 1, the default of
vLLM Neuron 0.32) on one trn2.48xlarge: 8 of the 128 logical NeuronCores,
which are 8 physical NeuronCores, with 12 GiB of HBM per rank. The vision
encoder runs at encoder TP 8 on the same 8 ranks:

    pytest contrib/models/keye_vl1_5/test/integration/test_model.py \
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Set ``KEYE_VL1_5_CHECKPOINT_PATH`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision (about 17.4 GB) from the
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
    name = "contrib_keye_vl1_5_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("keye_vl1_5_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "KeyeVL1_5ForConditionalGeneration"

MODEL_ID = "Kwai-Keye/Keye-VL-1_5-8B"
# The HF revision that the tests and the README pin. Without
# KEYE_VL1_5_CHECKPOINT_PATH, the test downloads this revision and serves the
# local snapshot.
REVISION = "b4d413e4f42a3999af1f5ba0e281c7d51d6b93de"
assert (MODEL_ID, REVISION) == (_reference.MODEL_ID, _reference.REVISION)

# Text decoder: 32 Q heads and 8 KV heads. TP 8 gives each rank 4 Q heads and
# 1 KV head. Vision encoder: 16 heads at encoder TP 8, 2 on each rank.
TENSOR_PARALLEL_SIZE = 8
# The LNC degree, set explicitly because a Kubernetes device plugin can set
# NEURON_LOGICAL_NC_CONFIG=2. vLLM Neuron 0.32 defaults to 1, where a rank has
# 12 GiB of HBM. The BF16 weights are 17.4 GB, about 2.2 GB per rank at TP 8.
LOGICAL_NC_CONFIG = 1

# The model length of both cases.
MAX_MODEL_LEN = 2048
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# The vision encoder runs the 1024 patches of one 448 x 448 image in one
# attention block, one image per request.
ENCODER_NEURON_CONFIG = {
    "tp_size": TENSOR_PARALLEL_SIZE,
    "num_encoder_input_buckets": [1024],
    "encoder_attention_block_size": 1024,
}
LIMIT_MM_PER_PROMPT = {"image": 1, "video": 0}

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

# The first start compiles the 36-layer text graphs and the 27-layer encoder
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


# =============================================================================
# Test helpers
# =============================================================================


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``KeyeVL1_5ForConditionalGeneration`` class,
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
    gets back. The tokenizer has fewer ids than the 151936 rows of the LM head,
    so each step would return rows of different lengths. This function
    requests all ``vocab_size`` ids and builds each row with that length, the
    width of the reference. An id above the tokenizer has no token text, so
    the request skips the detokenization (``detokenize=False``). The function
    always decodes ``output_length`` tokens (``ignore_eos``), as the reference
    does.

    For the image prompt it sends the prompt ids with the one
    ``<|image_pad|>`` and the picture; vLLM expands the placeholder again, and
    the function checks that the expanded ids are the reference ids. A
    teacher-forced re-entry appends tokens after the prompt, and the function
    sends them after the placeholder ids.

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
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve Keye-VL-1.5 through vLLM on Neuron and validate its logits.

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

    # Register the contrib architecture before the engine builds the model.
    # Pass the class, not a "module:Class" string: vLLM inspects a string
    # entry by importing the module in a new subprocess, which cannot import a
    # module loaded from a file location.
    ModelRegistry.register_model(
        ARCHITECTURE, _local_src.load().KeyeVL1_5ForConditionalGeneration
    )

    model_path = _reference.resolve_checkpoint_dir()
    config = _reference.read_config(model_path)
    assert config["architectures"] == [ARCHITECTURE]
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    model_config = SimpleNamespace(torch_dtype=getattr(torch, config["torch_dtype"]))
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = config["vocab_size"]
    # The tokenizer and the image processor are those of the checkpoint, as
    # vLLM loads them with trust_remote_code.
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    image = _reference.make_image()
    patches, grid = _reference.processor_pixels(processor, image)
    assert grid == _reference.IMAGE_GRID, grid
    collapsed_ids, image_ids = _reference.image_prompt_ids(tokenizer, IMAGE_QUESTION)
    items = [{"ids": tokenizer(prompt)["input_ids"]} for prompt in PROMPTS]
    items.append({"ids": image_ids, "patches": patches, "grid": grid})
    # The cache key: a text prompt is keyed by its text, the image prompt by
    # its question and the SHA-256 of the picture pixels.
    prompt_keys = list(PROMPTS) + [
        f"{IMAGE_QUESTION} [image sha256 {_reference.image_digest(image)}]"
    ]

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(items)
        return _reference.compute_goldens(
            model_checkpoint, config, items, output_length, dtype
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
        golden_variant="keye_vl1_5_torch_reference_text_and_image",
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
    # 2048-token prefill, one decode batch size, and one 1024-patch vision
    # encoder block.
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
