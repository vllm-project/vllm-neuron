# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the dots.ocr contrib model on Neuron.

The test serves ``dots-studio/dots.ocr`` (the vision tower and the Qwen2 text
stack) through vLLM with the ``vllm-neuron`` plugin and compares the raw
per-token logits with a HuggingFace golden reference, as
``contrib/models/template`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py``, which loads
that folder by file location, and registers the class with vLLM's
``ModelRegistry`` before it builds the engine (option 1 of
``contrib/README.md``, "How do I register a custom model with vLLM?"). vLLM
ships its own class for ``DotsOCRForCausalLM``; the registration replaces it.
The registration reaches the engine core and the workers because they are
forked from this process and inherit its registry. A spawned process would
resolve vLLM's own class, so the test requires the ``fork`` start method.

The checkpoint ships its config class as remote code
(``configuration_dots.py``), so the engine runs with ``trust_remote_code``.

Prompts
-------
Three prompts, all defined in this file and in ``test/dots_ocr_reference.py``:

1. and 2. The two short text prompts of the merged contrib tests, ``PROMPTS``.
3. An OCR request: a document page of 448 x 448 pixels, drawn in code, and
   the instruction ``OCR_QUESTION`` in the checkpoint's chat template. The
   processor keeps the size, so the vision tower runs 1024 patches (32 x 32)
   in its 2048-row attention block, and the prompt has 256 image tokens.

Each case prefills every prompt in one step (``max_num_batched_tokens``
equals the model length, so segmented prefill is off) and decodes
``OUTPUT_LENGTH`` tokens. The text stack has full attention with no sliding
window or other position-dependent attention feature, so the test has no
long-prompt case. The text prompts have 6 and 11 tokens and the OCR prompt has
268 tokens; longer contexts are not validated by this test.

Golden reference
----------------
``get_cached_reference_goldens`` caches the HF reference logits, which a
``compute_fn`` of this file computes on the host CPU: the transformers
``Qwen2ForCausalLM`` class for the text stack, and the remote-code
``DotsVisionTransformer`` of the checkpoint for the image embeddings (the
remote-code ``DotsOCRForCausalLM`` is not used). ``fp32_logits`` is the FP32
greedy baseline, and ``dtype_logits`` is a BF16 pass teacher-forced along the
FP32 greedy sequence. The cache key holds the SHA-256 of the page pixels, and
``golden_variant`` keeps the key apart from a text-only reference.

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It
is true when every prompt passes the two-way check against ``TOL_MAP``, or
when the aggregate sigma ratio is at most 1.0, or when the aggregate
Bhattacharyya check passes. Because that can pass on the aggregate alone, the
test then asserts the per-prompt FP32 checks of ``PER_PROMPT_CHECKS`` for
every prompt. It also asserts that vLLM expands the image placeholder to the
same token ids as the HF prompt.

Running
-------
The test needs 2 NeuronCores at LNC 1 on one trn2.48xlarge:

    pytest contrib/models/dots_ocr/test/integration/test_model.py \
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Set ``DOTS_OCR_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision (about 6.1 GB) from the
HuggingFace Hub and serves the local snapshot. A first run computes the HF
references on the host CPU and compiles the graphs, which can take longer than
the vLLM and compiler default timeouts, so the test raises them
(``_COMPILE_TIMEOUTS``) unless they are set.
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
    name = "contrib_dots_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("dots_ocr_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "DotsOCRForCausalLM"

MODEL_ID = "dots-studio/dots.ocr"
# The HF revision that the tests and the README pin. Without
# DOTS_OCR_CHECKPOINT_DIR, the test downloads this revision and serves the
# local snapshot.
REVISION = "c0111ce6bc07803dbc267932ffef0ae3a51dc951"

# Text stack: 12 Q heads and 2 KV heads of 128. TP 2 gives each rank 6 Q heads
# and 1 KV head. Vision tower: 12 heads, so encoder TP 2 gives each rank 6.
TENSOR_PARALLEL_SIZE = 2
# The LNC degree. vLLM Neuron 0.32 defaults to 1, but a Kubernetes device
# plugin can set NEURON_LOGICAL_NC_CONFIG=2, so the test sets it explicitly.
# At LNC 1 each rank has one physical NeuronCore and 12 GiB of HBM; the BF16
# weights (about 6.1 GB) take about 3 GB per rank at TP 2.
LOGICAL_NC_CONFIG = 1

# The model length of both cases. The checkpoint's max_position_embeddings is
# 131072; contexts above the tested prompts are untested.
MAX_MODEL_LEN = 2048
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# The vision tower runs one image in one attention block of this many patch
# rows. max_pixels makes the processor resize a larger image to fit it.
VISION_BLOCK = 2048
MAX_PIXELS = VISION_BLOCK * 14 * 14
ENCODER_NEURON_CONFIG = {
    "num_encoder_input_buckets": [VISION_BLOCK],
    "encoder_attention_block_size": VISION_BLOCK,
    "tp_size": TENSOR_PARALLEL_SIZE,
}

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]
OCR_QUESTION = _reference.OCR_QUESTION
# The page of the OCR prompt: 32 x 32 patches, 16 x 16 merged image tokens.
PAGE_IMAGE_TOKENS = 256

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
# graph, 300 s for one model execution) are too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


# =============================================================================
# Test helpers
# =============================================================================


def _make_compute_fn(items: list[dict]):
    """Return the ``compute_fn`` of ``get_cached_reference_goldens``.

    Args:
        items: One dict per prompt with ``ids`` (the HF prompt ids) and, for
            the OCR prompt, ``pixel_values`` and ``grid_thw``.
    """

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(items)
        return _reference.compute_goldens(model_checkpoint, dtype, output_length, items)

    return compute_fn


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``DotsOCRForCausalLM`` class, which has no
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
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    The plugin's ``create_offline_vllm_generate_fn`` requests
    ``tokenizer.vocab_size`` logprobs and sizes each row from the largest id it
    gets back. The Qwen2 tokenizer of dots.ocr has 151,643 base tokens, and the
    model scores 151,936 ids, so each step would return a different subset and
    rows of different lengths. This function requests all ``vocab_size`` ids
    and builds each row with that length, the width of the HF reference.

    The HF reference decodes ``output_length`` tokens without stopping at an
    end-of-sequence token, so this function sets ``ignore_eos`` to decode the
    same number of tokens. It also sends the image of the OCR prompt: it
    collapses the image token run of the HF prompt ids to one token, vLLM
    expands it again, and the function checks that the expanded ids are the
    HF ids.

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
            logprobs=vocab_size,
            ignore_eos=True,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output, ids in zip(outputs, input_ids):
            assert list(output.prompt_token_ids) == list(ids), (
                "vLLM's prompt ids differ from the HF prompt ids. Check the "
                "image placeholder expansion and max_pixels."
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


# Batch 1 and batch 4 (through ``replicate_to_batch_size``) at the 2048-token
# model length. Each pair compiles its own graphs, so the list stays short.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve dots.ocr through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
    from transformers import AutoConfig, AutoTokenizer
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
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().DotsOCRForCausalLM)

    # A local snapshot of REVISION: DOTS_OCR_CHECKPOINT_DIR, or a download.
    assert _reference.REVISION == REVISION
    model_path = _reference.resolve_checkpoint_dir()
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = model_config.vocab_size
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    page = _reference.make_page_image()
    pixel_values, grid_thw = _reference.reference_pixel_values(
        model_path, page, max_pixels=MAX_PIXELS
    )
    assert grid_thw.tolist() == [[1, 32, 32]]
    page_ids = _reference.image_prompt_ids(
        model_path, tokenizer, _reference.image_tokens(page), OCR_QUESTION
    )
    assert page_ids.count(_reference.IMAGE_TOKEN_ID) == PAGE_IMAGE_TOKENS
    # The Qwen2 tokenizer adds no special tokens, so these are the prompt ids.
    items = [{"ids": tokenizer(prompt)["input_ids"]} for prompt in PROMPTS]
    items.append({"ids": page_ids, "pixel_values": pixel_values, "grid_thw": grid_thw})
    # The cache key: a text prompt is keyed by its text, the OCR prompt by its
    # question and the SHA-256 of the page pixels.
    prompt_keys = PROMPTS + [
        f"{OCR_QUESTION} [page sha256 {_reference.image_digest(page)}]"
    ]

    # Compute (or load from cache) the HuggingFace reference logits. ``model_id``
    # only builds the golden cache key, so it stays the Hub id while the
    # checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompt_keys,
        output_length=OUTPUT_LENGTH,
        compute_fn=_make_compute_fn(items),
        golden_variant="dots_ocr_text_and_page",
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
    # max_num_batched_tokens equals seq_len, so each prompt prefills in one
    # step. The bucket lists pin compilation to the shapes this case uses: one
    # 2048-token prefill, one decode batch size, and one 2048-patch vision
    # encoder block.
    llm = LLM(
        model=model_path,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs={"max_pixels": MAX_PIXELS},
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
            prompts_multimodal_inputs=[None, None, [{"image": page}]],
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
        n_prompts = len(result.per_prompt_results)
        assert n_prompts == len(items)
        for check in PER_PROMPT_CHECKS:
            value = result.aggregate_metrics.get(check)
            assert value == f"{n_prompts}/{n_prompts}", (
                f"{check} is {value} for parameters: {batch_size=}, {seq_len=}"
            )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
