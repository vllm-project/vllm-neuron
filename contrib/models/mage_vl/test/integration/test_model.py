# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Mage-VL contrib model, served through vLLM on Neuron.

The test serves ``microsoft/Mage-VL`` with the implementation in
``contrib/models/mage_vl/src/`` and compares the raw per-token logits with a
CPU golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test loads
the factory from ``src/`` through ``test/_local_src.py`` and registers it with
``ModelRegistry`` before it builds the engine. vLLM has no class of its own
for this architecture. The registration reaches the engine core and the
workers because they are forked from this process; a spawned process would
not have it, so the test requires the ``fork`` start method.

Prompts
-------
The two text prompts of ``PROMPTS`` and one image prompt: the chat-template
text of one user turn with ``IMAGE_QUESTION`` and the 448 x 448 picture that
``mage_vl_reference.make_image`` draws. vLLM's processor expands its
``<|image_pad|>`` to 196 image tokens, and the vision tower runs the 784
patches in one attention block. Each prompt prefills in one step at the
2048-token model length and generates ``OUTPUT_LENGTH`` tokens.

Golden reference
----------------
``compute_fn`` runs the checkpoint's own HuggingFace code
(``trust_remote_code``) on the host CPU: ``MageVLForConditionalGeneration``
for the logits, and the image path of ``MageVLProcessor`` (its
``Qwen2VLImageProcessor`` and the patch positions of
``video_processing_mage_vl.py``) for the image inputs.
``fp32_logits`` is the FP32 greedy baseline, and ``dtype_logits`` is a BF16
pass teacher-forced along the FP32 greedy sequence. The cache key holds the
SHA-256 of the picture pixels and ``golden_variant``.

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``: every
prompt passes the two-way check against ``TOL_MAP``, or an aggregate check
passes. The generate function also asserts that vLLM expands the image
placeholder to the token ids of the reference prompt.

Running
-------
TP 16 and LNC 1 on one trn2.48xlarge (16 of its 128 logical NeuronCores),
with the vision tower at encoder TP 16 on the same ranks:

    pytest contrib/models/mage_vl/test/integration/test_model.py \
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Set ``MAGE_VL_CHECKPOINT_PATH`` to a local snapshot of the pinned revision;
otherwise the test downloads it (about 9.5 GB). The first run computes the
references on the host CPU and compiles the graphs, so the test raises the vLLM
and compiler timeouts (``_COMPILE_TIMEOUTS``) unless they are set.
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
    name = "contrib_mage_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("mage_vl_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "MageVLForConditionalGeneration"

MODEL_ID = "microsoft/Mage-VL"
# The HF revision that the tests and the READMEs pin. MAGE_VL_CHECKPOINT_PATH
# overrides the download with a local snapshot of it.
REVISION = "d88b153285f1633a61b2f693c59c8576693af185"
assert (MODEL_ID, REVISION) == (_reference.MODEL_ID, _reference.REVISION)

# Text decoder: 32 Q heads and 8 KV heads. TP 16 gives each rank 2 Q heads
# and 1 KV head (each KV head on 2 ranks). Vision tower: 16 heads at encoder
# TP 16, 1 on each rank.
TENSOR_PARALLEL_SIZE = 16
# Set explicitly because a Kubernetes device plugin can set
# NEURON_LOGICAL_NC_CONFIG=2. At LNC 1 a rank has 12 GiB of HBM.
LOGICAL_NC_CONFIG = 1

# The model length of both cases.
MAX_MODEL_LEN = 2048
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# The vision tower runs the 784 patches of one 448 x 448 image in one
# attention block of 1024 patches, one image per request.
ENCODER_NEURON_CONFIG = {
    "tp_size": TENSOR_PARALLEL_SIZE,
    "num_encoder_input_buckets": [1024],
    "encoder_attention_block_size": 1024,
}
LIMIT_MM_PER_PROMPT = {"image": 1, "video": 0}
# The image processor resizes an image to at most 1024 patches (512 x 512
# pixels), so that every image fits one attention block. The test picture is
# smaller and keeps its size.
MM_PROCESSOR_KWARGS = {"max_pixels": 262144}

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
# graph, 300 s for one model execution) are too short for the first start.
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
    it, and vLLM has no class of its own for the architecture.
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
    largest id it gets back, and the tokenizer has fewer ids than the 151936
    rows of the LM head. This function requests all ``vocab_size`` ids and
    builds each row with that width, the width of the reference. It skips the
    detokenization, because an id above the tokenizer has no token text, and
    always decodes ``output_length`` tokens (``ignore_eos``), as the reference
    does.

    For the image prompt it sends the prompt ids with the one
    ``<|image_pad|>`` and the picture, and checks that vLLM's expanded ids are
    the reference ids. Tokens that a teacher-forced re-entry appends go after
    the placeholder ids.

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
    """Serve Mage-VL through vLLM on Neuron and validate its logits.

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
        ARCHITECTURE, _local_src.load().MageVLForConditionalGeneration
    )

    model_path = _reference.resolve_checkpoint_dir()
    config = _reference.read_config(model_path)
    assert config["architectures"] == [ARCHITECTURE]
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    model_config = SimpleNamespace(torch_dtype=getattr(torch, config["dtype"]))
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = config["text_config"]["vocab_size"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    processor = _reference.load_processor(model_path, **MM_PROCESSOR_KWARGS)

    image = _reference.make_image()
    image_item = _reference.image_item(processor, IMAGE_QUESTION, image)
    assert image_item["image_grid_thw"].tolist() == [list(_reference.IMAGE_GRID)]
    pad = tokenizer.convert_tokens_to_ids(_reference.IMAGE_PAD)
    assert image_item["ids"].count(pad) == _reference.NUM_IMAGE_TOKENS
    assert image_item["collapsed_ids"].count(pad) == 1
    items = [{"ids": tokenizer(prompt)["input_ids"]} for prompt in PROMPTS]
    items.append(image_item)
    # The cache key: a text prompt is keyed by its text, the image prompt by
    # its question and the SHA-256 of the picture pixels.
    prompt_keys = list(PROMPTS) + [
        f"{IMAGE_QUESTION} [image sha256 {_reference.image_digest(image)}]"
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
        golden_variant="mage_vl_hf_remote_code_text_and_image",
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
    # attention block.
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
            "collapsed_ids": image_item["collapsed_ids"],
            "expanded_ids": image_item["ids"],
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
