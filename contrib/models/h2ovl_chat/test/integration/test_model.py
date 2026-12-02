# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the H2OVL-Mississippi contrib model on Neuron.

The test serves ``h2oai/h2ovl-mississippi-2b`` through vLLM with the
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
ships its own class for ``H2OVLChatModel``; the registration replaces it. The
registration reaches the engine core and the workers because they are forked
from this process and inherit its registry. A spawned process would resolve
vLLM's own class, so the test requires the ``fork`` start method.

Prompts and lengths
-------------------
Three prompts, each followed by ``OUTPUT_LENGTH`` generated tokens:

1. and 2. The two short text prompts of ``PROMPTS``.
3. An image prompt: ``IMAGE_PROMPT`` (the checkpoint's ``h2ogpt2`` chat
   format) with one 448x448 picture that ``h2ovl_chat_reference.make_image``
   draws in code. vLLM's H2OVL processor cuts the picture with the
   checkpoint's default multi-scale adaptive cropping (``use_msac``) into 5
   tiles (the 4 crops of a 2x2 grid and a thumbnail) and expands the ``<image>``
   placeholder to ``<img>``, 1280 ``<IMG_CONTEXT>`` tokens and ``</img>``.
   The vision encoder runs the 5 tiles in its 16-tile graph (encoder DP 4, so
   4 tiles on each DP rank), and the prefill merges the 1280 image tokens into
   the prompt.

Both cases use a 4096-token model length. ``max_num_batched_tokens`` is also
4096, so each prompt prefills in one step and segmented prefill stays off.
The Mistral decoder of the checkpoint has full causal attention on every layer
(``sliding_window`` is null, and there is no ALiBi and no chunked or local
attention), so the test has no long-prompt case. The longest prompt (the
image prompt) has about 1,300 tokens; logit accuracy at longer prompts is
untested. The test prints the length of each prompt.

Golden reference
----------------
The checkpoint's own model code is remote code, so
``get_cached_reference_goldens`` gets a ``compute_fn`` of this file, which runs
on the host CPU: the text reference is the transformers ``MistralForCausalLM``
with the ``language_model.*`` tensors of the checkpoint, and the image tokens
come from a plain torch transcription of the checkpoint's InternViT encoder,
the pixel shuffle and the ``mlp1`` projector
(``test/h2ovl_chat_reference.py``). The tiles come from the same vLLM H2OVL
image function that the engine's processor runs. ``fp32_logits`` is the FP32
greedy baseline, and ``dtype_logits`` is a BF16 pass (vision encoder and text
decoder) teacher-forced along the FP32 greedy sequence. The cache key holds the
SHA-256 of the picture pixels, and ``golden_variant`` keeps the key apart from
goldens of other reference code.

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It is
true when every prompt passes the two-way check against ``TOL_MAP``, or when
the aggregate sigma ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes. Its ``generate_fn`` also asserts that vLLM expands the image
placeholder to the same token ids as the reference prompt.

Running
-------
The test runs at TP 16 and LNC 2 (``logical_nc_config`` 2) on one
trn2.48xlarge: 16 of the 64 logical NeuronCores, which are 32 physical
NeuronCores, with 24 GiB of HBM per rank:

    pytest contrib/models/h2ovl_chat/test/integration/test_model.py \
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Set ``H2OVL_CHAT_CHECKPOINT_PATH`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision (about 4.3 GB) from the
HuggingFace Hub. A first run computes the references on the host CPU and
compiles the graphs, which can take longer than the vLLM and compiler default
timeouts, so the test raises them (``_COMPILE_TIMEOUTS``) unless they are set.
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
    name = "contrib_h2ovl_chat_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("h2ovl_chat_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "H2OVLChatModel"

MODEL_ID = "h2oai/h2ovl-mississippi-2b"
# The HF revision that the tests and the README pin. Without
# H2OVL_CHAT_CHECKPOINT_PATH, the test downloads this revision and serves the
# local snapshot.
REVISION = "50fe0c0661b595aaf709a8a6b92fc5c207a681e4"
assert REVISION == _reference.REVISION

# Text decoder: 32 Q heads and 8 KV heads. TP 16 gives each rank 2 Q heads and
# 1 KV head, which two ranks share. Vision encoder: 16 heads at encoder TP 4
# (4 heads on each rank) and encoder DP 4.
TENSOR_PARALLEL_SIZE = 16
# The LNC degree, set explicitly (vLLM Neuron 0.32 defaults to 1). At encoder
# TP 4 x DP 4, each encoder DP group holds ranks 4 apart ([0, 4, 8, 12], ...).
# At LNC 1 a Trn2 device holds 8 logical cores, and vLLM Neuron refuses a group
# with a rank stride of 4 that spans devices: the runtime cannot build its
# collective. At LNC 2 a device holds 4 logical cores, and the stride of 4
# puts one rank of the group on each of 4 devices, a shape that it accepts.
# A rank has 24 GiB of HBM at LNC 2; the BF16 weights are about 4.3 GB, under
# 0.5 GB per rank at TP 16.
LOGICAL_NC_CONFIG = 2

# The model length of both cases.
MAX_MODEL_LEN = 4096
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# The vision encoder runs one 448x448 tile (32 x 32 patches) in each attention
# block, in one 16-tile graph, which holds the largest image of the processor
# (13 tiles).
ENCODER_NEURON_CONFIG = {
    "tp_size": 4,
    "dp_size": 4,
    "num_encoder_input_buckets": [16 * 1024],
    "encoder_attention_block_size": 1024,
}

# Text prompts to validate. The reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]
# The image prompt. ``<image>`` marks the picture of make_image().
IMAGE_PROMPT = "<|prompt|><image>\nDescribe the picture.<|end|><|answer|>"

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

# The first start compiles the text graphs and the encoder graph, and the
# references run first. vLLM's defaults (600 s for the engine start, 600 s for
# the compile of one graph, 300 s for one model execution) can be too short
# for that.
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


def _make_compute_fn(config: dict, items: list[dict]):
    """Return the ``compute_fn`` of ``get_cached_reference_goldens``.

    Args:
        config: The ``config.json`` of the checkpoint.
        items: One dict per prompt with ``ids`` (the reference prompt ids) and,
            for the image prompt, ``pixel_values``.
    """
    import gc

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(items)
        image_token_id = tokenizer.convert_tokens_to_ids(_reference.IMG_CONTEXT)

        def run(pass_dtype, teachers):
            image_tokens = [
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
                    image_embeds=embeds,
                    image_token_id=image_token_id,
                    teacher=None if teachers is None else teachers[i],
                )
                for i, (item, embeds) in enumerate(zip(items, image_tokens))
            ]
            del model
            gc.collect()
            return logits

        fp32_logits = run(torch.float32, None)
        teachers = [logits.argmax(dim=-1)[:, 0].tolist() for logits in fp32_logits]
        dtype_logits = run(dtype, teachers)
        return {
            "input_ids": [[list(item["ids"])] for item in items],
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
    it and resolves vLLM's own ``H2OVLChatModel`` class, which has no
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

    The plugin's ``create_offline_vllm_generate_fn`` requests
    ``tokenizer.vocab_size`` logprobs and sizes each row from the largest id it
    gets back. ``tokenizer.vocab_size`` (32000) leaves out the 10 added tokens
    of the 32010 rows of the LM head, so the rows would be narrower than the
    reference. This function requests all ``vocab_size`` ids and builds each
    row with that length, the width of the reference. The request skips the
    detokenization (``detokenize=False``). The function always decodes
    ``output_length`` tokens (``ignore_eos``), as the reference does.

    For the image prompt it sends the prompt ids with the one ``<image>``
    placeholder and the picture; vLLM expands the placeholder again, and the
    function checks that the expanded ids are the reference ids. A teacher
    forced re-entry appends tokens after the prompt, and the function sends
    them after the placeholder ids.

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


# Batch 1 and batch 4 at the 4096-token model length. Each pair compiles its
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
    """Serve H2OVL-Mississippi through vLLM on Neuron and validate its logits.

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
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().H2OVLChatModel)

    model_path = _reference.resolve_checkpoint_dir()
    config = _reference.read_config(model_path)
    assert config["architectures"] == [ARCHITECTURE]
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    model_config = SimpleNamespace(torch_dtype=getattr(torch, config["torch_dtype"]))
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = config["llm_config"]["vocab_size"]
    # The checkpoint's config class is remote code. vLLM loads the tokenizer
    # with trust_remote_code as well, so both see the same tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    image = _reference.make_image()
    pixel_values = _reference.pixel_values(image, config)
    collapsed_ids, image_ids = _reference.image_prompt_ids(
        tokenizer, IMAGE_PROMPT, pixel_values.shape[0]
    )
    items = [{"ids": tokenizer(prompt)["input_ids"]} for prompt in PROMPTS]
    items.append({"ids": image_ids, "pixel_values": pixel_values})
    assert max(len(item["ids"]) for item in items) + OUTPUT_LENGTH <= seq_len
    print(f"Prompt lengths in tokens: {[len(item['ids']) for item in items]}")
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
        golden_variant="h2ovl_chat_mistral_text_and_vision_reference",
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
    # 4096-token prefill, one decode batch size, and one 16-tile vision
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
