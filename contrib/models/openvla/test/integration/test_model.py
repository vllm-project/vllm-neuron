# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the OpenVLA contrib model on Neuron.

The test serves ``openvla/openvla-7b`` through vLLM with the ``vllm-neuron``
plugin and compares the raw per-token logits with a CPU golden reference, as
the template in ``contrib/models/template/test/integration/test_model.py``
does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test loads
the factory from ``src/`` through ``test/_local_src.py`` and registers it with
vLLM's ``ModelRegistry`` before it builds the engine, replacing vLLM's own
``OpenVLAForActionPrediction``. The engine core and the workers inherit that
registration because they are forked from this process; a spawned process
would resolve vLLM's own class, so the test requires the ``fork`` start method.

Prompts
-------
The two text prompts of ``PROMPTS``, and ``IMAGE_PROMPT`` with one 224 x 224
picture that ``test/openvla_reference.py`` draws in code. vLLM's OpenVLA
processor inserts the 256 image tokens after BOS, the vision encoder runs the
image in one 256-token attention block, and the prefill merges the image
embeddings into the prompt. ``max_num_batched_tokens`` equals the 2048-token
model length, so each prompt prefills in one step. The text model has full
causal attention on every layer, so the test has no long-prompt case.

Golden reference
----------------
The checkpoint's own model code is remote code that needs ``timm``, which the
image does not have, so ``compute_fn`` builds the reference on the host CPU:
the transformers ``LlamaForCausalLM`` with the ``language_model.*`` tensors of
the checkpoint, and the image tokens of a plain torch transcription of the timm
towers and the projector (``test/openvla_reference.py``). ``fp32_logits`` is
the FP32 greedy baseline, and ``dtype_logits`` is a BF16 pass teacher-forced
along the FP32 greedy sequence. The cache key holds the SHA-256 of the picture
pixels.

``result.passed`` of ``multi_prompt_logit_validation`` is true when every
prompt passes the two-way check against ``TOL_MAP``, or when an aggregate
check passes. The test then also asserts ``PER_PROMPT_CHECKS`` for every
prompt, and that vLLM inserts the image tokens at the positions of the
reference prompt.

Running
-------
The test runs at TP 16 and LNC 1 on one trn2.48xlarge. Set
``OPENVLA_CHECKPOINT_PATH`` to a local snapshot of the pinned revision;
without it, the test downloads that revision (about 15 GB):

    pytest contrib/models/openvla/test/integration/test_model.py \
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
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
    name = "contrib_openvla_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("openvla_reference")

# The architecture string in the checkpoint's config.json.
ARCHITECTURE = "OpenVLAForActionPrediction"

MODEL_ID = "openvla/openvla-7b"
# The HF revision that the tests and the README pin.
REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
assert REVISION == _reference.REVISION

# 2 Q heads and 2 KV heads of the text model per rank, and 1 head of each
# vision tower.
TENSOR_PARALLEL_SIZE = 16
# Set explicitly so that a different environment default does not change the
# setup. A rank has 12 GiB of HBM at LNC 1.
LOGICAL_NC_CONFIG = 1

MAX_MODEL_LEN = 2048
# One prefill step holds a whole prompt.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# One 224 x 224 image per 256-token encoder attention block, one image per run.
ENCODER_NEURON_CONFIG = {
    "tp_size": TENSOR_PARALLEL_SIZE,
    "num_encoder_input_buckets": [256],
    "encoder_attention_block_size": 256,
}

# Text prompts to validate. The reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]
# The image prompt, in the OpenVLA instruction format.
INSTRUCTION = "pick up the red block and put it in the bowl"
IMAGE_PROMPT = f"In: What action should the robot take to {INSTRUCTION}?\nOut:"

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map. The argmax (divergence) lower bound
# stays strict at 1e-5; the per-K upper bounds bound the top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# True for a prompt when the largest Neuron error against FP32 is below 1.5x
# the largest CPU BF16 error against FP32 (L-inf and L2).
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# The first start compiles the 32-layer text graphs and the 49-block encoder
# graph after the CPU references run; vLLM's default timeouts are too short.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "10800",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _make_compute_fn(config: dict, items: list[dict]):
    """Return the ``compute_fn`` of ``get_cached_reference_goldens``.

    Args:
        config: The ``config.json`` of the checkpoint.
        items: One dict per prompt with ``ids`` (the reference prompt ids, with
            the image tokens) and, for the image prompt, ``pixel_values``.
    """
    import gc

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(items)

        def run(pass_dtype, teachers):
            image_tokens = [
                _reference.image_features(
                    model_checkpoint, item["pixel_values"], pass_dtype
                )
                if "pixel_values" in item
                else None
                for item in items
            ]
            gc.collect()
            model = _reference.build_text_model(
                model_checkpoint, pass_dtype, config["text_config"]
            )
            logits = [
                _reference.text_logits(
                    model,
                    item["ids"],
                    output_length,
                    image_embeds=embeds,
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


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    A spawned child resolves vLLM's own ``OpenVLAForActionPrediction``, which
    has no ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r})."
        )


def _image_prompt_ids(tokenizer) -> list[int]:
    """The OpenVLA prompt ids: BOS, the instruction, the trailing space token."""
    ids = list(tokenizer(IMAGE_PROMPT)["input_ids"])
    assert ids[0] == _reference.BOS_TOKEN_ID
    if ids[-1] != _reference.PROMPT_SUFFIX_ID:
        ids.append(_reference.PROMPT_SUFFIX_ID)
    return ids


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    The tokenizer has fewer ids than the 32064 rows of the LM head, so the
    plugin's ``create_offline_vllm_generate_fn`` would return rows of
    different lengths. This function requests all ``vocab_size`` ids and
    builds each row at that width, skipping detokenization because the ids
    above the tokenizer have no text. It always decodes ``output_length``
    tokens (``ignore_eos``), as the reference does.

    For the image prompt it sends the prompt ids without the image tokens,
    plus the picture, and checks that the ids vLLM expands are the reference
    ids. Teacher-forced tokens go after the prompt ids.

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
                "the image token insertion."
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
    """Serve OpenVLA through vLLM on Neuron and validate its logits.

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

    # Pass the class, not a "module:Class" string: vLLM inspects a string entry
    # in a subprocess, which cannot import a module loaded by file location.
    ModelRegistry.register_model(
        ARCHITECTURE, _local_src.load().OpenVLAForActionPrediction
    )

    model_path = _reference.resolve_checkpoint_dir()
    config = _reference.read_config(model_path)
    assert config["architectures"] == [ARCHITECTURE]
    # The goldens take their target dtype from this config (bfloat16).
    model_config = SimpleNamespace(torch_dtype=getattr(torch, config["torch_dtype"]))
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = config["text_config"]["vocab_size"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    image = _reference.make_image()
    collapsed_ids = _image_prompt_ids(tokenizer)
    image_ids = _reference.expand_prompt(collapsed_ids)
    items = [{"ids": tokenizer(prompt)["input_ids"]} for prompt in PROMPTS]
    items.append({"ids": image_ids, "pixel_values": _reference.pixel_values(image)})
    # The cache key: a text prompt is keyed by its text, the image prompt by
    # its text and the SHA-256 of the picture pixels.
    prompt_keys = list(PROMPTS) + [
        f"{IMAGE_PROMPT} [image sha256 {_reference.image_digest(image)}]"
    ]

    # ``model_id`` only builds the cache key, so it stays the Hub id.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompt_keys,
        output_length=OUTPUT_LENGTH,
        compute_fn=_make_compute_fn(config, items),
        golden_variant="openvla_llama2_text_and_vision_reference",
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
    #     and deterministic.
    #
    # The bucket lists pin compilation to the shapes this case uses: one
    # 2048-token prefill, one decode batch size, and one 256-token vision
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
