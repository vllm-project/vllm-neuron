# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the contrib MiMo-V2-Flash model on Neuron.

The test serves ``XiaomiMiMo/MiMo-V2-Flash`` through vLLM with the
``vllm-neuron`` plugin and compares the raw per-token logits against a
HuggingFace golden reference, in the shape of the contrib template.

Scope
-----
* One trn2.48xlarge, TP 64 at LNC 2 (all 64 logical NeuronCores, 128 physical
  cores). MiMo-V2-Flash has 64 Q heads, 4 KV heads in the 9 full-attention
  layers and 8 KV heads in the 39 sliding-window layers. TP 64 gives 1 Q head
  and 1 KV head per rank (each full-layer KV head on 16 ranks, each
  sliding-layer KV head on 8 ranks), and 4 of the 256 experts per rank. The FP8
  checkpoint becomes about 618 GB of BF16 weights (the multi-token prediction
  modules are not loaded), about 9.9 GB per rank, and LNC 2 gives each rank
  24 GiB of HBM. The test sets ``logical_nc_config`` to 2.
* ``HF_OVERRIDES`` clears ``quantization_config``: the model converts the FP8
  weights to BF16 itself at load time, and vLLM Neuron does not accept the
  ``fp8`` quantization method of the checkpoint config.
* A 2,048-token model length at batch 1 and batch 4. ``max_num_batched_tokens``
  equals the model length, so each prompt prefills in one step.
* Three prompts: the two short template prompts, and one prompt of 300 to 400
  tokens. 39 of the 48 layers attend over a 128-token sliding window, which the
  short prompts (6 and 11 tokens, plus 16 decoded tokens) do not reach. The long
  prompt crosses the window in the prefill and in every decode step. Logit
  accuracy at longer prompts is untested.
* 16 decoded tokens for each prompt and the template tolerance map.

The test asserts ``result.passed``. ``result.passed`` is true when every prompt
passes its two-way check against ``TOL_MAP``, or when the aggregate sigma
ratio (``agg_sigma_ratio``) is at most 1.0, or when the aggregate
Bhattacharyya check (``agg_bc``) passes. A case can pass on an aggregate
score while a prompt fails its two-way check, so the test also asserts the
per-prompt checks ``PER_PROMPT_CHECKS`` for every prompt.

HF reference
------------
The reference is the transformers ``MiMoV2FlashForCausalLM`` (not the remote
code of the checkpoint) with eager attention, the transformers attention that
applies the sinks, loaded on CPU. The transformers FP8 loader needs
``accelerate``, which the vLLM Neuron image does not install, and it derives
the block height from the shape of the scale grid, which gives 96-row blocks
for the full-layer ``k_proj`` (its grid has 128 + 64 rows for each head). So
``SingleLoadReference`` (in ``test/mimo_v2_flash_test_utils.py``) loads the
checkpoint without its ``quantization_config`` and applies each
``weight_scale_inv`` with
``(fp8.float() * scale).to(dtype)`` over the grid of the weight. It loads the
model one time in FP32 (about 1.24 TB of host memory) and casts that copy in
place to BF16 for the second pass. The cast gives the weights of a BF16 load.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py`` and
registers the class with vLLM's ``ModelRegistry`` before it builds the engine
(Option 1 of ``contrib/README.md``, "How do I register a custom model with
vLLM?"). The engine core and the workers inherit the registration because
they are forked from this process. vLLM ships its own
``MiMoV2FlashForCausalLM``, so a spawned child would build vLLM's class
instead. The test therefore skips unless ``VLLM_WORKER_MULTIPROC_METHOD`` is
unset or ``fork``.

Running
-------
Serving the model needs one trn2.48xlarge. The first run computes the HF
reference on CPU and compiles the Neuron graphs, so raise the engine-start,
compile and first-step time limits::

    NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \\
    NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \\
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \\
        pytest contrib/models/mimo_v2_flash/test/integration/test_model.py \\
        -v -s --timeout=28800

Set ``MIMO_V2_FLASH_CHECKPOINT_DIR`` to a local snapshot of the pinned
revision. Without it, the test downloads the pinned revision from the Hugging
Face Hub (about 313 GB of FP8 weights).
"""

import importlib.util
import os
import pathlib
import sys

import pytest
import torch
from mimo_v2_flash_test_utils import SingleLoadReference


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_mimo_v2_flash_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "MiMoV2FlashForCausalLM"

MODEL_ID = "XiaomiMiMo/MiMo-V2-Flash"
# The HF revision that the tests and the README pin.
REVISION = "7bcd25152243a37043045e8196144c8b65e11494"
# A local snapshot of REVISION. When unset, the test downloads REVISION.
CHECKPOINT_ENV = "MIMO_V2_FLASH_CHECKPOINT_DIR"

# One trn2.48xlarge, TP 64 at LNC 2: 64 Q heads, and 4 (full layers) or 8
# (sliding layers) KV heads, so each rank has 1 Q head and 1 KV head.
TENSOR_PARALLEL_SIZE = 64
LOGICAL_NC_CONFIG = 2

# Leave vLLM quantization off: the model converts the FP8 weights to BF16 at
# load time.
HF_OVERRIDES = {"quantization_config": {}}

# The model length of both cases.
CONTEXT_LENGTH = 2048

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The sliding window of the checkpoint. The long prompt must be longer.
SLIDING_WINDOW = 128
LONG_PROMPT_MIN_TOKENS = 300
LONG_PROMPT_MAX_TOKENS = 400

# A long prompt of plain prose. Its token count is checked against
# LONG_PROMPT_MIN_TOKENS and LONG_PROMPT_MAX_TOKENS with the checkpoint's
# tokenizer, so that it crosses the sliding window.
LONG_PROMPT = (
    "The village stood at the bend of a slow river, and for three hundred years "
    "its people ground their grain at a water mill on the north bank. The mill "
    "had a wooden wheel as tall as two men, a stone weir that held back the "
    "river, and a narrow channel that carried the water to the wheel. In spring "
    "the river rose with melted snow from the hills, and the miller opened a "
    "side gate so that the extra water could pass the wheel without breaking "
    "it. In late summer the river fell, and the wheel turned so slowly that the "
    "miller could grind only in the early morning, when the pond above the weir "
    "had filled during the night.\n\n"
    "Inside the mill, the turning wheel drove a long shaft of oak. Wooden gears "
    "on the shaft turned an upright spindle, and the spindle turned the upper "
    "of two flat millstones. The lower stone did not move. Grain fell from a "
    "hopper through a hole in the center of the upper stone, and the grooves "
    "cut into the faces of the stones carried the flour outward to the edge, "
    "where it dropped into a wooden trough. Every few weeks the miller lifted "
    "the upper stone with a crane and cut the grooves again with a small steel "
    "pick, because the stones wore smooth and then crushed the grain instead "
    "of cutting it.\n\n"
    "Farmers brought their grain on carts and paid the miller with a share of "
    "the flour instead of with coins. The share was fixed by custom, one part "
    "in sixteen, and a wooden measure that hung by the door showed its size. "
    "In a good year the mill ran from dawn until dark for weeks after the "
    "harvest, and the carts waited in a line along the river road.\n\n"
    "Question: Why did the miller open the side gate in spring, and how was "
    "the miller paid?\nAnswer:"
)

# The prompts to validate. The HF reference logits come from these same
# prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
    LONG_PROMPT,
]

# The template tolerance map. The argmax (divergence) lower bound stays at the
# strict 1e-5: a nonzero divergence is a real correctness bug and must not be
# widened to hide it.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Per-prompt checks of the three-way validation. Each one compares the
# largest error of one prompt against 1.5x the largest error of the CPU BF16
# reference for the same prompt.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# The golden cache key of this reference (transformers class, chunk-aware FP8
# dequantization, one FP32 load). It keeps these goldens apart from the
# default loader.
GOLDEN_VARIANT = "transformers-eager-chunked-fp8-dequant-fp32-load"

# Deterministic results across runs.
torch.manual_seed(42)


def _checkpoint_path() -> str:
    """Return a local directory that holds the pinned checkpoint revision."""
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


def _require_fork_start_method() -> None:
    """Skip unless vLLM's child processes inherit this process's registry.

    The registration below reaches the engine core and the workers only when
    they are forks of this process. vLLM ships its own
    ``MiMoV2FlashForCausalLM``, so a spawned child would resolve that class,
    which has no ``from_configs``, and fail with an error that does not name
    the cause.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.skip(
            f"This test registers {ARCHITECTURE!r} in this process, which reaches "
            f"vLLM's child processes only with the fork start method. "
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. Unset it, or install the "
            f"folder (pip install -e contrib/models/mimo_v2_flash) and serve the "
            f"model."
        )


def _check_long_prompt(tokenizer) -> None:
    """Check that the long prompt crosses the sliding window."""
    ids = tokenizer([LONG_PROMPT], return_tensors="pt", padding=True)["input_ids"]
    n = ids.shape[1]
    assert LONG_PROMPT_MIN_TOKENS <= n <= LONG_PROMPT_MAX_TOKENS, (
        f"The long prompt has {n} tokens, outside "
        f"[{LONG_PROMPT_MIN_TOKENS}, {LONG_PROMPT_MAX_TOKENS}]."
    )
    assert n > 2 * SLIDING_WINDOW, (
        f"The long prompt has {n} tokens and does not cross the "
        f"{SLIDING_WINDOW}-token sliding window."
    )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.

    * That helper requests ``tokenizer.vocab_size`` logprobs and sizes each
      row from the largest id it gets back. The model scores 152,576 ids, and
      the tokenizer reports 151,643, so a row would miss ids. This function
      requests all ``vocab_size`` ids and builds every row with that width,
      the width of the HF reference.
    * The HF reference decodes exactly ``output_length`` tokens and does not
      stop at the end-of-text token. This function sets ``ignore_eos=True``,
      so that vLLM also returns ``output_length`` tokens for each prompt.

    Args:
        llm: The running vLLM ``LLM``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (``config.vocab_size``).

    Returns:
        ``generate_fn(input_ids) -> (logits, sampled_token_ids)``. ``logits``
        has the shape ``[output_length, num_prompts, vocab_size]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in input_ids]
        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            logprobs=vocab_size,
            ignore_eos=True,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.token_ids) == output_length, (
                f"vLLM returned {len(completion.token_ids)} tokens, expected "
                f"{output_length}."
            )
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                assert len(logprob_dict) == vocab_size, (
                    f"Step {step} returned {len(logprob_dict)} logprobs, expected "
                    f"all {vocab_size}. Check max_logprobs=-1."
                )
                row = torch.full((vocab_size,), -float("inf"))
                row[torch.tensor(list(logprob_dict.keys()))] = torch.tensor(
                    [lp.logprob for lp in logprob_dict.values()]
                )
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# TP 64 at LNC 2 with the 2,048-token model length, at batch 1 and at batch 4.
# Each pair compiles its own graphs, so the list stays short.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, CONTEXT_LENGTH),
        (4, CONTEXT_LENGTH),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve MiMo-V2-Flash through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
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

    # Register the contrib architecture before the engine builds the model.
    # This replaces vLLM's own entry for the same architecture string.
    #
    # Pass the class object, not the ``"module:Class"`` string form: vLLM
    # inspects a string registration by importing it in a fresh interpreter,
    # which cannot import a module that ``_local_src`` loaded from a file
    # location. A class object is inspected in this process instead.
    ModelRegistry.register_model(
        ARCHITECTURE, getattr(_local_src.src_package(), ARCHITECTURE)
    )

    model_path = _checkpoint_path()

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # The engine serves BF16, so the same-dtype reference is BF16.
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        # The reference tokenizes one prompt per call, so the pad token does
        # not change the input ids.
        tokenizer.pad_token = tokenizer.eos_token
    _check_long_prompt(tokenizer)

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=SingleLoadReference(),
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
    # The two bucket lists pin compilation to the one shape this case uses.
    llm = LLM(
        model=model_path,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        hf_overrides=HF_OVERRIDES,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [seq_len],
                "num_seqs_buckets": [batch_size],
            },
        },
    )
    try:
        generate_fn = _full_vocab_generate_fn(
            llm, OUTPUT_LENGTH, model_config.vocab_size
        )
        prompts_input_ids = [
            [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
        ]
        result = multi_prompt_logit_validation(
            prompts_input_ids=prompts_input_ids,
            generate_fn=generate_fn,
            prompts_expected_logits=cached_goldens["dtype_logits"],
            prompts_baseline_logits=cached_goldens["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=batch_size,
            tol_map=TOL_MAP,
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
        n_prompts = len(result.per_prompt_results)
        for check in PER_PROMPT_CHECKS:
            value = result.aggregate_metrics.get(check)
            assert value == f"{n_prompts}/{n_prompts}", (
                f"{check} is {value} for parameters: {batch_size=}, {seq_len=}"
            )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
