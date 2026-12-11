# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the DeepSeek-V4-Flash contrib model on Neuron.

The test serves ``deepseek-ai/DeepSeek-V4-Flash`` with the implementation in
``contrib/models/deepseek_v4_flash/src/`` and compares the raw per-token
logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Scope
-----
* One trn2.48xlarge, TP 64 at LNC 2: each rank holds 1 of the 64 query heads
  with a copy of the shared K=V head, 4 of the 256 routed experts of each
  layer and 1/64 of the shared expert, about 10.6 GB of BF16 weights after
  the load-time dequantization. LNC 2 gives each rank 24 GiB of HBM.
* A model length of 2,048 tokens (the factory limit), at batch 1 and batch 4.
  ``max_num_batched_tokens`` equals the model length, so each prompt prefills
  in one step.
* Two short prompts and one long prompt of 1,792 to 1,856 tokens, 16 decoded
  tokens each. The long prompt crosses the 128-token sliding window of every
  layer and gives 14 compressed entries in each HCA layer and up to 467 in
  each CSA layer. It asks for its own first line, which is outside the
  sliding window when the model answers, so only the compressed entries carry
  that line.

The test asserts ``result.passed``: every prompt passes its two-way check
against ``TOL_MAP``, or the aggregate sigma ratio is at most 1.0, or the
aggregate Bhattacharyya check passes.

The HF reference runs on the host CPU (``dsv4f_test_utils.hf_reference_model``):
the FP32 model needs about 1.2 TB of host memory and the BF16 pass about
600 GB, one after the other. ``VLLM_NEURON_GOLDEN_CACHE_DIR`` keeps the
reference logits between runs.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
loads the factory from ``src/`` through ``test/_local_src.py`` and registers
it with ``ModelRegistry`` before it builds the engine (option 1 in
``contrib/README.md``). The engine core and the workers inherit the
registration because they are forked from this process. vLLM also ships a
``DeepseekV4ForCausalLM``, so a spawned child would build vLLM's class; the
test fails early unless ``VLLM_WORKER_MULTIPROC_METHOD`` is unset or ``fork``.

Running
-------
The first run compiles the Neuron graphs, so raise the time limits::

    NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \\
    NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \\
    TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=7200 \\
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \\
        pytest contrib/models/deepseek_v4_flash/test/integration/test_model.py \\
        -v -s --timeout=36000

Set ``DEEPSEEK_V4_FLASH_CHECKPOINT_PATH`` to a local snapshot of the pinned
revision; otherwise the test downloads it from the Hugging Face Hub.
"""

import os

import pytest
import torch

from _local_src import src_package
from dsv4f_test_utils import ARCHITECTURE, MODEL_ID, REVISION, hf_reference_model

# A local snapshot of REVISION. When unset, the test downloads REVISION.
CHECKPOINT_ENV = "DEEPSEEK_V4_FLASH_CHECKPOINT_PATH"

# One trn2.48xlarge, TP 64 at LNC 2 (see the module docstring).
TENSOR_PARALLEL_SIZE = 64
LOGICAL_NC_CONFIG = 2

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The model length of both cases, the largest that the factory accepts.
CONTEXT_LENGTH = 2048
BLOCK_SIZE = 32

# The prompts to validate. The HF reference logits come from these same
# prompts, so no expected text or logits are hard-coded here. The two short
# prompts have 24 and 11 tokens; _long_prompt below builds the third prompt
# from fixed word lists.
PROMPTS = [
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
    "A short summary of the history of the printing press:",
]

# The token range of the long prompt.
MAX_LONG_PROMPT_TOKENS = 1856
MIN_LONG_PROMPT_TOKENS = 1792

# The BF16 tolerance map. The argmax (divergence) lower bound stays at the
# strict 1e-5: a nonzero divergence is a real correctness bug and must not be
# widened to hide it.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The reference loads the checkpoint with the HuggingFace dequantization and
# eager attention. The variant keeps these goldens apart from other entries.
GOLDEN_VARIANT = f"hf-dequant-eager-rev-{REVISION[:7]}"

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
    """Fail unless vLLM's child processes inherit this process's registry.

    A spawned child would resolve vLLM's own ``DeepseekV4ForCausalLM``, which
    has no ``from_configs``, and fail with an error that does not name the
    cause.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"This test registers {ARCHITECTURE!r} in this process, which reaches "
            f"vLLM's child processes only with the fork start method. "
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. Unset it, or install the "
            f"folder (pip install -e contrib/models/deepseek_v4_flash) and serve "
            f"the model."
        )


def _long_prompt(tokenizer) -> str:
    """Return the long prompt: a ledger of numbered records and a question.

    The records come from fixed word lists in a fixed pseudo-random order, so
    the text is the same on every run. The prompt has the most records that
    keep it at MAX_LONG_PROMPT_TOKENS tokens or fewer.

    The question asks for the first line of the prompt. That line is more than
    1,700 tokens before the answer, outside the 128-token sliding window, so
    only the compressed entries of the CSA and HCA layers carry it to the
    decoded tokens.
    """
    cities = ["Lisbon", "Osaka", "Nairobi", "Quito", "Tromso", "Hobart"]
    items = ["barley", "copper wire", "salt", "wool", "tea", "glass beads"]
    verbs = ["shipped", "received", "stored", "inspected", "weighed", "sold"]
    notes = [
        "The weather was dry.",
        "Two crates were damp.",
        "The clerk signed late.",
        "The harbour was busy.",
        "Prices rose slightly.",
    ]
    head = "The following is a ledger of trade records from a network of depots.\n\n"
    tail = (
        "\nQuestion: What is the first line of the text above? Repeat it word "
        "for word.\nAnswer:"
    )
    records, x = [], 2026
    for i in range(1, 400):
        values = []
        for _ in range(5):
            x = (1103515245 * x + 12345) % 2**31
            values.append(x)
        records.append(
            f"Record {i}: On day {values[4] % 365 + 1}, the depot in "
            f"{cities[values[0] % len(cities)]} {verbs[values[2] % len(verbs)]} "
            f"{values[4] % 900 + 100} units of {items[values[1] % len(items)]}. "
            f"{notes[values[3] % len(notes)]}\n"
        )

    def text(n: int) -> str:
        return head + "".join(records[:n]) + tail

    def count(n: int) -> int:
        return len(tokenizer(text(n)).input_ids)

    assert count(len(records)) > MAX_LONG_PROMPT_TOKENS
    lo, hi = 1, len(records)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(mid) <= MAX_LONG_PROMPT_TOKENS:
            lo = mid
        else:
            hi = mid - 1
    n_tokens = count(lo)
    assert MIN_LONG_PROMPT_TOKENS <= n_tokens <= MAX_LONG_PROMPT_TOKENS, n_tokens
    return text(lo)


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.

    * That helper requests ``tokenizer.vocab_size`` logprobs and sizes each
      row from the largest id it gets back. The tokenizer has fewer ids than
      the 129,280 that the model scores, so a row can miss ids or change width
      from one step to the next. This function requests all ``vocab_size``
      ids and builds every row with that width, the width of the HF reference.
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
            detokenize=False,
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


# Batch 1 and batch 4 at the 2,048-token model length. Each pair compiles its
# own graphs. Each case runs the three prompts, replicated to the batch size.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, CONTEXT_LENGTH),
        (4, CONTEXT_LENGTH),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve DeepSeek-V4-Flash through vLLM on Neuron and validate its logits.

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
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))

    model_path = _checkpoint_path()

    # Compute (or load from cache) the HuggingFace reference logits. The
    # checkpoint stores FP8 and FP4 weights with a BF16 compute dtype, and the
    # engine serves BF16, so the same-dtype reference is BF16.
    model_config = AutoConfig.from_pretrained(model_path)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = PROMPTS + [_long_prompt(tokenizer)]
    assert MAX_LONG_PROMPT_TOKENS + OUTPUT_LENGTH <= seq_len

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        model_loader=hf_reference_model,
        golden_variant=GOLDEN_VARIANT,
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
    # Model-specific arguments:
    #   * hf_overrides clears the checkpoint's FP8 quantization_config: the
    #     model dequantizes the FP8 and FP4 tensors itself, and vLLM Neuron
    #     0.32.0.1.3.0 does not accept the checkpoint's quantization method.
    #   * num_gpu_blocks_override sizes the KV cache for batch_size sequences
    #     of seq_len tokens and the null block. The decode attention reads
    #     every cache block, so a larger cache only costs time.
    #
    # The two bucket lists pin compilation to the one shape this case uses.
    llm = LLM(
        model=model_path,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=batch_size,
        block_size=BLOCK_SIZE,
        num_gpu_blocks_override=batch_size * seq_len // BLOCK_SIZE + 1,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        hf_overrides={"quantization_config": None},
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
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
