# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the HyperCLOVAX contrib model, served through vLLM on Neuron.

The test serves ``naver-hyperclovax/HyperCLOVAX-SEED-Think-14B`` with the
implementation in ``contrib/models/hyperclovax/src/`` and compares the raw
per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

The test registers the architecture itself with
``ModelRegistry.register_model`` (option 1 in ``contrib/README.md``), which
replaces vLLM's own ``HyperCLOVAXForCausalLM``. The registration reaches the
engine core and the workers because the offline ``LLM(...)`` path forks them
from this process; the test fails early under another start method. If the
folder is also installed, the plugin entry point registers the same factory.

The checkpoint comes from ``HYPERCLOVAX_CHECKPOINT_PATH`` (a local snapshot of
``HF_REVISION`` in ``test/hyperclovax_test_utils.py``), or the test downloads
that revision (about 59 GB, float32). It needs 8 NeuronCores at LNC 1 on one
trn2.48xlarge:

    pytest contrib/models/hyperclovax/test/integration/test_model.py \
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

``get_cached_reference_goldens`` computes (and caches) the FP32 baseline
logits and a BF16 pass teacher-forced along the FP32 greedy sequence.
``multi_prompt_logit_validation`` compares the vLLM logits with both, and the
test asserts ``result.passed``.
"""

import os

import pytest
import torch
from _local_src import src_package
from hyperclovax_test_utils import (
    ARCHITECTURE,
    MODEL_ID,
    resolve_checkpoint,
    use_native_hf_classes,
)

# Prompts to validate. The HF reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The template's bf16 tolerance map. The argmax (divergence) lower bound stays
# strict at 1e-5; the per-K upper bounds bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# 48 Q heads and 8 KV heads: TP 8 gives 6 Q heads and 1 KV head per rank.
TENSOR_PARALLEL_SIZE = 8

# Set explicitly because a Kubernetes device plugin can set another LNC.
LOGICAL_NC_CONFIG = 1

# Headroom for the first compile of the 14B model's graphs, unless the
# environment already sets these.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "7200",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


# =============================================================================
# Test
# =============================================================================


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes will inherit this registry.

    Under ``spawn`` the architecture resolves to vLLM's own class in the engine
    core and the workers, and the run fails inside a worker.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which reaches the engine core "
            "and the workers only when they are forked from it. Unset the "
            "variable (the default is fork), or install the folder with "
            "pip install -e contrib/models/hyperclovax (option 3 in "
            "contrib/README.md)."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with three changes
    for this checkpoint:

    * The model scores 110,592 ids, but the tokenizer reports a ``vocab_size``
      of 110,491, and the plugin helper sizes each row from the ids it gets
      back, so rows differ in length. This function requests all
      ``vocab_size`` ids of the model config and builds every row with that
      width, the width of the HF reference.
    * ``detokenize=False``: the 68 padding ids past the tokenizer have no token
      string, and the comparison reads only the logits.
    * ``ignore_eos=True``: the HF reference decodes exactly ``output_length``
      tokens.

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
            assert len(completion.logprobs) == output_length, (
                f"Got {len(completion.logprobs)} logprob steps, expected "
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


def _reference_config(model_path: str):
    """Return the HF config for the reference, with BF16 as the reference dtype.

    The checkpoint stores FP32 weights and the engine serves BF16, so the
    same-dtype reference is BF16. ``use_native_hf_classes`` makes the reference
    loader pick the transformers built-in ``HyperCLOVAXForCausalLM``, because
    the remote-code file that ``auto_map`` names is not in the checkpoint.
    """
    from transformers import AutoConfig

    config = use_native_hf_classes(AutoConfig.from_pretrained(model_path))
    config.torch_dtype = torch.bfloat16
    if hasattr(config, "dtype"):
        config.dtype = torch.bfloat16
    return config


# Batch 1 and batch 4 at a 2,048-token model length. Each pair compiles its
# own graphs.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 2048),
        (4, 2048),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the contributed model through vLLM and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    for name, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(name, value)

    _register_model()
    model_path = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits.
    model_config = _reference_config(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    for prompt_ids in prompts_input_ids:
        assert len(prompt_ids[0]) + OUTPUT_LENGTH <= seq_len

    # Four of these arguments are required by logit validation:
    #   * max_logprobs=-1 gathers the full vocabulary instead of a top-K slice.
    #   * logprobs_mode="raw_logits" returns raw logits, not log-probabilities.
    #   * async_scheduling=False keeps logprobs available.
    #   * on_device_sampling_config={"all_greedy": True} makes sampling greedy
    #     and deterministic.
    #
    # dtype="bfloat16": the checkpoint stores FP32 weights, and the
    # implementation computes in BF16. The bucket lists pin compilation to the
    # one prefill shape and decode batch of this case; the token budget equals
    # the model length, so each prompt prefills in one step.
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
