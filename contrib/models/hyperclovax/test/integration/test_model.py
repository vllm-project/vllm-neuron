# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the HyperCLOVAX contrib model, served through vLLM on Neuron.

The test serves ``naver-hyperclovax/HyperCLOVAX-SEED-Think-14B`` with the
implementation in ``contrib/models/hyperclovax/src/`` and compares the raw
per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM maps
``HyperCLOVAXForCausalLM`` to its own implementation, so the call replaces that
entry. If this folder is also installed with
``pip install -e contrib/models/hyperclovax``, the plugin entry point registers
the same factory again in every process, which is equivalent.

The registration has to reach vLLM's engine-core and worker processes. Without
the installed entry point it reaches them by inheritance: the offline
``LLM(...)`` path starts those processes with the ``fork`` start method, so
they inherit this process's ``sys.modules`` and the populated
``ModelRegistry``. The test fails early if ``VLLM_WORKER_MULTIPROC_METHOD``
selects another start method (see ``_require_fork_start_method``).

Cases
-----
``[1-2048]`` and ``[4-2048]``: the two short prompts of ``PROMPTS`` at a
2,048-token model length, with one sequence and with a 4-sequence batch
(``replicate_to_batch_size``). The token budget of one step is the model
length, so each prompt prefills in one step.

Checkpoint
----------
``HYPERCLOVAX_CHECKPOINT_PATH`` points at a local snapshot of the pinned
revision (``HF_REVISION`` in ``test/hyperclovax_test_utils.py``). Without it,
the test downloads that revision (about 59 GB, float32) from the HuggingFace
hub.

Running
-------
The configuration below needs 8 NeuronCores at LNC 1 (8 physical NeuronCores)
on one trn2.48xlarge:

    pytest contrib/models/hyperclovax/test/integration/test_model.py \
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
(below) wraps the vLLM ``LLM`` so that it returns dense per-token logits over
the whole model vocabulary, and ``multi_prompt_logit_validation`` compares the
three. The test asserts ``result.passed``, which holds when every prompt is
within ``TOL_MAP`` against the BF16 reference, or when an aggregate check
passes (the sigma ratio at most 1.0, or the Bhattacharyya check).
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

# The bf16 dense-golden tolerance map of the template. The argmax (divergence)
# lower bound stays strict at 1e-5 — a nonzero divergence is a real
# correctness bug and must not be widened to hide it. The per-K upper bounds
# bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# 48 Q heads and 8 KV heads: TP 8 gives 6 Q heads and 1 KV head per rank. All
# cases run on one node.
TENSOR_PARALLEL_SIZE = 8

# The LNC degree, set explicitly because a Kubernetes device plugin can set
# another one. At LNC 1, TP 8 uses 8 physical NeuronCores with 12 GiB of HBM
# per rank. The BF16 weights take about 3.7 GB per rank.
LOGICAL_NC_CONFIG = 1

# The first start compiles the prefill and decode graphs of the 14B model,
# and vLLM's defaults (600 s for the engine start, 300 s for one model
# execution) are too short for that. The test sets these values unless the
# environment already sets them.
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

    The registration of this test reaches the engine core and the workers only
    because they are forked from this process (see the "Registering the model"
    section of the module docstring). Under ``spawn`` the architecture resolves
    to vLLM's own class in those processes, and the run fails inside a worker.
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

    This is the plugin's ``create_offline_vllm_generate_fn`` with three changes,
    all needed for this checkpoint:

    * The model scores 110,592 ids, but the tokenizer reports a base
      ``vocab_size`` of 110,491 (and 110,524 entries with the added tokens).
      The plugin helper requests ``tokenizer.vocab_size`` logprobs and sizes
      each row from the largest id it gets back, so the rows get different
      lengths and ``torch.stack`` fails before any validation runs. This
      function requests all ``vocab_size`` ids of the model config and builds
      each row with that width, the width of the HF reference.
    * ``detokenize=False``: vLLM would otherwise decode every one of the
      110,592 logprob ids to a string at each step, including the 68 padding
      ids past the tokenizer, which have no token string. The comparison reads
      only the logits.
    * ``ignore_eos=True``: the HF reference decodes exactly ``output_length``
      tokens, so the vLLM run must not stop early on an end-of-sequence token.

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
    same-dtype reference must be BF16 (``get_cached_reference_goldens`` reads
    ``torch_dtype``). The checkpoint's ``auto_map`` names a remote-code file
    that the checkpoint does not ship; ``use_native_hf_classes`` makes the
    reference loader pick the transformers built-in ``HyperCLOVAXForCausalLM``.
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
    # dtype="bfloat16" is model-specific: the checkpoint stores FP32 weights,
    # and the implementation computes in BF16 (the loader casts each weight).
    #
    # The two bucket lists pin compilation to the one prefill shape and the one
    # decode batch this case uses. The token budget of one step is the model
    # length, so each prompt prefills in one step.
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
