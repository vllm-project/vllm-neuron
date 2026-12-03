# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
r"""Integration test for the Nemotron-NAS contrib model, served through vLLM on Neuron.

The test serves ``nvidia/Llama-3_3-Nemotron-Super-49B-v1`` with the
implementation in ``contrib/models/nemotron_nas/src/`` and compares the raw
per-token logits with a golden reference on the host CPU, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). The registration
replaces vLLM's own ``DeciLMForCausalLM`` entry. It reaches the engine-core and
worker processes because the offline ``LLM(...)`` path forks them from this
process, so the test fails early when ``VLLM_WORKER_MULTIPROC_METHOD`` is set
to anything other than ``fork``.

Reference and checkpoint
------------------------
transformers has no built-in class for ``model_type`` ``nemotron-nas``, so the
reference model is ``test/decilm_reference.py``, a torch transcription of the
checkpoint's ``modeling_decilm.py``. ``NEMOTRON_NAS_CHECKPOINT_DIR`` points at
a local copy of the pinned revision; without it, the test downloads that
revision (about 100 GB). The checkpoint config is remote code, so the test
passes ``trust_remote_code=True`` to transformers and to vLLM.

Running
-------
The test runs at TP 8 and LNC 2, which is 8 logical NeuronCores of one
trn2.48xlarge node:

    NEURON_LOGICAL_NC_CONFIG=2 \
        pytest contrib/models/nemotron_nas/test/integration/test_model.py \
        -v -s --timeout=21600 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits over the whole
model vocabulary, and ``multi_prompt_logit_validation`` compares them.
"""

import os

import pytest
import torch

from _local_src import src_package
from decilm_reference import load_reference_model
from nemotron_nas_test_utils import (
    ARCHITECTURE,
    DEVICE_LNC,
    DEVICE_TP,
    HF_REVISION,
    MODEL_ID,
    resolve_checkpoint,
)

# Prompts to validate. The reference logits come from these same prompts, so
# no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the template. The argmax (divergence)
# lower bound stays strict at 1e-5: a nonzero divergence is a real correctness
# bug and must not be widened to hide it. The per-K upper bounds bound the
# allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# TP 8 gives each rank 8 query heads and one KV head of each attention layer.
TENSOR_PARALLEL_SIZE = DEVICE_TP

# LNC 2 gives each rank 24 GiB of HBM. At TP 8 the BF16 weights take about
# 11.6 GiB per rank, which would leave almost nothing of the 12 GiB at LNC 1.
LOGICAL_NC_CONFIG = DEVICE_LNC

# The golden cache key of the torch reference at the pinned revision.
GOLDEN_VARIANT = f"decilm-reference-rev-{HF_REVISION[:12]}"

# The first start compiles the 80-layer graphs, and the defaults of these
# variables (600 s, 600 s and 300 s) can be too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "10800",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes will inherit this registry."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which only reaches the engine "
            "core and the workers when they are forked from it. Unset the "
            "variable (the default is fork)."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.
    The tokenizer reports 128,000 base tokens and the model scores 128,256 ids,
    so this function requests all ``vocab_size`` logprobs and builds each row
    with that length, the width of the reference. It also sets ``ignore_eos``,
    because the reference always decodes ``output_length`` tokens.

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
            ignore_eos=True,
            logprobs=vocab_size,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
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


# Batch 1 and batch 4 at a 2048-token model length. Batch 4 runs four copies of
# each prompt. Each pair compiles its own graphs.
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

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    for name, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(name, value)

    _require_fork_start_method()
    _register_model()
    checkpoint = resolve_checkpoint()

    # Compute (or load from cache) the reference logits for PROMPTS. The
    # checkpoint stores BF16 weights, so the same-dtype reference is BF16.
    # AutoTokenizer reads the remote-code checkpoint config too, so it also
    # needs trust_remote_code=True.
    model_config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``golden_variant`` ties the cached goldens to the torch reference and the
    # pinned checkpoint revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=load_reference_model,
    )

    # Four of these arguments are required by logit validation, not optional
    # tuning. Do not remove them:
    #   * max_logprobs=-1 gathers the full vocabulary instead of a top-K slice.
    #   * logprobs_mode="raw_logits" returns raw logits. Without it vLLM returns
    #     normalized log-probabilities, which do not match the reference.
    #   * async_scheduling=False keeps logprobs available. The async path returns
    #     before it computes logprobs, so generate_fn gets no logits.
    #   * on_device_sampling_config={"all_greedy": True} makes sampling greedy
    #     and deterministic, so a rerun compares the same token sequence.
    #
    # max_num_batched_tokens=seq_len prefills each prompt in one step. The two
    # bucket lists pin compilation to the one shape this case uses.
    llm = LLM(
        model=checkpoint,
        trust_remote_code=True,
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
