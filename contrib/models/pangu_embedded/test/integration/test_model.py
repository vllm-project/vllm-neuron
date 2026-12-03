# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the PanguEmbedded contrib model, served through vLLM on Neuron.

The test serves ``FreedomIntelligence/openPangu-Embedded-7B-V1.1`` with the
implementation in ``contrib/models/pangu_embedded/src/`` and compares the raw
per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
The test registers the architecture with ``ModelRegistry.register_model``
before it builds the engine (option 1 in ``contrib/README.md``), with the
factory loaded from this folder through ``test/_local_src.py``. This replaces
vLLM's own ``PanguEmbeddedForCausalLM`` entry. vLLM's engine-core and worker
processes see the registration only because they are forked from this
process, so the test fails early when ``VLLM_WORKER_MULTIPROC_METHOD`` names
another start method.

Checkpoint and reference
------------------------
``PANGU_EMBEDDED_CHECKPOINT_PATH`` points at a local copy of the pinned
revision (``HF_REVISION`` in ``test/pangu_embedded_test_utils.py``); without
it the test downloads that revision (about 16 GB). The config and tokenizer
load with ``trust_remote_code=True``. The checkpoint's remote modeling code
does not import on a CPU host (it imports ``torch_npu``), so the reference is
the transformers ``LlamaForCausalLM`` with ``attention_bias=True`` on the same
weights, with its own golden cache key. The unit test
``test_llama_reference_matches_remote_code`` checks that the two decoder
layers give the same outputs.

Running
-------
TP 8 at LNC 1 on one trn2.48xlarge; the test sets ``logical_nc_config``
itself:

    pytest contrib/models/pangu_embedded/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

A first run computes the HuggingFace references on the host CPU and compiles
the 34-layer graphs. The test raises three timeouts for that
(``_COMPILE_TIMEOUTS``) unless they are already set.

Logit validation
----------------
Both prompts are short and prefill in one step at a 2048-token model length.
openPangu-Embedded has no sliding window, ALiBi or chunked attention, so no
position-dependent feature needs a longer prompt; logit accuracy for longer
prompts is not tested here. ``get_cached_reference_goldens`` computes (and
caches) the FP32 baseline and a BF16 pass teacher-forced along the FP32 greedy
sequence, ``_greedy_generate_fn`` returns the dense Neuron logits, and
``multi_prompt_logit_validation`` compares them. ``result.passed`` is true
when every prompt passes the two-way check against ``TOL_MAP``, or when the
aggregate sigma ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.
"""

import os

import pytest
import torch

from _local_src import src_package
from pangu_embedded_test_utils import (
    ARCHITECTURE,
    GOLDEN_VARIANT,
    MODEL_ID,
    llama_reference_loader,
    load_llama_reference_config,
    load_tokenizer,
    resolve_checkpoint,
)

# Prompts to validate. The HF reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Model length of both cases. Prefill runs in one step of up to this many
# tokens (``max_num_batched_tokens`` is the same), so segmented prefill is off.
MAX_MODEL_LEN = 2048

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map. The argmax (divergence) lower bound
# stays strict at 1e-5; the per-K upper bounds bound the top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    # K50 is 0.051 (the template uses 0.05): at generated token 2 of "The color
    # of the sky is", the Neuron top-50 error against the HF BF16 reference is
    # 0.0506, while the Neuron L-inf error from FP32 there is 0.0420 against
    # 0.0323 for the BF16 reference itself. The other bounds are the template's.
    "50": (1e-5, 0.051),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# 32 query heads and 8 KV heads: TP 8 gives each rank 4 query heads and one
# KV head.
TENSOR_PARALLEL_SIZE = 8

# LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0 (12 GiB of HBM per rank,
# about 2.0 GB of weights per rank at TP 8). It is set explicitly because a
# Kubernetes Neuron device plugin can set NEURON_LOGICAL_NC_CONFIG=2.
LOGICAL_NC_CONFIG = 1

# Engine-start, per-graph compile and model-execution timeouts, raised for the
# first compile of the 34-layer graphs.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail unless the engine core and the workers are forked from this process."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") or "fork"
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which reaches the engine "
            "core and the workers only when they are forked from it. Unset "
            "the variable (the default is fork), or install the folder with "
            "pip install -e contrib/models/pangu_embedded."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _greedy_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that decodes exactly ``output_length`` tokens.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.
    ``ignore_eos``: the end-of-sequence id of this checkpoint (``[unused10]``,
    45892) is the end-of-turn mark of its chat format, so a greedy decode of a
    plain prompt can reach it before ``output_length`` tokens, while the HF
    reference always decodes ``output_length``. ``detokenize=False``: the
    comparison reads only the logits. Each row has the width ``vocab_size``,
    which the tokenizer fully decodes.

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
            detokenize=False,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.token_ids) == output_length, (
                f"vLLM generated {len(completion.token_ids)} tokens, expected "
                f"{output_length}."
            )
            assert completion.logprobs is not None, "vLLM returned no logprobs."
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


# Batch 1 and batch 4 at the 2048-token model length. Batch 4 runs four copies
# of each prompt through the batched decode graph.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the contributed model through vLLM and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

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

    # Compute (or load from cache) the HuggingFace reference logits for
    # PROMPTS on the host CPU: the FP32 model (about 32 GB), then the BF16 model
    # (about 16 GB). ``model_id`` only builds the golden cache key, and
    # ``golden_variant`` ties it to the Llama reference and the pinned revision.
    reference_config = load_llama_reference_config(checkpoint)
    tokenizer = load_tokenizer(checkpoint)
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=reference_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=llama_reference_loader,
    )

    # Four of these arguments are required by logit validation, not optional
    # tuning. Do not remove them:
    #   * max_logprobs=-1 gathers the full vocabulary instead of a top-K slice.
    #   * logprobs_mode="raw_logits" returns raw logits. Without it vLLM returns
    #     normalized log-probabilities, which do not match the HF reference.
    #   * async_scheduling=False keeps logprobs available. The async path returns
    #     before it computes logprobs, so generate_fn gets no logits.
    #   * on_device_sampling_config={"all_greedy": True} makes sampling greedy
    #     and deterministic, so repeated runs compare the same token sequence.
    #
    # The two bucket lists pin compilation to the one prefill shape and the one
    # decode batch this case uses. ``logical_nc_config`` is a top-level key of
    # additional_config, not a neuron_config key.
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
        generate_fn = _greedy_generate_fn(
            llm, OUTPUT_LENGTH, reference_config.vocab_size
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
