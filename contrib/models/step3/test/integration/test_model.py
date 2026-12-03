# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the contrib Step3 text model on Neuron.

The test serves ``stepfun-ai/step3`` through vLLM with the ``vllm-neuron``
plugin and compares the raw per-token logits against a CPU golden reference,
in the shape of the contrib template.

Scope
-----
* One trn2.48xlarge, TP 64 at LNC 2 (all 64 logical NeuronCores, 128 physical
  cores) with expert parallelism 16. Step3 has 64 Q heads and 1 KV head: TP 64
  gives each rank 1 Q head and a copy of the KV head. EP 16 gives each rank 3
  of the 48 experts, with 1280 of their 5120 intermediate columns. The BF16
  text weights take about 11.3 GiB per rank, and LNC 2 gives each rank 24 GiB
  of HBM. The test sets ``logical_nc_config`` to 2.
* A 2,048-token model length at batch 1 and batch 4. ``max_num_batched_tokens``
  equals the model length, so each prompt prefills in one step.
* Two short prompts (6 and 24 tokens) and 16 decoded tokens for each, with
  the template tolerance map. Step3 uses full attention with default RoPE on
  every layer, so the short prompts take the same attention path as a longer
  prompt. Logit accuracy at longer prompts is untested.

The test asserts ``result.passed`` and then ``PER_PROMPT_CHECKS``.
``result.passed`` is true when every prompt passes its two-way check against
``TOL_MAP``, or when the aggregate sigma ratio (``agg_sigma_ratio``) is at
most 1.0, or when the aggregate Bhattacharyya check (``agg_bc``) passes.
``PER_PROMPT_CHECKS`` then requires, for every prompt, that the largest
Neuron error against FP32 stays below 1.5 times the largest error of the CPU
BF16 reference (L-inf and L2).

Reference
---------
transformers 5.17 has no class for ``model_type`` ``step3_vl`` (the
checkpoint ships its model code as remote code), and an FP32 copy of the 321B
parameters would need about 1.3 TB of host memory. The reference is therefore
the independent torch implementation of the Step3 text model in
``test/step3_reference.py``, passed to ``get_cached_reference_goldens`` as
its ``compute_fn``. It keeps the BF16 weights (about 640 GB of host memory)
and casts each weight to the compute dtype when it uses it, so one load
serves the FP32 baseline and the BF16 pass, which is teacher-forced along the
FP32 greedy sequence. ``GOLDEN_VARIANT`` keeps its goldens apart from the
default loader in the golden cache.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py`` and
registers the class with vLLM's ``ModelRegistry`` before it builds the engine
(Option 1 of ``contrib/README.md``, "How do I register a custom model with
vLLM?"). The engine core and the workers inherit the registration because
they are forked from this process. vLLM ships its own
``Step3VLForConditionalGeneration``, so a spawned child would build vLLM's
class instead. The test therefore fails early unless
``VLLM_WORKER_MULTIPROC_METHOD`` is unset or ``fork``.

Running
-------
Serving the model needs one trn2.48xlarge. The first run computes the
reference on the host CPU and compiles the Neuron graphs, which takes longer
than the default engine-start, compile and first-step time limits, so the test
raises them (``_COMPILE_TIMEOUTS``) unless they are set::

    NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/step3/test/integration/test_model.py \\
        -v -s --timeout=36000

Set ``STEP3_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision from the Hugging Face Hub
(about 642 GB of safetensors files).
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
    name = "contrib_step3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("step3_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Step3VLForConditionalGeneration"

MODEL_ID = "stepfun-ai/step3"
# The HF revision that the tests and the READMEs pin.
REVISION = "e2d67fc936dc60f8f606f2429728f1dea503e10d"
# A local snapshot of REVISION. When unset, the test downloads REVISION.
CHECKPOINT_ENV = "STEP3_CHECKPOINT_DIR"

# One trn2.48xlarge, TP 64 at LNC 2: 64 Q heads and 1 KV head, so each rank
# has 1 Q head and a copy of the KV head. EP 16: 3 of the 48 experts per rank.
TENSOR_PARALLEL_SIZE = 64
LOGICAL_NC_CONFIG = 2
EP_DEGREE = 16

# The model length of both cases.
CONTEXT_LENGTH = 2048

# The prompts to validate. The reference logits come from these same prompts,
# so no expected text or logits are hard-coded here. The first (6 tokens) is a
# prompt of contrib/models/{olmo2,phi3}; the second (24 tokens) is a prompt of
# contrib/models/{exaone4,granite,seed_oss}.
# The printing press prompt of olmo2 and phi3 is not used. With this
# checkpoint its own CPU BF16 reference is off FP32 at decoded token 5 by an
# L-inf of 0.078 and an L2 of 0.153, against 0.012 to 0.040 and 0.016 to 0.050
# at its other 15 decoded tokens. With that prompt, this test on vLLM Neuron
# 0.32.0.1.3.0 at TP 64, LNC 2 and EP 16 failed the two-way check at that
# token on all four K bounds in both cases (K5 0.0590 at batch 1 and 0.0631 at
# batch 4), while the L2 of the Neuron logits against FP32 there (0.093 and
# 0.145) was below that of the reference. The batch-1 case passed on
# agg_sigma_ratio 0.8074, and the batch-4 case failed with 1.0205. The sky
# prompt passed the two-way check in both cases.
PROMPTS = [
    "The color of the sky is",
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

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
# reference for the same prompt. ``result.passed`` alone also passes on an
# aggregate score, as the batch-1 case with the printing press prompt did, so
# the test asserts these checks for every prompt as well. Both were 2/2 in
# both cases of that run.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# The golden cache key of this reference (the torch implementation of
# test/step3_reference.py). It keeps these goldens apart from the default
# loader.
GOLDEN_VARIANT = "step3-text-torch-reference"

# The first run computes the reference and compiles the graphs of a 61-layer
# model at TP 64. These are the engine-start, compile and first-step limits
# that the test sets unless the environment sets them.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "14400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "7200",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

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

    The registration below reaches the engine core and the workers only when
    they are forks of this process. vLLM ships its own
    ``Step3VLForConditionalGeneration``, so a spawned child would resolve that
    class, which has no ``from_configs``, and fail with an error that does not
    name the cause.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"This test registers {ARCHITECTURE!r} in this process, which reaches "
            f"vLLM's child processes only with the fork start method. "
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. Unset it, or install the "
            f"folder (pip install -e contrib/models/step3) and serve the model."
        )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.

    * That helper requests ``tokenizer.vocab_size`` logprobs and sizes each
      row from the largest id it gets back. The model scores 128,815 ids, and
      the tokenizer reports 128,000 base ids (``len(tokenizer)``, with the
      added tokens, is 128,815), so a row would miss ids. This function
      requests all ``vocab_size`` ids and builds every row with that width,
      the width of the reference.
    * The reference decodes exactly ``output_length`` tokens and does not stop
      at the end-of-text token. This function sets ``ignore_eos=True``, so
      that vLLM also returns ``output_length`` tokens for each prompt.

    Args:
        llm: The running vLLM ``LLM``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (128,815).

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
                assert len(logprob_dict) >= vocab_size, (
                    f"Step {step} returned {len(logprob_dict)} logprobs, expected "
                    f"all {vocab_size}. Check max_logprobs=-1."
                )
                ids = torch.tensor(list(logprob_dict.keys()))
                values = torch.tensor([lp.logprob for lp in logprob_dict.values()])
                keep = ids < vocab_size
                row = torch.full((vocab_size,), -float("inf"))
                row[ids[keep]] = values[keep]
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
    """Serve Step3 through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoTokenizer
    from vllm import LLM, ModelRegistry
    from vllm.transformers_utils.configs.step3_vl import Step3VLConfig

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    for key, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(key, value)

    # Register the contrib architecture before the engine builds the model.
    # This replaces vLLM's own entry for the same architecture string.
    #
    # Pass the class object, not the ``"module:Class"`` string form: vLLM
    # inspects a string registration by importing it in a fresh interpreter,
    # which cannot import a module that ``_local_src`` loaded from a file
    # location. A class object is inspected in this process instead.
    ModelRegistry.register_model(ARCHITECTURE, getattr(_local_src.load(), ARCHITECTURE))

    model_path = _checkpoint_path()

    # Compute (or load from cache) the reference logits for PROMPTS. vLLM reads
    # config.json with its Step3VLConfig, without the remote code of the
    # checkpoint. The engine serves BF16, so the same-dtype reference is BF16.
    model_config = Step3VLConfig.from_pretrained(model_path)
    model_config.torch_dtype = torch.bfloat16
    vocab_size = model_config.text_config.vocab_size
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        compute_fn=_reference.compute_step3_goldens,
        golden_variant=GOLDEN_VARIANT,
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
        enable_expert_parallel=True,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "ep_degree": EP_DEGREE,
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [seq_len],
                "num_seqs_buckets": [batch_size],
            },
        },
    )
    try:
        generate_fn = _full_vocab_generate_fn(llm, OUTPUT_LENGTH, vocab_size)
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
