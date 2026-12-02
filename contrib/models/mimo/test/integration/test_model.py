# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
r"""Integration test for the MiMo contrib model, served through vLLM on Neuron.

The test serves ``XiaomiMiMo/MiMo-7B-RL`` with the implementation in
``contrib/models/mimo/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, in the shape of the template test in
``contrib/models/template/test/integration/test_model.py``.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM registers
``MiMoForCausalLM`` itself; the registration replaces that entry.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. The test stops early when ``VLLM_WORKER_MULTIPROC_METHOD`` is
set to anything other than ``fork``: a spawned child re-imports from scratch
and resolves vLLM's own ``MiMoForCausalLM`` entry instead of this folder's.

Checkpoint
----------
``MIMO_7B_RL_CHECKPOINT`` points at a local copy of the pinned revision
(``HF_REVISION`` in ``test/mimo_test_utils.py``). Without it, the test
downloads the pinned revision (about 15.7 GB) from the HuggingFace hub. The
checkpoint's ``config.json`` has ``model_type`` ``mimo`` with an ``auto_map``,
so vLLM reads it with ``trust_remote_code=True`` (the remote
``configuration_mimo.py`` is a ``Qwen2Config`` subclass).

HF reference
------------
The checkpoint's remote ``MiMoForCausalLM`` is a subclass of transformers'
``Qwen2ForCausalLM`` that only adds the multi-token prediction (MTP) layers
(``model.mtp_layers``), and its forward does not call them. The reference
therefore loads the checkpoint into the ``Qwen2ForCausalLM`` built into
transformers (``_builtin_qwen2_loader``) and runs no remote code. The MTP
tensors are not loaded, as in the implementation under test.
``golden_variant`` keeps these goldens under their own cache key.

Prompts and lengths
-------------------
Both cases run the two short prompts of ``PROMPTS`` (6 and 11 tokens with the
checkpoint's tokenizer) at a 2048-token model length. MiMo-7B-RL has full
causal attention on every layer (``use_sliding_window`` is false), with no
chunked or local attention and no ALiBi, so the test has no long-prompt case.
``max_num_batched_tokens`` equals the model length, so each prompt prefills in
one step. Logit accuracy at longer prompts is untested.

Running
-------
The test runs at TP 8 and LNC 1 (``logical_nc_config`` 1, the default of
vLLM Neuron 0.32.0.1.3.0, set explicitly here). That is 8 logical NeuronCores,
which are 8 physical NeuronCores of one trn2.48xlarge node:

    pytest contrib/models/mimo/test/integration/test_model.py \
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

A first run computes the HuggingFace references on the host CPU and compiles
the 36-layer graphs, which can take longer than the vLLM and compiler default
timeouts. The test raises those timeouts (see ``_COMPILE_TIMEOUTS``) unless
they are already set in the environment.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits over the whole
model vocabulary, and ``multi_prompt_logit_validation`` compares them three
ways. The test asserts ``result.passed``. It is true when every prompt passes
the two-way check against ``TOL_MAP``, or when the aggregate σ-ratio is at
most 1.0, or when the aggregate Bhattacharyya check passes. Because that can
pass on the aggregate alone, the test then asserts the per-prompt FP32 checks
of ``PER_PROMPT_CHECKS`` for every prompt: for each prompt, the largest Neuron
error against the FP32 reference is below 1.5x the largest CPU BF16 error
against the FP32 reference, in L-inf and in L2.
"""

import os

import pytest
import torch

from _local_src import src_package
from mimo_test_utils import (
    ARCHITECTURE,
    HF_REVISION,
    MODEL_ID,
    load_qwen2_config,
    resolve_checkpoint,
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
# lower bound stays strict at 1e-5: a nonzero divergence is a real correctness
# bug and must not be widened to hide it. The per-K upper bounds bound the
# allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Per-prompt checks of the three-way validation. Each one is true for a prompt
# when the largest Neuron error against FP32 is below 1.5x the largest CPU
# BF16 error against FP32 for the same prompt (L-inf and L2), both taken over
# every batch row and generated token.
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

# 32 query heads and 8 KV heads: TP 8 gives each rank 4 query heads and one KV
# head. The README uses the same TP 8.
TENSOR_PARALLEL_SIZE = 8

# LNC 1: one logical NeuronCore is one physical NeuronCore, with 12 GiB of HBM
# per rank on trn2. At TP 8 the BF16 weights take about 2.0 GB per rank. The
# value is set explicitly, because a Neuron device plugin on Kubernetes can set
# NEURON_LOGICAL_NC_CONFIG=2 in the container.
LOGICAL_NC_CONFIG = 1

# The goldens of the built-in Qwen2 reference, tied to the pinned revision.
GOLDEN_VARIANT = f"transformers_builtin_qwen2_{HF_REVISION[:12]}"

# The first start compiles the 36-layer graphs, and the defaults (600 s for the
# vLLM engine start, 600 s for the compile of one graph, 300 s for one model
# execution) can be too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "7200",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes will inherit this registry.

    The registration of this test reaches the engine core and the workers only
    because they are forked from this process (see "Registering the model" in
    the module docstring). Under ``spawn`` those processes resolve vLLM's own
    ``MiMoForCausalLM`` entry.
    """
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


def _builtin_qwen2_loader(model_checkpoint, dtype, config=None):
    """Load the reference with the ``Qwen2ForCausalLM`` built into transformers.

    The remote ``MiMoForCausalLM`` of the checkpoint is this class plus the MTP
    layers, which its forward does not call (see "HF reference" in the module
    docstring). The MTP tensors of the checkpoint stay unloaded.

    Args:
        model_checkpoint: The local checkpoint directory.
        dtype: The dtype of the reference pass (FP32 or BF16).
        config: The ``Qwen2Config`` of the checkpoint, or None to read it.

    Returns:
        The HF model in eval mode on CPU.
    """
    from transformers import Qwen2ForCausalLM

    if config is None:
        config = load_qwen2_config(model_checkpoint)
    model = Qwen2ForCausalLM.from_pretrained(
        model_checkpoint, config=config, dtype=dtype, attn_implementation="sdpa"
    )
    model.eval()
    return model


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.
    That helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    from the largest id it gets back. The MiMo tokenizer has 151,643 base
    tokens (151,665 with the added tokens), and the model scores 151,680 ids,
    so each step would return a top-k subset and rows of a different length
    than the HF reference. This function requests all ``vocab_size`` ids and
    builds each row with that length, the width of the HF reference. The
    padding ids past the tokenizer decode to an empty string, so vLLM's logprob
    detokenizer accepts them. It also sets ``ignore_eos``: the HF reference
    always decodes ``output_length`` tokens, so vLLM must not stop early at an
    end-of-sequence id. ``multi_prompt_logit_validation`` and ``TOL_MAP`` do
    not change.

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
# each prompt and checks the batched decode graph. Each pair compiles its own
# graphs.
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

    for name, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(name, value)

    _require_fork_start_method()
    _register_model()
    checkpoint = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # The checkpoint stores BF16 weights, so the same-dtype reference is BF16.
    model_config = load_qwen2_config(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` ties the cached goldens
    # to the built-in reference class and the pinned checkpoint revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=_builtin_qwen2_loader,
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
    # ``trust_remote_code`` is model-specific: vLLM reads the ``mimo`` config
    # through the checkpoint's ``configuration_mimo.py``.
    #
    # The two bucket lists pin compilation to the one prefill shape and the one
    # decode batch this case uses.
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        trust_remote_code=True,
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
        n_prompts = len(result.per_prompt_results)
        assert n_prompts == len(PROMPTS)
        for check in PER_PROMPT_CHECKS:
            value = result.aggregate_metrics.get(check)
            assert value == f"{n_prompts}/{n_prompts}", (
                f"{check} is {value} for parameters: {batch_size=}, {seq_len=}"
            )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
