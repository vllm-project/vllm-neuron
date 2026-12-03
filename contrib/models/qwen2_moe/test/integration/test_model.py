# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
r"""Integration test for the Qwen2-MoE contrib model, served through vLLM on Neuron.

The test serves ``Qwen/Qwen1.5-MoE-A2.7B`` with the implementation in
``contrib/models/qwen2_moe/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``), with the factory
loaded from this folder through ``test/_local_src.py``. This replaces vLLM's
own (GPU) ``Qwen2MoeForCausalLM`` entry.

The engine-core and worker processes inherit the registration because the
offline ``LLM(...)`` path starts them with the ``fork`` start method, the
default for a Python script. The test fails early when
``VLLM_WORKER_MULTIPROC_METHOD`` is set to anything other than ``fork``: a
spawned child re-imports from scratch and resolves vLLM's own class instead.

Running
-------
The test runs at TP 8 and LNC 2, that is 8 logical NeuronCores (16 physical
NeuronCores) of one trn2.48xlarge. ``QWEN2_MOE_CHECKPOINT_PATH`` points at a
local copy of the pinned revision (``HF_REVISION``); without it the test
downloads that revision (about 28.6 GB) from the HuggingFace hub:

    pytest contrib/models/qwen2_moe/test/integration/test_model.py \
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

A first run computes the HuggingFace references on the host CPU and compiles
the 24-layer graphs; the test raises the timeouts in ``_COMPILE_TIMEOUTS``
unless they are already set.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
returns dense per-token logits over the whole model vocabulary, and
``multi_prompt_logit_validation`` compares them. Both cases run the two short
prompts of ``PROMPTS`` at a 2048-token model length, with each prompt
prefilled in one step; logit accuracy at longer prompts is untested. The test
asserts ``result.passed``: every prompt passes the two-way check against
``TOL_MAP``, or the aggregate σ-ratio is at most 1.0, or the aggregate
Bhattacharyya check passes.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_qwen2_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

ARCHITECTURE = "Qwen2MoeForCausalLM"
MODEL_ID = "Qwen/Qwen1.5-MoE-A2.7B"
# The pinned checkpoint revision of every test in this folder.
HF_REVISION = "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9"
# Namespaces the cached HF goldens by checkpoint revision.
GOLDEN_VARIANT = f"rev_{HF_REVISION[:12]}"
# A local copy of the pinned revision. Unset: download it from the hub.
CHECKPOINT_ENV = "QWEN2_MOE_CHECKPOINT_PATH"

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

# TP 8 gives each rank 2 query heads, 2 KV heads and a 176-wide slice
# (1408 / 8) of every one of the 60 routed experts.
TENSOR_PARALLEL_SIZE = 8

# LNC 2: the BF16 kernels of the MoE prefill (``moe_cte``) and the MoE decode
# block (``moe_block_tkg``) need two cores. At LNC 1, the default of vLLM
# Neuron 0.32.0.1.3.0, the plugin replaces both with a PyTorch fallback.
LOGICAL_NC_CONFIG = 2

# The first start compiles the 24-layer graphs, and the defaults (600 s for the
# vLLM engine start, 600 s for the compile of one graph, 300 s for one model
# execution) can be too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "7200",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _resolve_checkpoint() -> str:
    """Return a local checkpoint directory with the weights.

    ``QWEN2_MOE_CHECKPOINT_PATH`` if set, otherwise the pinned revision from
    the HuggingFace hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} has no config.json. Set "
                f"{CHECKPOINT_ENV} to a local copy of {MODEL_ID} at revision "
                f"{HF_REVISION}."
            )
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt"],
    )


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes will inherit this registry.

    Under ``spawn`` the engine core and the workers resolve vLLM's own
    ``Qwen2MoeForCausalLM`` entry (see "Registering the model" above).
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
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(_local_src.load(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.
    That helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    from the largest id it gets back. The Qwen1.5 tokenizer has 151,643 base
    tokens (151,646 with the special tokens) and the model scores 151,936 ids,
    so the rows would differ in length. This function requests all
    ``vocab_size`` ids and builds each row with that length, the width of the
    HF reference. It also sets ``ignore_eos``, because the HF reference always
    decodes ``output_length`` tokens.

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
# each prompt through the batched decode graph. Each pair compiles its own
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
    checkpoint = _resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # The checkpoint stores BF16 weights, so the same-dtype reference is BF16.
    model_config = AutoConfig.from_pretrained(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` ties the cached goldens
    # to the pinned checkpoint revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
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
    #     and deterministic, so every run compares the same token sequence.
    #
    # The two bucket lists pin compilation to the one prefill shape and the one
    # decode batch this case uses. logical_nc_config sets the LNC degree of the
    # engine and its workers.
    llm = LLM(
        model=checkpoint,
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
