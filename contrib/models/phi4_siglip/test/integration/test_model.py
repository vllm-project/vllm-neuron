# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Phi-4-reasoning-vision text decoder on Neuron.

The test serves ``microsoft/Phi-4-reasoning-vision-15B`` (the text decoder)
through vLLM with the ``vllm-neuron`` plugin and compares the raw per-token
logits with a HuggingFace golden reference, as ``contrib/models/template``
does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test loads
the factory from ``src/`` through ``test/_local_src.py`` and registers it with
vLLM's ``ModelRegistry`` before it builds the engine (option 1 in
``contrib/README.md``), replacing vLLM's own ``Phi4ForCausalLMV``. The
registration reaches the engine core and the workers only through the ``fork``
start method. The test also registers the native ``phi4-siglip`` HF config
class (``src/hf_config.py``), because the checkpoint's remote config code does
not import on transformers 5.

Prompts and golden reference
----------------------------
Two short text prompts, each prefilled in one step (``max_num_batched_tokens``
equals the model length), then ``OUTPUT_LENGTH`` decoded tokens. The test has
no long-prompt case. ``get_cached_reference_goldens`` computes (and caches) the
HF reference logits on the host CPU: ``fp32_logits`` is the FP32 baseline, and
``dtype_logits`` is a BF16 pass teacher-forced along the FP32 greedy sequence.
The reference model is the transformers ``Phi3ForCausalLM`` built from the
text fields and the text tensors of the checkpoint
(``test/phi4_siglip_test_utils.py``). ``golden_variant`` keeps its cache key
apart from a reference of the full multimodal model. The test asserts
``result.passed`` of ``multi_prompt_logit_validation``.

Running
-------
The test needs 2 logical NeuronCores at LNC 2 on one trn2.48xlarge:

    pytest contrib/models/phi4_siglip/test/integration/test_model.py \
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Set ``PHI4_SIGLIP_CHECKPOINT_PATH`` to a local snapshot of the pinned revision;
without it, vLLM and the reference download the checkpoint from the
HuggingFace Hub. A first run computes the HF references and compiles the
graphs, which takes longer than the vLLM and compiler default timeouts, so the
test raises them (``_COMPILE_TIMEOUTS``) unless they are set.
"""

import importlib.util
import os
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` under a per-model name."""
    name = "contrib_phi4_siglip_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.helper("phi4_siglip_test_utils")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Phi4ForCausalLMV"

MODEL_ID = "microsoft/Phi-4-reasoning-vision-15B"
# The HF revision that the tests and the README pin.
REVISION = _utils.REVISION
# A local snapshot of REVISION, or the Hub id.
MODEL_PATH = os.environ.get(_utils.CHECKPOINT_ENV, MODEL_ID)
# Pin the Hub id to REVISION. A local snapshot has no Hub revision, so use None.
_REVISION = REVISION if MODEL_PATH == MODEL_ID else None

# 40 Q heads and 10 KV heads. TP 2 gives each rank 20 Q heads and 5 KV heads.
TENSOR_PARALLEL_SIZE = 2
# The BF16 text weights take about 15 GB per rank at TP 2, more than the 12 GiB
# per rank at the vLLM Neuron 0.32 default of LNC 1, so the test runs at LNC 2.
LOGICAL_NC_CONFIG = 2

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here. The test
# does not use the template prompt "The color of the sky is": the model ends
# it with its end-of-turn token after two tokens, and two of the 13 tokens that
# follow have an FP32 top-1 margin (0.104 and 0.009) below two BF16 steps of
# their logits.
PROMPTS = [
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the contrib template. The argmax
# (divergence) lower bound stays strict at 1e-5: a nonzero divergence is a
# real correctness bug and must not be widened to hide it. The per-K upper
# bounds bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The first start compiles the 40-layer graphs and computes the HF references,
# and vLLM's defaults (600 s for the engine start, 600 s for the compile of one
# graph, 300 s for one model execution) are too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


# =============================================================================
# Test helpers
# =============================================================================


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    A spawned child resolves vLLM's own ``Phi4ForCausalLMV``, which has no
    ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r})."
        )


# Batch 1 and batch 4 (through ``replicate_to_batch_size``) at a 4096-token
# model length. Each pair compiles its own graphs, so the list stays short.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 4096),
        (4, 4096),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the text decoder through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, ModelRegistry

    from vllm_neuron.accuracy import (
        create_offline_vllm_generate_fn,
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")
    _require_fork_start_method()
    for key, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(key, value)

    # Register the native HF config class, then the contrib architecture,
    # before the engine reads the config and builds the model. Pass the class,
    # not a "module:Class" string: vLLM inspects a string entry by importing
    # the module in a new subprocess, which cannot import a module loaded from
    # a file location.
    _local_src.load("hf_config").register_hf_config()
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().Phi4ForCausalLMV)

    model_config = AutoConfig.from_pretrained(MODEL_PATH, revision=_REVISION)
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    assert model_config.torch_dtype == torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, revision=_REVISION)
    # The tokenizer covers the model vocabulary (100352 ids), so the dense
    # logit rows of create_offline_vllm_generate_fn have the reference width.
    assert tokenizer.vocab_size == model_config.vocab_size

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when MODEL_PATH points at a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=_utils.resolve_checkpoint_dir(),
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant="phi3_text_decoder",
        model_loader=_utils.load_hf_text_reference,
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
    # max_num_batched_tokens equals seq_len, so each prompt prefills in one
    # step. The two bucket lists pin compilation to the one shape this case
    # uses. logical_nc_config sets the LNC degree of the engine.
    llm = LLM(
        model=MODEL_PATH,
        revision=_REVISION,
        tokenizer_revision=_REVISION,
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
        generate_fn = create_offline_vllm_generate_fn(llm, OUTPUT_LENGTH)
        result = multi_prompt_logit_validation(
            prompts_input_ids=cached_goldens["input_ids"],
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
