# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the OpenCUA text decoder contrib model on Neuron.

The test serves ``xlangai/OpenCUA-7B`` (the Qwen2 text decoder and its LM
head) with the implementation in ``contrib/models/opencua/src/`` and compares
the raw per-token logits with a HuggingFace golden reference, as the template
in ``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test loads
the factory from ``src/`` through ``test/_local_src.py`` and registers it with
``ModelRegistry`` before it builds the engine (option 1 in
``contrib/README.md``). The registration replaces vLLM's own
``OpenCUAForConditionalGeneration`` class. It reaches the engine core and
the workers because they are forked from this process and inherit its
registry; a spawned process would resolve vLLM's class, so the test requires
the ``fork`` start method. The test registers the tokenizer mode ``opencua``
of ``src/tokenizer.py`` the same way, and builds the engine with it: the
checkpoint's tokenizer does not load on transformers 5 without it.

Prompts and reference
---------------------
Each case prefills the two short prompts in one step (``max_num_batched_tokens``
equals the model length) and decodes ``OUTPUT_LENGTH`` tokens. Contexts longer
than these prompts are not validated by this test.
``get_cached_reference_goldens`` computes (and caches) the HF reference logits
on the host CPU. The checkpoint's config and tokenizer are remote code
(``trust_remote_code=True``); the reference tokenizes the prompts with
``load_hf_tokenizer`` of ``src/tokenizer.py``. For a text-only input, the checkpoint's
``OpenCUAForConditionalGeneration`` runs its ``language_model``, a
transformers ``Qwen2ForCausalLM``; the reference loads that class with the
checkpoint's ``text_config`` and ``language_model.*`` tensors
(``opencua_reference.load_text_reference``). ``fp32_logits`` is the FP32
baseline, and ``dtype_logits`` is a BF16 pass teacher-forced along the FP32
greedy sequence. The test asserts ``result.passed`` of
``multi_prompt_logit_validation``.

Running
-------
The test needs 4 NeuronCores at LNC 1 on one trn2.48xlarge:

    pytest contrib/models/opencua/test/integration/test_model.py \
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Set ``OPENCUA_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, vLLM and the reference download the checkpoint (about 16.6 GB)
from the HuggingFace Hub. A first run computes the HF references on the host
CPU and compiles the graphs, which takes longer than the vLLM and compiler
default timeouts, so the test raises them (``_COMPILE_TIMEOUTS``) unless they
are set.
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
    name = "contrib_opencua_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("opencua_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "OpenCUAForConditionalGeneration"

MODEL_ID = "xlangai/OpenCUA-7B"
# The HF revision that the tests and the README pin.
REVISION = "a2efb7d2b104d477a4a2666a357e79550a28aafc"
# A local snapshot of REVISION, or the Hub id.
MODEL_PATH = os.environ.get("OPENCUA_CHECKPOINT_DIR", MODEL_ID)
# Pin the Hub id to REVISION. A local snapshot has no Hub revision, so use None.
_REVISION = REVISION if MODEL_PATH == MODEL_ID else None

# 28 Q heads and 4 KV heads. TP 4 gives each rank 7 Q heads and 1 KV head.
TENSOR_PARALLEL_SIZE = 4
# The LNC degree. vLLM Neuron 0.32 defaults to 1, but a Kubernetes device
# plugin can set NEURON_LOGICAL_NC_CONFIG=2, so the test sets it explicitly.
LOGICAL_NC_CONFIG = 1

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map. The argmax (divergence) lower bound
# stays strict at 1e-5: a nonzero divergence is a real correctness bug and must
# not be widened to hide it. The per-K upper bounds bound the allowed top-K
# logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The reference loads the transformers Qwen2ForCausalLM, not the checkpoint's
# remote model class, so its goldens get their own cache key.
GOLDEN_VARIANT = "qwen2-text-reference"

# The first start compiles the 28-layer graphs and computes the HF references,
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

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``OpenCUAForConditionalGeneration`` class,
    which has no ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r})."
        )


# Batch 1 and batch 4 (through ``replicate_to_batch_size``) at a 2048-token
# model length. Each pair compiles its own graphs, so the list stays short.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 2048),
        (4, 2048),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the OpenCUA text decoder through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
    from transformers import AutoConfig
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

    # Register the contrib architecture before the engine builds the model.
    # Pass the class, not a "module:Class" string: vLLM inspects a string
    # entry by importing the module in a new subprocess, which cannot import a
    # module loaded from a file location.
    ModelRegistry.register_model(
        ARCHITECTURE, _local_src.load().OpenCUAForConditionalGeneration
    )
    tokenizer_module = _local_src.load("tokenizer")
    _local_src.load("plugin").register_tokenizer_mode(tokenizer_module.__name__)

    model_config = AutoConfig.from_pretrained(
        MODEL_PATH, revision=_REVISION, trust_remote_code=True
    )
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    assert model_config.torch_dtype == torch.bfloat16
    tokenizer = tokenizer_module.load_hf_tokenizer(MODEL_PATH, revision=_REVISION)
    # create_offline_vllm_generate_fn sizes the logit rows from the tokenizer
    # vocabulary, which is the model's 152,064 ids.
    assert tokenizer.vocab_size == model_config.text_config.vocab_size

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when MODEL_PATH points at a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=_reference.resolve_checkpoint_dir(),
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=_reference.load_text_reference,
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
    # max_num_batched_tokens equals seq_len, so each prompt prefills in one
    # step. The two bucket lists pin compilation to the one shape this case
    # uses.
    llm = LLM(
        model=MODEL_PATH,
        revision=_REVISION,
        tokenizer_revision=_REVISION,
        tokenizer_mode=tokenizer_module.TOKENIZER_MODE,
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
        generate_fn = create_offline_vllm_generate_fn(llm, OUTPUT_LENGTH)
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
