# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the MiniCPM-V 4.7 text stack, served through vLLM on Neuron.

The test serves the text stack of ``openbmb/MiniCPM-V-4.7-35B-A3B`` with the
implementation in ``contrib/models/minicpmv4_7/src/`` and compares the raw
per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does. The vision
tower is not part of the implementation; the prompts are text.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``, and adds the
``minicpmv4_7`` config class to ``transformers.AutoConfig``.

The offline ``LLM(...)`` path starts the engine-core and worker processes with
the ``fork`` start method, so they inherit the populated ``ModelRegistry`` and
the config class. ``_require_fork_start_method`` fails the test if
``VLLM_WORKER_MULTIPROC_METHOD`` selects another method.

Checkpoint
----------
``MINICPMV4_7_CHECKPOINT`` points at a local copy of the pinned revision.
Without it, the test downloads that revision (``HF_REVISION`` in
``test/minicpmv4_7_test_utils.py``) from the HuggingFace Hub, about 71 GB.

Running
-------
TP 16 with expert parallelism at LNC 1 on one trn2.48xlarge node (16 of its
128 logical NeuronCores):

    pytest contrib/models/minicpmv4_7/test/integration/test_model.py \\
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. transformers 5.17 has no
``minicpmv4_7`` model class, so ``model_loader`` loads the text stack as the
``Qwen3_5MoeForCausalLM`` that transformers ships for the ``qwen3_5_moe_text``
``text_config`` (``load_text_stack_reference``), and ``golden_variant`` keys
the cache on that loader and the pinned revision.
``create_offline_vllm_generate_fn`` wraps the vLLM ``LLM`` so that it returns
dense per-token logits, and ``multi_prompt_logit_validation`` compares the
three. ``result.passed`` is true when every prompt passes the two-way check
(no argmax divergence beyond 1 BF16 ULP and every top-K error within
``TOL_MAP``), or when an aggregate three-way check passes. Only the positions
of the two short prompts and their 16 decoded tokens are checked.

``create_offline_vllm_generate_fn`` sizes each logit row from
``get_tokenizer().vocab_size``. ``_ModelVocabLLM`` reports the model's
``vocab_size`` (248,144) instead, so every row has the width of the HF
reference. The engine starts with ``skip_tokenizer_init=True``: the prompts
reach it as token ids.
"""

import os
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_package
from minicpmv4_7_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    HF_REVISION,
    MODEL_ID,
    load_text_stack_reference,
    resolve_checkpoint,
)

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# The BF16 dense-golden tolerance map. The argmax (divergence) lower bound
# stays strict at 1e-5: a nonzero divergence is a real correctness bug and must
# not be widened to hide it. The per-K upper bounds bound the allowed top-K
# logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# TP 16 on one trn2.48xlarge node. 16 query heads and 2 KV heads: TP 16 gives
# 1 query head on each rank, and each KV head is on 8 ranks. The 16 GDN key
# heads and 32 GDN value heads give 1 and 2 on each rank. Expert parallelism
# inside the TP group (EP 16) gives each rank 16 of the 256 experts with the
# full intermediate dim of 512.
TENSOR_PARALLEL_SIZE = DEVICE_TP

# The Logical NeuronCore degree. LNC 1 is the default of vLLM Neuron 0.32; the
# test sets it explicitly, because some environments (for example the
# Kubernetes Neuron device plugin) set NEURON_LOGICAL_NC_CONFIG=2.
LOGICAL_NC_CONFIG = 1

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Stop unless the engine processes inherit the registration by fork."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, and the registration reaches "
            "the engine core and the workers only when they are forked from "
            "it. Unset the variable (the default is fork), or install the "
            "folder (pip install -e contrib/models/minicpmv4_7)."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it and its config with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    package = src_package()
    package.register_hf_config()
    ModelRegistry.register_model(ARCHITECTURE, getattr(package, ARCHITECTURE))


class _ModelVocabLLM:
    """Give ``create_offline_vllm_generate_fn`` the model's vocab size.

    ``generate_fn`` reads only ``get_tokenizer().vocab_size`` and
    ``generate(...)``. Reporting the model's vocabulary makes it request the
    logit of every id, so each row has the HF width.
    """

    def __init__(self, llm, vocab_size: int):
        self._llm = llm
        self._vocab_size = vocab_size

    def generate(self, *args, **kwargs):
        return self._llm.generate(*args, **kwargs)

    def get_tokenizer(self):
        return SimpleNamespace(vocab_size=self._vocab_size)


# Batch 1 and batch 4 (four copies of each prompt) at a 2,048-token model
# length. Each pair compiles its own graphs.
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
        create_offline_vllm_generate_fn,
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    _register_model()
    model_path = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for
    # PROMPTS. The checkpoint stores BF16 weights and the engine serves BF16,
    # so the same-dtype reference is BF16.
    model_config = AutoConfig.from_pretrained(model_path)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is
    # what the reference model loads from. ``golden_variant`` keys the cache on
    # the text-stack loader and the pinned revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        model_loader=load_text_stack_reference,
        golden_variant=f"text-stack-rev-{HF_REVISION[:12]}",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    print(f"Prompt lengths: {[len(prompt[0]) for prompt in prompts_input_ids]}")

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
    # Model-specific: enable_expert_parallel gives EP 16 inside the TP group,
    # and max_num_batched_tokens equals seq_len, so each prompt prefills in one
    # step. The recurrent state does not support prefix caching. The platform
    # sets the KV block size so that an attention page holds a recurrent state
    # page. The two bucket lists pin compilation to the one prefill shape and
    # the one decode batch this case uses. logical_nc_config overrides
    # NEURON_LOGICAL_NC_CONFIG.
    llm = LLM(
        model=model_path,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        enable_expert_parallel=True,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        skip_tokenizer_init=True,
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
        generate_fn = create_offline_vllm_generate_fn(
            _ModelVocabLLM(llm, model_config.get_text_config().vocab_size),
            OUTPUT_LENGTH,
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
