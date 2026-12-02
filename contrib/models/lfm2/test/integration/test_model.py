# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the LFM2 contrib model, served through vLLM on Neuron.

The test serves ``LiquidAI/LFM2-1.2B`` with the implementation in
``contrib/models/lfm2/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, in the shape of
``contrib/models/template/test/integration/test_model.py``.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``, "How do I register a
custom model with vLLM?"). It loads the factory straight out of this folder,
through ``test/_local_src.py``. vLLM 0.32 ships its own ``Lfm2ForCausalLM``,
so the registration replaces the built-in entry.

The registration reaches vLLM's engine-core and worker processes by
inheritance: the offline ``LLM(...)`` path starts them with the ``fork`` start
method, so they inherit this process's ``sys.modules`` and the populated
``ModelRegistry``. ``_require_fork_start_method`` stops the test if
``VLLM_WORKER_MULTIPROC_METHOD`` selects another method. If this folder is also
installed (``pip install -e contrib/models/lfm2``), its plugin entry point
registers the same implementation in every process.

Checkpoint
----------
``LFM2_1_2B_CHECKPOINT`` points at a local copy of the pinned revision.
Without it, the test downloads the JSON and safetensors files of the pinned
revision (``HF_REVISION`` in ``test/lfm2_test_utils.py``) from the HuggingFace
Hub, about 2.3 GB.

Running
-------
The configuration runs TP 2 on one trn2.48xlarge node at LNC 1, which uses 2
of its 128 logical NeuronCores:

    pytest contrib/models/lfm2/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Scope
-----
The two prompts are single sentences, so the logits are checked at the first
few dozen positions only. The cases configure a 2048-token model length, but
positions past the prompt and its 16 decoded tokens are not checked by this
test. LFM2 has full causal attention with RoPE in its attention layers (no
sliding window, no ALiBi, no chunked or local attention), and the 3-tap short
convolution of its conv layers is crossed by any prompt of more than 2 tokens,
so no position boundary needs a long prompt.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``create_offline_vllm_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits, and
``multi_prompt_logit_validation`` compares the three. ``result.passed`` is true
when every prompt passes the two-way check (no argmax divergence beyond 1 BF16
ULP and every top-K error within ``TOL_MAP``), or when an aggregate three-way
check passes (``agg_sigma_ratio`` at most 1.0, or ``agg_bc``). The test asserts
``result.passed``.

Vocabulary width
----------------
``create_offline_vllm_generate_fn`` requests ``get_tokenizer().vocab_size``
logprobs per step and sizes each row from that value. ``_ModelVocabLLM``
reports the model's ``vocab_size`` (65,536) instead, so ``generate_fn``
requests the logit of every id the model scores and every row has the width of
the HF reference, whatever base vocabulary size the tokenizer reports. The
engine starts with ``skip_tokenizer_init=True``: the prompts reach it as token
ids and the comparison reads only the logits.
"""

import os
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_package
from lfm2_test_utils import (
    ARCHITECTURE,
    BLOCK_SIZE,
    DEVICE_TP,
    HF_REVISION,
    MODEL_ID,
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

# The BF16 dense-golden tolerance map of the contrib template. The argmax
# (divergence) lower bound stays strict at 1e-5: a nonzero divergence is a real
# correctness bug and must not be widened to hide it. The per-K upper bounds
# bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# One trn2.48xlarge node at TP 2 (``DEVICE_TP`` in test/lfm2_test_utils.py).
# LFM2-1.2B has 32 Q heads and 8 KV heads of size 64: TP 2 gives 16 Q heads
# and 4 KV heads per rank, 1,024 conv channels, 4,096 MLP columns and 32,768
# LM head rows.
TENSOR_PARALLEL_SIZE = DEVICE_TP

# The Logical NeuronCore degree. LNC 1 is the default of vLLM Neuron 0.32; the
# test sets it explicitly, because some environments (for example the
# Kubernetes Neuron device plugin) set NEURON_LOGICAL_NC_CONFIG=2. At LNC 1 a
# rank has 12 GiB of HBM, and the BF16 weights of one TP 2 rank take about
# 1.3 GB.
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
            "folder (pip install -e contrib/models/lfm2)."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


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


# The (batch_size, seq_len) pairs: batch 1 and batch 4 (four copies of each
# prompt, through replicate_to_batch_size) with a 2,048-token model length.
# Each pair compiles its own graphs, so the list stays short.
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
    # so the same-dtype reference is BF16. transformers loads the checkpoint
    # with its own Lfm2ForCausalLM.
    model_config = AutoConfig.from_pretrained(model_path)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is
    # what the reference model loads from. ``golden_variant`` keys the cache on
    # the pinned revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"rev-{HF_REVISION[:12]}",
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
    # max_num_batched_tokens equals seq_len, so each prompt prefills in one
    # step and segmented prefill stays off. The two bucket lists pin
    # compilation to the one prefill shape and the one decode batch this case
    # uses. block_size 32 gives 64 blocks for a 2,048-token sequence, in the
    # attention KV cache and in the conv state cache. logical_nc_config sets
    # the LNC degree of the run, whatever NEURON_LOGICAL_NC_CONFIG the
    # environment holds.
    llm = LLM(
        model=model_path,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=batch_size,
        block_size=BLOCK_SIZE,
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
            _ModelVocabLLM(llm, model_config.vocab_size), OUTPUT_LENGTH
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
