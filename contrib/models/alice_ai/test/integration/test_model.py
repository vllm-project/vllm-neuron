# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the AliceAI contrib model, served through vLLM on Neuron.

The test serves ``yandex/AliceAI-Foundation-80B-A3B-Base`` with the
implementation in ``contrib/models/alice_ai/src/`` and compares the raw
per-token logits with a HuggingFace golden reference on CPU, as the template
in ``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``.

The offline ``LLM(...)`` path starts the engine-core and worker processes with
the ``fork`` start method, so they inherit the populated ``ModelRegistry``.
``_require_fork_start_method`` fails the test if
``VLLM_WORKER_MULTIPROC_METHOD`` selects another method.

Checkpoint
----------
``ALICE_AI_80B_CHECKPOINT`` points at a local copy of the pinned revision.
Without it, the test downloads ``REVISION`` from the HuggingFace Hub (about
163 GB). The config and the HF model are remote code, so the test passes
``trust_remote_code=True``.

Running
-------
TP 16 at LNC 2 on one trn2.48xlarge node (16 of its 64 logical NeuronCores):

    pytest contrib/models/alice_ai/test/integration/test_model.py \\
        -v -s --timeout=21600 > /tmp/test_output.txt 2>&1

The CPU reference of the 80B checkpoint holds the FP32 model in host memory
(about 320 GB).

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``from_pretrained`` leaves the
non-persistent RoPE ``inv_freq`` buffer of the remote model uninitialized, so
``_load_reference`` rebuilds it from the config with the remote rotary class;
the checkpoint weights are unchanged. ``golden_variant`` keys the cache on
that loader and the pinned revision. ``create_offline_vllm_generate_fn`` wraps
the vLLM ``LLM`` so that it returns dense per-token logits, and
``multi_prompt_logit_validation`` compares the three. ``result.passed`` is
true when every prompt passes the two-way check (no argmax divergence beyond
1 BF16 ULP and every top-K error within ``TOL_MAP``), or when an aggregate
three-way check passes. Only the positions of the two short prompts and their
16 decoded tokens are checked.

``create_offline_vllm_generate_fn`` sizes each logit row from
``get_tokenizer().vocab_size``. The engine starts with
``skip_tokenizer_init=True`` (the prompts reach it as token ids), so
``_ModelVocabLLM`` reports the model's ``vocab_size`` (129,024).
"""

import os
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_package

MODEL_ID = "yandex/AliceAI-Foundation-80B-A3B-Base"
REVISION = "6feae06f7971c4e3c739c9630f3d22a058030643"
CHECKPOINT_ENV = "ALICE_AI_80B_CHECKPOINT"
ARCHITECTURE = "AliceAIForCausalLM"

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The prompts to validate. The reference logits are computed from these same
# prompts, so no expected text or logits are hard-coded here.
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

# TP 16 on one trn2.48xlarge node. AliceAI has 16 query heads, 2 KV heads and
# 32 KDA heads: TP 16 gives 1 query head, a copy of its KV head, 2 KDA heads
# and 32 of the 512 experts on each rank (about 10.1 GB of BF16 weights).
TENSOR_PARALLEL_SIZE = 16

# The Logical NeuronCore degree. At LNC 2 each rank has 24 GiB of HBM. The
# default of vLLM Neuron 0.32 is LNC 1 (12 GiB per rank); the test sets the
# degree explicitly, because some environments (for example the Kubernetes
# Neuron device plugin) set NEURON_LOGICAL_NC_CONFIG themselves.
LOGICAL_NC_CONFIG = 2

# Deterministic results across runs.
torch.manual_seed(42)


def _checkpoint() -> str:
    """Return a local directory of the checkpoint at ``REVISION``."""
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


def _require_fork_start_method() -> None:
    """Stop unless the engine processes inherit the registration by fork."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, and the registration reaches "
            "the engine core and the workers only when they are forked from "
            "it. Unset the variable (the default is fork), or install the "
            "folder (pip install -e contrib/models/alice_ai)."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _load_reference(model_checkpoint: str, dtype: torch.dtype, config=None):
    """Load the HF reference model and rebuild its RoPE ``inv_freq`` buffer.

    The checkpoint does not hold ``inv_freq``, because the buffer is not
    persistent, and the remote ``_init_weights`` has no branch for the rotary
    module. The remote rotary class computes the buffer from the config only,
    so a new instance gives the values that the remote code defines.
    """
    from vllm_neuron.accuracy.goldens.reference_model import init_hf_model

    model = init_hf_model(model_checkpoint, dtype, config=config)
    rebuilt = 0
    for module in model.modules():
        if type(module).__name__ != "AliceAIRotaryEmbedding":
            continue
        with torch.device("cpu"):
            fresh = type(module)(model.config)
        module.inv_freq = fresh.inv_freq.to(module.inv_freq.device)
        rebuilt += 1
    if rebuilt == 0:
        raise RuntimeError(
            "The HF reference model has no AliceAIRotaryEmbedding module. "
            "Check the remote modeling code of the revision."
        )
    return model


class _ModelVocabLLM:
    """Give ``create_offline_vllm_generate_fn`` the model's vocab size.

    ``generate_fn`` reads only ``get_tokenizer().vocab_size`` and
    ``generate(...)``. Reporting the model's vocabulary makes it request the
    logit of every id, so each row has the reference width.
    """

    def __init__(self, llm, vocab_size: int):
        self._llm = llm
        self._vocab_size = vocab_size

    def generate(self, *args, **kwargs):
        return self._llm.generate(*args, **kwargs)

    def get_tokenizer(self):
        return SimpleNamespace(vocab_size=self._vocab_size)


# Batch 1 and batch 4 (four copies of each prompt) at a 256-token model
# length. Each pair compiles its own graphs. Each prompt prefills in one step,
# so the model length is also the token count of the one prefill graph, and
# the KDA chunk loop of that graph unrolls one step per 64 tokens in each of
# the 36 KDA layers: the cases use 256 tokens instead of the template's 2048
# to bound the compile time.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 256),
        (4, 256),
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
    model_path = _checkpoint()

    # Compute (or load from cache) the reference logits for PROMPTS. The
    # checkpoint config has no dtype and the engine serves BF16, so the
    # same-dtype reference is BF16.
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # The checkpoint tokenizer has no pad token, and the reference tokenizes
    # with ``padding=True``. It tokenizes one prompt at a time, so no pad token
    # reaches the input ids.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is
    # what the reference model loads from.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"hf-rope-rebuilt-rev-{REVISION[:12]}",
        model_loader=_load_reference,
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    print(f"Prompt lengths: {[len(prompt[0]) for prompt in prompts_input_ids]}")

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
    # max_num_batched_tokens equals seq_len, so each prompt prefills in one
    # step. The two bucket lists pin compilation to the one prefill shape and
    # the one decode batch this case uses. logical_nc_config overrides
    # NEURON_LOGICAL_NC_CONFIG.
    llm = LLM(
        model=model_path,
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
