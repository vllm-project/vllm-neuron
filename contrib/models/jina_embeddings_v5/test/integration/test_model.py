# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Jina Embeddings v5 contrib model.

Checkpoint: jinaai/jina-embeddings-v5-text-nano, base encoder weights (the task
LoRA adapters are not applied).

The test serves the model offline through vLLM on Neuron with tensor
parallelism 2 on one trn2 node, asks the engine for embeddings, and compares
each embedding with the HuggingFace ``EuroBertModel`` reference of the
checkpoint.

Why this test is not the template's logit test
----------------------------------------------
Jina Embeddings v5 text nano is a bidirectional encoder with no LM head, no
sampler and no decode phase, so there are no per-token logits and no greedy
sequence to validate. The template's logit shape
(``get_cached_reference_goldens`` plus ``multi_prompt_logit_validation``, with
``max_logprobs=-1``, ``logprobs_mode="raw_logits"`` and
``on_device_sampling_config={"all_greedy": True}``) has nothing to act on
here. The test keeps the template's three-way comparison (FP32 HF baseline,
BF16 HF expected, BF16 Neuron actual) and uses the metric that the plugin
defines for pooling models: ``assert_pooling_close_three_way(task="embed")``,
a per-vector cosine floor against the FP32 reference.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
from this folder through ``test/_local_src.py``. The offline ``LLM(...)`` path
starts the engine-core and worker processes with the ``fork`` start method, so
they inherit the registration; the test fails early under ``spawn``.
``pip install -e contrib/models/jina_embeddings_v5`` registers the
architecture in every process through the plugin entry point instead.

Running
-------
The configuration below needs 2 NeuronCores on one trn2 node (LNC 1):

    pytest contrib/models/jina_embeddings_v5/test/integration/test_model.py \\
        -v -s --timeout=3600

Set ``JINA_V5_CHECKPOINT`` to a local copy of the pinned revision to skip the
download.
"""

import os

import pytest
import torch

import jina_v5_test_utils as utils
from _local_src import src_package

ARCHITECTURE = "JinaEmbeddingsV5Model"

# jinaai/jina-embeddings-v5-text-nano at the pinned revision. The test
# downloads this revision, or uses the local snapshot in JINA_V5_CHECKPOINT.
MODEL_ID = utils.MODEL_ID
REVISION = utils.HF_REVISION

# Single-node tensor parallelism. The model has 12 query heads, 12 KV heads
# and an intermediate size of 3072, so TP 2 gives 6 query heads, 6 KV heads and
# 1536 MLP channels per rank.
TENSOR_PARALLEL_SIZE = 2

# Logical NeuronCore configuration. The 0.32 default is 1; the test sets it
# explicitly, because a device plugin can set another default. At TP 2 the
# BF16 weights are about 0.2 GB per rank.
LOGICAL_NC_CONFIG = 1

# Context length of the engine, and its one prefill bucket. The prompts below
# are much shorter, so each one is padded to the bucket.
MAX_MODEL_LEN = 1024

# Cosine floor of each embedding against the FP32 reference.
MIN_COS = 0.99

# Two short text prompts. vLLM and the HF tokenizer tokenize them the same
# way (checked below): 7 and 12 tokens, each ending with the EOS token.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# EOS token of the checkpoint. The tokenizer appends it and adds no BOS token.
EOS_TOKEN_ID = 128001
# Random 1-token inputs are drawn below the special-token range.
FIRST_SPECIAL_TOKEN_ID = 128000

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
    if method not in (None, "", "fork"):
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. The in-process model "
            "registration reaches the engine processes only under fork. Unset "
            "the variable, or install the folder with pip install -e."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM."""
    from vllm import ModelRegistry

    _require_fork_start_method()
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _build_llm(checkpoint: str, max_num_seqs: int):
    """Build the offline pooling engine of the tested configuration."""
    from vllm import LLM
    from vllm.config import PoolerConfig

    # The pooling runner is required: the model has no LM head. The model
    # rejects prefix caching and chunked prefill (the attention is
    # bidirectional), so prefix caching is off and the batched-token limit
    # equals the context length. The tested setup uses synchronous
    # scheduling. The pooler config sets the pooling of the checkpoint's
    # ``custom_st`` module: the last token, then L2 normalization.
    return LLM(
        model=checkpoint,
        runner="pooling",
        trust_remote_code=True,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=False,
        async_scheduling=False,
        pooler_config=PoolerConfig(seq_pooling_type="LAST", use_activation=True),
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [max_num_seqs],
            },
        },
    )


def _validate(llm, prompts, token_ids, checkpoint: str, tag: str) -> None:
    """Embed ``prompts`` and compare them three ways with the HF reference."""
    from vllm_neuron.accuracy.testing import assert_pooling_close_three_way

    outputs = llm.embed(prompts)
    for out, ids in zip(outputs, token_ids):
        assert list(out.prompt_token_ids) == list(ids), (
            f"vLLM ran the prompt tokens {list(out.prompt_token_ids)[:8]}..., "
            f"but the reference ran {list(ids)[:8]}.... The tokenizations differ."
        )
    actual = torch.stack(
        [torch.tensor(out.outputs.embedding, dtype=torch.float32) for out in outputs]
    )
    references = utils.hf_embeddings(checkpoint, token_ids)
    assert actual.shape == references["fp32"].shape, (
        f"The engine returned {tuple(actual.shape)} embeddings, but the "
        f"reference has {tuple(references['fp32'].shape)}."
    )
    norms = actual.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-3), (
        f"The embeddings are not L2 normalized: {norms.tolist()}."
    )
    result = assert_pooling_close_three_way(
        baseline=references["fp32"],
        expected=references["bf16"],
        actual=actual,
        task="embed",
        name=f"jina_v5/integration/{tag}/tp{TENSOR_PARALLEL_SIZE}",
        min_cos=MIN_COS,
    )
    print(
        f"worst cos {result.min_tgt_cos:.6f} (floor {MIN_COS}), "
        f"mean cos {result.mean_tgt_cos:.6f}, "
        f"BF16-HF worst cos {result.min_base_cos:.6f}, "
        f"BF16-HF mean cos {result.mean_base_cos:.6f}"
    )
    assert result.passed, f"Embedding validation failed for {tag}"


@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_embeddings(batch_size: int, seq_len: int) -> None:
    """Serve the model through vLLM and validate the embeddings of the prompts.

    Args:
        batch_size: ``max_num_seqs`` of the engine. The two prompts are
            replicated to this many inputs when it is larger than 2.
        seq_len: Context length and prefill bucket of the engine.
    """
    from transformers import AutoTokenizer

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")
    assert seq_len == MAX_MODEL_LEN

    _register_model()
    checkpoint = utils.get_checkpoint()
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(max(batch_size, 2))]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    token_ids = [tokenizer(p)["input_ids"] for p in prompts]

    llm = _build_llm(checkpoint, batch_size)
    try:
        _validate(llm, prompts, token_ids, checkpoint, f"prompts_bs{batch_size}")
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")


@pytest.mark.integration
def test_single_token_embeddings() -> None:
    """Validate 1-token inputs, each padded to the prefill bucket.

    The key bounds then keep one real key out of 1,024. The empty string
    tokenizes to the EOS token alone. The other three inputs are seeded
    random 1-token IDs.
    """
    from vllm.inputs import TokensPrompt

    batch_size = 4
    print(f"Testing model with parameters: {batch_size=}, 1-token inputs")

    _register_model()
    checkpoint = utils.get_checkpoint()
    random_ids = utils.random_token_ids(
        7, batch_size, 0, FIRST_SPECIAL_TOKEN_ID, EOS_TOKEN_ID
    )[: batch_size - 1]
    prompts = [""] + [TokensPrompt(prompt_token_ids=[t]) for t in random_ids]
    token_ids = [[EOS_TOKEN_ID]] + [[t] for t in random_ids]

    llm = _build_llm(checkpoint, batch_size)
    try:
        _validate(llm, prompts, token_ids, checkpoint, "single_token")
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, 1-token inputs")
