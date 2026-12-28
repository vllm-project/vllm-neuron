# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the NV-Embed contrib model.

Checkpoint: nvidia/NV-Embed-v2.

The test serves the model offline through vLLM on Neuron with tensor
parallelism 8 on one trn2 node (LNC 1), asks the engine for embeddings, and
compares each embedding with an independent reference of the checkpoint.

Why this test is not the template's logit test
----------------------------------------------
NV-Embed-v2 is a bidirectional encoder with a latent attention head and mean
pooling. It has no LM head, no sampler and no decode phase, so there are no
per-token logits and no greedy sequence to validate. The template's logit
shape (``get_cached_reference_goldens`` plus ``multi_prompt_logit_validation``,
with ``max_logprobs=-1``, ``logprobs_mode="raw_logits"`` and
``on_device_sampling_config={"all_greedy": True}``) has nothing to act on
here. The test keeps the template's three-way comparison and uses the metric
that the plugin defines for pooling models:
``assert_pooling_close_three_way(task="embed")``, a per-vector cosine floor
against the FP32 reference.

The reference
-------------
The HF remote code of the checkpoint does not run with the image's
transformers (see ``test/nv_embed_test_utils.py``), so the reference is an
independent torch transcription of ``modeling_nvembed.py``. It runs on CPU in
FP32 (baseline) and in FP16 (expected, the dtype floor). The results are
cached on local disk (``VLLM_NEURON_GOLDEN_CACHE_DIR``) by
``get_or_compute_goldens``. The FP32 run holds the whole checkpoint in host
memory (about 31 GB).

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
from this folder through ``test/_local_src.py``. The offline ``LLM(...)`` path
starts the engine-core and worker processes with the ``fork`` start method, so
they inherit the registration; the test fails early under ``spawn``.
``pip install -e contrib/models/nv_embed`` registers the architecture in every
process through the plugin entry point instead.

Running
-------
The configuration below needs 8 NeuronCores on one trn2 node (LNC 1):

    pytest contrib/models/nv_embed/test/integration/test_model.py \\
        -v -s --timeout=10800

Set ``NV_EMBED_V2_CHECKPOINT`` to a local copy of the pinned revision to skip
the download.
"""

import hashlib
import os

import pytest
import torch

import nv_embed_test_utils as utils
from _local_src import src_package

ARCHITECTURE = "NVEmbedModel"

# nvidia/NV-Embed-v2 at the pinned revision. The test downloads this revision,
# or uses the local snapshot in NV_EMBED_V2_CHECKPOINT.
MODEL_ID = utils.MODEL_ID
REVISION = utils.HF_REVISION

# Single-node tensor parallelism. The backbone has 32 Q heads and 8 KV heads,
# so TP 8 gives 4 Q heads and 1 KV head per rank. The latent head has 8 heads
# with a head dimension of 4096; TP 8 keeps a 512-wide slice of each head on
# each rank.
TENSOR_PARALLEL_SIZE = 8

# Logical NeuronCore configuration. The 0.32 default is 1; the test sets it
# explicitly, because a device plugin can set another default. At TP 8 the
# FP16 weights are about 2 GB per rank.
LOGICAL_NC_CONFIG = 1

# Context length of the engine, and its one prefill bucket. The prompts below
# are much shorter, so each one is padded to the bucket.
MAX_MODEL_LEN = 1024

# Cosine floor of each embedding against the FP32 reference.
MIN_COS = 0.99

# Two short text prompts. The test sends the token IDs of the HF encode()
# path (BOS, the text tokens, EOS), because the tokenizer does not add EOS.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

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


def _reference(checkpoint: str, token_ids: list[list[int]], dtype: torch.dtype):
    """Return the cached ``[N, H]`` reference embeddings of the run in ``dtype``."""
    from vllm_neuron.utils.golden_cache import get_or_compute_goldens

    digest = hashlib.sha256(repr(token_ids).encode()).hexdigest()[:16]
    return get_or_compute_goldens(
        key_config={
            "test": "nv_embed_v2_reference_embeddings",
            "model": MODEL_ID,
            "revision": REVISION,
            "dtype": str(dtype),
            "ids": digest,
        },
        compute_fn=lambda: utils.reference_embeddings(checkpoint, token_ids, dtype),
    )


def _build_llm(checkpoint: str, seq_len: int, max_num_seqs: int):
    """Build the offline pooling engine of the tested configuration."""
    from vllm import LLM
    from vllm.config import PoolerConfig

    # The pooling runner is required: the model has no LM head. The model
    # rejects prefix caching and chunked prefill (the attention is
    # bidirectional), so prefix caching is off and the batched-token limit
    # equals the context length. The model runs in the FP16 dtype of the
    # checkpoint. The pooler config sets the pooling of the checkpoint: the
    # mean over the tokens, then L2 normalization.
    return LLM(
        model=checkpoint,
        runner="pooling",
        trust_remote_code=True,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="float16",
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=False,
        async_scheduling=False,
        pooler_config=PoolerConfig(seq_pooling_type="MEAN", use_activation=True),
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "num_batched_tokens_buckets": [seq_len],
                "num_seqs_buckets": [max_num_seqs],
            },
        },
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the model through vLLM and validate the embeddings of the prompts.

    Args:
        batch_size: ``max_num_seqs`` of the engine. The two prompts are
            replicated to this many inputs when it is larger than 2.
        seq_len: Context length and prefill bucket of the engine.
    """
    from vllm.inputs import TokensPrompt

    from vllm_neuron.accuracy.testing import assert_pooling_close_three_way

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _register_model()
    checkpoint = utils.get_checkpoint()
    tokenizer = utils.load_tokenizer(checkpoint)
    prompt_ids = [utils.tokenize(tokenizer, p) for p in PROMPTS]
    token_ids = [prompt_ids[i % len(prompt_ids)] for i in range(max(batch_size, 2))]

    # The references first: the FP32 run needs the host memory of the whole
    # checkpoint, before the engine loads its own copy.
    baseline = _reference(checkpoint, prompt_ids, torch.float32)
    expected = _reference(checkpoint, prompt_ids, torch.float16)
    rows = [i % len(prompt_ids) for i in range(len(token_ids))]
    baseline, expected = baseline[rows], expected[rows]

    llm = _build_llm(checkpoint, seq_len, batch_size)
    try:
        outputs = llm.embed([TokensPrompt(prompt_token_ids=ids) for ids in token_ids])
    finally:
        llm.llm_engine.engine_core.shutdown()

    for out, ids in zip(outputs, token_ids):
        assert list(out.prompt_token_ids) == ids
    actual = torch.stack(
        [torch.tensor(out.outputs.embedding, dtype=torch.float32) for out in outputs]
    )
    assert actual.shape == baseline.shape, (
        f"The engine returned {tuple(actual.shape)} embeddings, but the "
        f"reference has {tuple(baseline.shape)}."
    )
    norms = actual.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-3), (
        f"The embeddings are not L2 normalized: {norms.tolist()}."
    )
    result = assert_pooling_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        task="embed",
        name=f"nv_embed/integration/bs{batch_size}/tp{TENSOR_PARALLEL_SIZE}",
        min_cos=MIN_COS,
    )
    print(
        f"worst cos {result.min_tgt_cos:.6f} (floor {MIN_COS}), "
        f"mean cos {result.mean_tgt_cos:.6f}, "
        f"FP16 reference worst cos {result.min_base_cos:.6f}, "
        f"FP16 reference mean cos {result.mean_base_cos:.6f}"
    )
    assert result.passed, f"Embedding validation failed for {batch_size=}, {seq_len=}"

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
