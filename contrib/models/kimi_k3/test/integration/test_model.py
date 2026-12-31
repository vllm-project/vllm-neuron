# SPDX-License-Identifier: Apache-2.0
"""Integration test of Kimi-K3 / Kimi-K3.1 served through vLLM on Neuron (Trn3).

The test serves the release checkpoint with the implementation in ``src/`` and
compares the raw per-token logits with a CPU golden reference three ways (FP32
HF, BF16 HF and Neuron), as ``contrib/models/deepseek_v4`` does: 16 greedy
tokens for each prompt, full-vocabulary logits, ``result.passed`` plus the
per-prompt checks ``pp_max_linf_1.5x`` and ``pp_max_l2_1.5x`` for every prompt.

Cases
-----
``test_model_accuracy`` (``KIMI_K3_CHECKPOINT``, Kimi-K3 or Kimi-K3.1-Pro): the
DSV4 prompt set (6, 24 and 1,952-2,016 tokens) at a 2,048-token model length,
batch 1 and batch 4 (four copies of each prompt). For Kimi-K3.1 every prompt is
within the DSA top-2048, so the indexer selects every key.

``test_k31_sparse_accuracy`` (``KIMI_K31_CHECKPOINT``): one prompt of 3,968-4,080
tokens at a 4,096-token model length, so the indexer drops keys; the test also
asserts that the reference's top-k selected strictly fewer keys than were
causally visible on every row past 2,048 keys.

``test_k31_sparse_path_matches_dense_on_short_prompts``: short Kimi-K3.1
prompts decode the same tokens on the top-k path (model length 4,096) and the
dense path (2,048).

Reference goldens
-----------------
``kimi_k3_test_utils`` streams the 93-layer HF reference (Moonshot's
``modeling_kimi_linear.py`` with fla's torch references, the Kimi-K3.1 indexer
from upstream vLLM / SGLang) one layer at a time on the host CPU, so it never
holds more than one layer of dequantized weights. It is independent of
``src/``. The goldens are cached in ``VLLM_NEURON_GOLDEN_CACHE_DIR``
(``vllm_neuron.accuracy.get_cached_reference_goldens``, key: model id, BF16, 16
tokens, the prompts and ``kimi_k3_test_utils.golden_variant``). A cache miss
computes them in the test (hours); precompute them instead with
``python contrib/models/kimi_k3/test/kimi_k3_test_utils.py goldens`` (README,
"Testing").

Registration: option 1 of contrib/README.md (``ModelRegistry.register_model`` in
this process; the engine core and workers are forked).

Environment:
    KIMI_K3_CHECKPOINT   checkpoint of test_model_accuracy (Kimi-K3 or Kimi-K3.1-Pro)
    KIMI_K31_CHECKPOINT  Kimi-K3.1-Pro checkpoint of the two Kimi-K3.1 tests
    KIMI_K3_HF_DIR       Kimi-K3 repo files (modeling code), on a golden cache miss
    VLLM_NEURON_GOLDEN_CACHE_DIR  golden cache
    KIMI_K3_TP           tensor-parallel size (default 32)
    KIMI_K3_NNODES, KIMI_K3_NODE_RANK, KIMI_K3_MASTER_ADDR, KIMI_K3_MASTER_PORT
                         one TP group over several nodes: run the same pytest
                         command on every node; rank 0 runs the tests, the other
                         ranks serve their workers headless for each engine.
    KIMI_K3_BUCKET, KIMI_K3_KV_SEGMENT
                         prefill bucket and KV segment of every case (default per
                         model, PREFILL_BUCKETS)
    KIMI_K31_SPARSE_BUCKET  prefill bucket of the sparse case (default as above)

Running (one node):
    pytest contrib/models/kimi_k3/test/integration/test_model.py -v -s --timeout=36000
"""

import json
import os

import pytest
import torch

import kimi_k3_test_utils as utils
from _local_src import src_package

OUTPUT_LENGTH = utils.OUTPUT_LENGTH

# The BF16 tolerance map of the contrib template (as DSV4).
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The largest L-inf and L2 error of the Neuron logits against FP32 stay under
# 1.5x those of the CPU BF16 reference, for every prompt (as DSV4).
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_1.5x")

MAX_MODEL_LEN = 2048
K31_SPARSE_MODEL_LEN = 4096

# Prefill bucket (``max_num_batched_tokens``) and KV segment
# (``kv_segment_size_buckets``) per model. The prefill graph of the 93 layers grows
# with the bucket, and neuronx-cc stops a graph with too many instructions
# (NCC_EVRF007). These buckets keep it near the largest graph that compiled at TP 128
# (README, "Testing", with the instruction counts). Model Runner V2 prefills a longer
# prompt in segments of the bucket.
PREFILL_BUCKETS = {
    utils.K3_MODEL_ID: (256, 512),
    utils.K31_MODEL_ID: (128, 512),
}

# Short prompts of the sparse == dense check.
SPARSE_DENSE_PROMPTS = [
    "The capital of France is",
    "Question: What is 17 * 23? Answer:",
]

# The first start compiles the graphs, which can outlast vLLM's defaults.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "14400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "7200",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
    "VLLM_NEURON_BARRIER_TIMEOUT": "14400",
}

torch.manual_seed(42)


def _checkpoint(env: str = utils.CHECKPOINT_ENV) -> str:
    path = os.environ.get(env)
    if not path or not os.path.isfile(os.path.join(path, "config.json")):
        pytest.skip(f"Set {env} to a local Kimi-K3 / Kimi-K3.1 checkpoint directory.")
    return path


def _node_rank() -> int:
    return int(os.environ.get("KIMI_K3_NODE_RANK", "0"))


def _prefill(checkpoint: str) -> dict:
    """``bucket`` and ``kv_segment`` of ``_make_llm`` for ``checkpoint`` (PREFILL_BUCKETS)."""
    bucket, kv_segment = PREFILL_BUCKETS[utils.model_id_of(checkpoint)]
    bucket = int(os.environ.get("KIMI_K3_BUCKET", bucket))
    kv_segment = int(os.environ.get("KIMI_K3_KV_SEGMENT", kv_segment))
    return {"bucket": bucket, "kv_segment": max(kv_segment, bucket)}


def _head_overrides(model_path: str, tp: int) -> dict:
    """``hf_overrides`` for a TP degree that does not divide the 96 heads.

    vLLM requires ``num_attention_heads % tp == 0`` (it reads the count from the
    text config); pass the padded count and the real one (src/config.py reads
    ``unpadded_num_attention_heads``), as minimax_m2 does.
    """
    with open(os.path.join(model_path, "config.json")) as f:
        heads = json.load(f)["text_config"]["num_attention_heads"]
    if heads % tp == 0:
        return {}
    padded = -(-heads // tp) * tp
    return {"text_config": {"num_attention_heads": padded, "unpadded_num_attention_heads": heads}}


def _engine_kwargs(model_path: str, batch_size: int, seq_len: int, bucket: int | None = None,
                   kv_segment: int | None = None) -> dict:
    tp = int(os.environ.get("KIMI_K3_TP", "32"))
    bucket = bucket or seq_len
    kwargs = dict(
        model=model_path,
        trust_remote_code=True,  # Kimi-K3.1 (model_type kimi_k31) has no vLLM config class
        tensor_parallel_size=tp,
        enable_expert_parallel=True,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=bucket,
        max_num_seqs=batch_size,
        block_size=128,
        # Logit validation: the full vocabulary of raw logits, no async
        # scheduling (it returns no logprobs), deterministic greedy sampling.
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        # See README, "MXFP4 experts".
        hf_overrides={"quantization_config": {}, **_head_overrides(model_path, tp)},
        additional_config={
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [bucket],
                "num_seqs_buckets": [batch_size],
                # Model Runner V2 splits a prompt longer than the bucket only
                # with segmented prefill (README, "Usage").
                **({"kv_segment_size_buckets": [kv_segment]} if kv_segment else {}),
            }
        },
    )
    nnodes = int(os.environ.get("KIMI_K3_NNODES", "1"))
    if nnodes > 1:
        kwargs.update(nnodes=nnodes, node_rank=_node_rank(),
                      master_addr=os.environ["KIMI_K3_MASTER_ADDR"],
                      master_port=int(os.environ.get("KIMI_K3_MASTER_PORT", "29611")))
    return kwargs


def _register() -> None:
    from vllm import ModelRegistry

    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(f"VLLM_WORKER_MULTIPROC_METHOD={method!r}: the registration in this "
                    "process reaches the engine core and the workers only when they fork.")
    for arch in src_package().ARCHITECTURES:
        ModelRegistry.register_model(arch, src_package().KimiK3ForConditionalGeneration)
    # Serve on Model Runner V2 (README, "Usage").
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
    for name, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(name, value)


def _make_llm(model_path: str, batch_size: int, seq_len: int, **kw):
    """The ``LLM`` on node rank 0; on another rank, serve this rank's workers until the head stops.

    Returns ``None`` on a rank > 0.
    """
    _register()
    kwargs = _engine_kwargs(model_path, batch_size, seq_len, **kw)
    if _node_rank() > 0:
        from vllm.engine.arg_utils import EngineArgs
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        config = EngineArgs(**kwargs).create_engine_config(headless=True)
        MultiprocExecutor(config, monitor_workers=False).start_worker_monitor(inline=True)
        return None
    from vllm import LLM

    return LLM(**kwargs)


def _validate(llm, goldens: dict, batch_size: int) -> None:
    from vllm_neuron.accuracy import multi_prompt_logit_validation

    generate_fn = utils.full_vocab_generate_fn(llm, OUTPUT_LENGTH, goldens["dtype_logits"][0].shape[-1])
    result = multi_prompt_logit_validation(
        prompts_input_ids=[[list(ids) for ids in p] for p in goldens["input_ids"]],
        generate_fn=generate_fn,
        prompts_expected_logits=goldens["dtype_logits"],
        prompts_baseline_logits=goldens["fp32_logits"],
        colorize=True,
        replicate_to_batch_size=batch_size,
        tol_map=TOL_MAP,
    )
    assert result.passed, f"Logit validation failed: {batch_size=}"
    n_prompts = len(result.per_prompt_results)
    for check in PER_PROMPT_CHECKS:
        value = result.aggregate_metrics.get(check)
        assert value == f"{n_prompts}/{n_prompts}", f"{check} is {value}: {batch_size=}"


def _run_case(checkpoint: str, prompts_fn, batch_size: int, seq_len: int, **kw) -> dict | None:
    goldens = None
    if _node_rank() == 0:
        tokenizer = utils.load_tokenizer(checkpoint)
        goldens = utils.cached_goldens(checkpoint, prompts_fn(tokenizer), tokenizer)
        for ids in goldens["input_ids"]:
            assert len(ids[0]) + OUTPUT_LENGTH <= seq_len
    llm = _make_llm(checkpoint, batch_size, seq_len, **kw)
    if llm is None:
        return None
    try:
        _validate(llm, goldens, batch_size)
    finally:
        llm.llm_engine.engine_core.shutdown()
    return goldens


@pytest.mark.integration
@pytest.mark.parametrize("batch_size, seq_len", [(1, MAX_MODEL_LEN), (4, MAX_MODEL_LEN)])
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """The DSV4 prompt set at a 2,048-token model length, batch 1 and 4."""
    assert utils.LONG_PROMPT_TOKENS[1] + OUTPUT_LENGTH <= seq_len
    checkpoint = _checkpoint()
    _run_case(checkpoint, utils.short_case_prompts, batch_size, seq_len, **_prefill(checkpoint))


@pytest.mark.integration
def test_k31_sparse_accuracy() -> None:
    """Kimi-K3.1, one ~4,000-token prompt: the DSA top-2048 drops keys."""
    checkpoint = _checkpoint(utils.K31_CHECKPOINT_ENV)
    assert utils.model_id_of(checkpoint) == utils.K31_MODEL_ID
    assert utils.K31_SPARSE_PROMPT_TOKENS[1] + OUTPUT_LENGTH <= K31_SPARSE_MODEL_LEN
    prefill = _prefill(checkpoint)
    bucket = int(os.environ.get("KIMI_K31_SPARSE_BUCKET", prefill["bucket"]))
    goldens = _run_case(checkpoint, utils.k31_sparse_case_prompts, 1, K31_SPARSE_MODEL_LEN,
                        bucket=bucket, kv_segment=max(prefill["kv_segment"], bucket))
    if goldens is None:
        return
    with open(os.path.join(checkpoint, "config.json")) as f:
        topk = json.load(f)["text_config"]["dsa_config"]["index_topk"]
    for stats in (goldens["dsa_stats"][0], goldens["dsa_stats_fp32"][0]):
        # Rows with more causally visible keys than topk exist, and each of them
        # selected topk keys, strictly fewer than it could see.
        assert stats["sparse_rows"] > 0, stats
        assert stats["max_selected_sparse"] == topk, stats
        assert stats["min_dropped_sparse"] >= 1, stats


@pytest.mark.integration
def test_k31_sparse_path_matches_dense_on_short_prompts() -> None:
    """K3.1 greedy tokens: top-k path (max_model_len 4096) == dense path (2048)."""
    from vllm import SamplingParams

    k31 = _checkpoint(utils.K31_CHECKPOINT_ENV)
    prompts = None
    if _node_rank() == 0:
        tokenizer = utils.load_tokenizer(k31)
        prompts = [{"prompt_token_ids": tokenizer(p).input_ids} for p in SPARSE_DENSE_PROMPTS]
    params = SamplingParams(temperature=0.0, max_tokens=OUTPUT_LENGTH)
    tokens = []
    for seq_len in (2048, 4096):
        llm = _make_llm(k31, len(SPARSE_DENSE_PROMPTS), seq_len, **_prefill(k31))
        if llm is None:
            continue
        try:
            tokens.append([list(o.outputs[0].token_ids) for o in llm.generate(prompts, params)])
        finally:
            llm.llm_engine.engine_core.shutdown()
    if _node_rank() == 0:
        assert tokens[0] == tokens[1]
