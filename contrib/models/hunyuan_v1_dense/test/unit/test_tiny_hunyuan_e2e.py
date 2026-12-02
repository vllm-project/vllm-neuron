# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny E2E inference test for the HunYuan Dense V1 model.

Run the full vLLM pipeline (model load, weight load, forward, NKI kernel
dispatch, sampling, output) on CPU. The test uses no Neuron hardware and no
real weights. It builds a 2-layer random-weight checkpoint with
``save_pretrained()``.

These HunYuan-specific paths run here:
  - Per-head QK-norm AFTER RoPE (prefill and decode).
  - Dynamic NTK-alpha RoPE from the ``rope_scaling`` config.
  - Tied embeddings. The lm_head loads model.embed_tokens.weight.
  - An odd vocab (257). The LM head pads the vocab to a multiple of the TP
    degree (258 at TP 2), and a pad logit must never give a sampled token.
  - Chunked prefill through the segmented-attention branch: a prompt longer
    than one prefill chunk takes two steps, and the second step reads the KV
    cache that the first step wrote (``test_chunked_segmented_prefill``).
  - The ``hunyuan_v1_dense`` tokenizer mode: a plain-text prompt reaches the
    engine with the BOS token first (``test_tokenizer_mode_adds_bos``).

NKI constraints: ``hidden_size % 256 == 0``, ``head_dim <= 128``, and
``num_key_value_heads = 2`` (TP2 gives one KV head on each rank).

The test registers this folder's factory with vLLM's ``ModelRegistry`` before
it builds the engine (option 1 of ``contrib/README.md``). vLLM maps
``HunYuanDenseV1ForCausalLM`` to its own Transformers backend, so the call
replaces that entry. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are forked from it,
so the registration is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        contrib/models/hunyuan_v1_dense/test/unit/test_tiny_hunyuan_e2e.py -v
"""

import os
import shutil

import pytest
import torch
from transformers import HunYuanDenseV1Config, HunYuanDenseV1ForCausalLM
from vllm import LLM, ModelRegistry, SamplingParams

from _local_src import src_module, src_package
from hunyuan_test_utils import ARCHITECTURE, write_tiny_tokenizer

pytestmark = [pytest.mark.fast]

# These tests need the environment below. It lives in a module-scoped
# fixture, so the other unit tests in this directory are unaffected:
# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the V1 engine core subprocess hangs in
#   CPU mode. In-process mode avoids this. TP workers still start safely.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM, so the computed
#   budget is always near zero.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   runs the NKI CPU simulator against a concrete platform target. Without
#   them the worker cannot resolve a device.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

TINY_VOCAB = 257

TINY_HUNYUAN_CONFIG = HunYuanDenseV1Config(
    vocab_size=TINY_VOCAB,
    hidden_size=512,
    intermediate_size=1024,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=128,
    max_position_embeddings=1024,
    rms_norm_eps=1e-5,
    rope_theta=10000.0,
    rope_scaling={"type": "dynamic", "alpha": 1000.0, "factor": 1.0},
    tie_word_embeddings=True,
    use_qk_norm=True,
    use_cla=False,
    attention_bias=False,
    mlp_bias=False,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the env vars for the tiny E2E tests. Restore them at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def tiny_hunyuan_dir(tmp_path_factory):
    """Create a random-weight tiny HunYuan Dense V1 model in bf16 once per module."""
    model_dir = str(tmp_path_factory.mktemp("tiny_hunyuan_v1_dense"))
    torch.manual_seed(42)
    HunYuanDenseV1ForCausalLM(TINY_HUNYUAN_CONFIG).to(torch.bfloat16).save_pretrained(
        model_dir
    )
    return model_dir


def _run_inference(model_dir, tp_size):
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        max_num_seqs=1,
        max_model_len=256,
        block_size=128,
        tensor_parallel_size=tp_size,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=128,
        additional_config={"neuron_config": {"num_batched_tokens_buckets": [128, 256]}},
    )
    outputs = llm.generate(
        [{"prompt_token_ids": list(range(3, 13))}],
        SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True),
    )
    assert len(outputs) == 1
    token_ids = list(outputs[0].outputs[0].token_ids)
    assert len(token_ids) == 8
    assert all(0 <= t < TINY_VOCAB for t in token_ids), token_ids


# The TP 2 cases run before test_tp1: at TP 1 the worker runs in this process
# and sets up a TP group of size 1, which a later TP 2 engine's forked
# workers would inherit.


def test_tp2(tiny_hunyuan_dir):
    """TP2: padded vocab, fused QKV + GQA load, multi-worker dispatch."""
    _run_inference(tiny_hunyuan_dir, tp_size=2)


# Chunked prefill: the prompt is longer than one prefill chunk, so it takes two
# prefill steps of SEGMENT_TOKENS. kv_segment_size_buckets selects the
# segmented-attention branch of HunYuanAttention.forward_prefill for both
# steps, and the second step attends to the KV cache that the first step
# wrote.
SEGMENT_TOKENS = 512
LONG_PROMPT = [3 + (7 * i) % (TINY_VOCAB - 3) for i in range(900)]
LONG_MAX_MODEL_LEN = 1024

# Largest normalized logit error, max|vLLM - HF FP32| / max|HF FP32|, of the
# first generated token. The BF16 engine sits well inside it; a prefill that
# reads the wrong KV positions does not.
SEGMENTED_MAX_LINF = 0.05


def _first_token_logits(model_dir, max_num_batched_tokens, neuron_config):
    """Run LONG_PROMPT at TP2 and return the raw logits of the first token."""
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        max_num_seqs=1,
        max_model_len=LONG_MAX_MODEL_LEN,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=128,
        tensor_parallel_size=2,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=32,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                **neuron_config,
            }
        },
    )
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": LONG_PROMPT}],
            SamplingParams(
                temperature=0.0,
                max_tokens=2,
                logprobs=TINY_VOCAB,
                detokenize=False,
                ignore_eos=True,
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
    first = outputs[0].outputs[0].logprobs[0]
    row = torch.full((TINY_VOCAB,), -float("inf"))
    row[torch.tensor(list(first.keys()))] = torch.tensor(
        [lp.logprob for lp in first.values()]
    )
    return row


def test_chunked_segmented_prefill(tiny_hunyuan_dir):
    """Two-step segmented prefill matches HF FP32 and a one-step prefill."""
    hf = HunYuanDenseV1ForCausalLM.from_pretrained(
        tiny_hunyuan_dir, dtype=torch.float32
    ).eval()
    with torch.no_grad():
        reference = hf(torch.tensor([LONG_PROMPT])).logits[0, -1].float()

    segmented = _first_token_logits(
        tiny_hunyuan_dir,
        SEGMENT_TOKENS,
        {
            "num_batched_tokens_buckets": [SEGMENT_TOKENS],
            "kv_segment_size_buckets": [SEGMENT_TOKENS],
        },
    )
    # The same prompt in one prefill step, without KV segments.
    single_shot = _first_token_logits(
        tiny_hunyuan_dir,
        LONG_MAX_MODEL_LEN,
        {"num_batched_tokens_buckets": [LONG_MAX_MODEL_LEN]},
    )

    scale = reference.abs().max()
    for name, logits in (("segmented", segmented), ("single-shot", single_shot)):
        assert torch.isfinite(logits).all(), f"{name}: a logit is not finite"
        linf = float((logits - reference).abs().max() / scale)
        print(f"[tiny-segmented] {name}: max normalized error vs HF FP32 {linf:.5f}")
        assert linf <= SEGMENTED_MAX_LINF, (
            f"{name} prefill: max normalized logit error {linf:.4f} vs HF FP32, "
            f"bound {SEGMENTED_MAX_LINF}"
        )


def test_tokenizer_mode_adds_bos(tiny_hunyuan_dir, tmp_path):
    """A text prompt gets the BOS token through the tokenizer mode, at TP2."""
    model_dir = tmp_path / "with_tokenizer"
    shutil.copytree(tiny_hunyuan_dir, model_dir)
    bos = write_tiny_tokenizer(model_dir, TINY_VOCAB)

    tokenizer = src_module("tokenizer")
    tokenizer.register_tokenizer_mode()
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=str(model_dir),
        tokenizer_mode=tokenizer.TOKENIZER_MODE,
        max_num_seqs=1,
        max_model_len=256,
        block_size=128,
        tensor_parallel_size=2,
        enforce_eager=True,
        enable_prefix_caching=False,
        num_gpu_blocks_override=128,
        additional_config={"neuron_config": {"num_batched_tokens_buckets": [128, 256]}},
    )
    try:
        outputs = llm.generate(
            ["w5 w6 w7 w8"],
            SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
    assert list(outputs[0].prompt_token_ids) == [bos, 5, 6, 7, 8]
    assert len(outputs[0].outputs[0].token_ids) == 2


def test_tp1(tiny_hunyuan_dir):
    """TP1: single-worker full pipeline (one 257-column LM-head shard, no pad)."""
    _run_inference(tiny_hunyuan_dir, tp_size=1)
