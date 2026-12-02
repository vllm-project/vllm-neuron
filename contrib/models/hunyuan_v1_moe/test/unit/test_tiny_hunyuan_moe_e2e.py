# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny E2E inference tests for the HunYuan-MoE-V1 model.

Run the full vLLM pipeline (model load, weight load, forward, NKI kernel
dispatch, sampling, output) on CPU. The tests use no Neuron hardware and no
real weights. They build a 2-layer random-weight checkpoint with the
``transformers`` class and ``save_pretrained()``, which writes the per-expert
tensors of the checkpoint format (``mlp.experts.<e>.gate_proj.weight``, ...).

These HunYuan-MoE-specific paths run here:
  - Per-head QK-norm AFTER RoPE (prefill and decode).
  - Dynamic NTK-alpha RoPE from the ``rope_parameters`` config.
  - The softmax top-k router with the FP32 weight, the routed experts and the
    shared MLP, in the prefill path (``NF.router``, ``NF.moe_cte``) and in the
    decode path (``NF.moe_block_tkg``), with expert parallelism (each rank
    holds half of the experts) and without it (each rank holds half of the
    intermediate dimension of every expert).
  - Tied embeddings. The LM head loads model.embed_tokens.weight.
  - An odd vocab (257). The LM head pads the vocab to a multiple of the TP
    degree (258 at TP 2), and a pad logit must never give a sampled token.
  - Chunked prefill through the segmented-attention branch: a prompt longer
    than one prefill chunk takes two steps, and the second step reads the KV
    cache that the first step wrote (``test_chunked_segmented_prefill``).
  - The ``hunyuan_v1_moe`` tokenizer mode: a plain-text prompt reaches the
    engine with the BOS token first (``test_tokenizer_mode_adds_bos``).

The logits of every generated token are compared with the HF FP32 model,
teacher-forced along the tokens that the engine generated.

The tests register this folder's factory with vLLM's ``ModelRegistry`` before
they build the engine (option 1 of ``contrib/README.md``). vLLM maps
``HunYuanMoEV1ForCausalLM`` to its own Transformers backend, so the call
replaces that entry. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are forked from it,
so the registration is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \
        contrib/models/hunyuan_v1_moe/test/unit/test_tiny_hunyuan_moe_e2e.py -v
"""

import os
import shutil

import pytest
import torch
from transformers import HunYuanMoEV1ForCausalLM
from vllm import LLM, ModelRegistry, SamplingParams

from _local_src import src_module, src_package
from hunyuan_moe_test_utils import ARCHITECTURE, tiny_hf_config, write_tiny_tokenizer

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
TINY_CONFIG = tiny_hf_config(vocab_size=TINY_VOCAB)

PROMPT = [3 + (11 * i) % (TINY_VOCAB - 3) for i in range(24)]
OUTPUT_TOKENS = 8

# Largest normalized logit error, max|vLLM - HF FP32| / max|HF FP32|, of a
# generated token. The BF16 engine sits well inside it; a wrong expert, a
# missing shared MLP or a decode step that reads the wrong KV positions does
# not.
MAX_NORMALIZED_ERROR = 0.05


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
def tiny_model_dir(tmp_path_factory):
    """Create a random-weight tiny HunYuan-MoE-V1 model in bf16 once per module."""
    model_dir = str(tmp_path_factory.mktemp("tiny_hunyuan_v1_moe"))
    torch.manual_seed(42)
    model = HunYuanMoEV1ForCausalLM(TINY_CONFIG)
    # The checkpoint keeps the router weight in FP32, so the tiny one does too.
    model = model.to(torch.bfloat16)
    for layer in model.model.layers:
        layer.mlp.gate.wg.float()
    model.save_pretrained(model_dir)
    return model_dir


@pytest.fixture(scope="module")
def hf_fp32(tiny_model_dir):
    return HunYuanMoEV1ForCausalLM.from_pretrained(
        tiny_model_dir, dtype=torch.float32
    ).eval()


def _register() -> None:
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _row(logprob_dict) -> torch.Tensor:
    row = torch.full((TINY_VOCAB,), -float("inf"))
    row[torch.tensor(list(logprob_dict.keys()))] = torch.tensor(
        [lp.logprob for lp in logprob_dict.values()]
    )
    return row


def _generate(model_dir, prompt, max_tokens, **engine_kwargs):
    """Run ``prompt`` at TP 2 and return (generated ids, raw logits per step)."""
    _register()
    neuron_config = engine_kwargs.pop("neuron_config", {})
    llm = LLM(
        model=model_dir,
        max_num_seqs=1,
        block_size=128,
        tensor_parallel_size=2,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                **neuron_config,
            }
        },
        **engine_kwargs,
    )
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(
                temperature=0.0,
                max_tokens=max_tokens,
                logprobs=TINY_VOCAB,
                detokenize=False,
                ignore_eos=True,
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
    completion = outputs[0].outputs[0]
    token_ids = list(completion.token_ids)
    logits = torch.stack([_row(step) for step in completion.logprobs])
    return token_ids, logits


def _hf_logits(hf_model, prompt, generated) -> torch.Tensor:
    """HF FP32 logits of each generated position, teacher-forced on ``generated``."""
    ids = torch.tensor([prompt + generated[:-1]])
    with torch.no_grad():
        logits = hf_model(ids).logits[0].float()
    return logits[len(prompt) - 1 :]


def _assert_close_to_hf(name, logits, reference):
    assert torch.isfinite(logits).all(), f"{name}: a logit is not finite"
    for step in range(reference.shape[0]):
        scale = reference[step].abs().max()
        err = float((logits[step] - reference[step]).abs().max() / scale)
        print(f"[tiny-moe] {name} step {step}: normalized error vs HF FP32 {err:.5f}")
        assert err <= MAX_NORMALIZED_ERROR, (
            f"{name} step {step}: max normalized logit error {err:.4f} vs HF FP32, "
            f"bound {MAX_NORMALIZED_ERROR}"
        )


@pytest.mark.parametrize("expert_parallel", [True, False], ids=["ep2", "tp2"])
def test_tp2_logits_match_hf(tiny_model_dir, hf_fp32, expert_parallel):
    """TP 2, with and without EP: every generated token's logits match HF FP32."""
    token_ids, logits = _generate(
        tiny_model_dir,
        PROMPT,
        OUTPUT_TOKENS,
        max_model_len=256,
        num_gpu_blocks_override=8,
        enable_expert_parallel=expert_parallel,
        neuron_config={"num_batched_tokens_buckets": [128, 256]},
    )
    assert len(token_ids) == OUTPUT_TOKENS
    assert all(0 <= t < TINY_VOCAB for t in token_ids), token_ids
    assert logits.shape == (OUTPUT_TOKENS, TINY_VOCAB)
    # Greedy sampling on the device picks the argmax of the returned logits.
    assert logits.argmax(dim=-1).tolist() == token_ids
    _assert_close_to_hf(
        "ep2" if expert_parallel else "tp2",
        logits,
        _hf_logits(hf_fp32, PROMPT, token_ids),
    )


# Chunked prefill: the prompt is longer than one prefill chunk, so it takes two
# prefill steps of SEGMENT_TOKENS. kv_segment_size_buckets selects the
# segmented-attention branch of HunYuanAttention.forward_prefill for both
# steps, and the second step attends to the KV cache that the first step
# wrote.
SEGMENT_TOKENS = 512
LONG_PROMPT = [3 + (7 * i) % (TINY_VOCAB - 3) for i in range(900)]
LONG_MAX_MODEL_LEN = 1024


def test_chunked_segmented_prefill(tiny_model_dir, hf_fp32):
    """Two-step segmented prefill and a one-step prefill both match HF FP32."""
    common = dict(
        max_model_len=LONG_MAX_MODEL_LEN,
        num_gpu_blocks_override=32,
        enable_chunked_prefill=True,
        enable_expert_parallel=True,
    )
    segmented_ids, segmented = _generate(
        tiny_model_dir,
        LONG_PROMPT,
        2,
        max_num_batched_tokens=SEGMENT_TOKENS,
        neuron_config={
            "num_batched_tokens_buckets": [SEGMENT_TOKENS],
            "kv_segment_size_buckets": [SEGMENT_TOKENS],
        },
        **common,
    )
    # The same prompt in one prefill step, without KV segments.
    single_ids, single_shot = _generate(
        tiny_model_dir,
        LONG_PROMPT,
        2,
        max_num_batched_tokens=LONG_MAX_MODEL_LEN,
        neuron_config={"num_batched_tokens_buckets": [LONG_MAX_MODEL_LEN]},
        **common,
    )
    _assert_close_to_hf(
        "segmented", segmented, _hf_logits(hf_fp32, LONG_PROMPT, segmented_ids)
    )
    _assert_close_to_hf(
        "single-shot", single_shot, _hf_logits(hf_fp32, LONG_PROMPT, single_ids)
    )


def test_tokenizer_mode_adds_bos(tiny_model_dir, tmp_path):
    """A text prompt gets the BOS token through the tokenizer mode, at TP 2."""
    model_dir = tmp_path / "with_tokenizer"
    shutil.copytree(tiny_model_dir, model_dir)
    bos = write_tiny_tokenizer(model_dir, TINY_VOCAB)

    tokenizer = src_module("tokenizer")
    tokenizer.register_tokenizer_mode()
    _register()
    llm = LLM(
        model=str(model_dir),
        tokenizer_mode=tokenizer.TOKENIZER_MODE,
        max_num_seqs=1,
        max_model_len=256,
        block_size=128,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        num_gpu_blocks_override=8,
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
