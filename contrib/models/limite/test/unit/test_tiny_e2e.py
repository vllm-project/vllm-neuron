# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end tests for Limite in CPU mode.

The tests run the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
checkpoint: registration, the factory checks, model build, weight loading,
prefill, decode, on-device greedy sampling and the raw-logit return. The
modeling code of the checkpoint (``modeling_limite.py``) gives the
independent reference.

The tiny checkpoint (``limite_test_utils.TINY_OVERRIDES``) keeps the
Limite-specific paths: local layers with a 64-token window and interleaved
partial RoPE, a global NoPE layer, value embeddings, XSA, the output gate,
both MUDD mixes, the residual scales, the tied LM head and the sigmoid soft
cap. It has 4 query heads and 2 KV heads, so each rank holds 1 KV head, as in
the integration test. The prompt has 150 tokens, so the window removes keys in
prefill and in every decode step.

- ``test_tp2_logits_match_hf``: the prompt prefills in one step (a 256-token
  model length and a 256-token prefill step, segmented prefill off).
- ``test_tp2_segmented_prefill_logits_match_hf``: a 700-token prompt
  prefills in two chunks of up to 512 tokens with segmented prefill
  (``kv_segment_size_buckets`` [512]), so the second chunk reads the first
  from the paged KV cache.

Each test runs twice: once through the NKI kernels in the simulator
(``NKI_SIMULATOR=1``, the device code path) and once through the torch
fallbacks (``NKI_SIMULATOR=0``).

Accuracy rule: the test feeds the vLLM tokens back into the HF code in FP32
and in BF16 (teacher forcing). On every vocabulary id, the error of vLLM
against FP32 must be at most 5x the BF16 reference error, the default
``max_linf_ratio`` of ``vllm_neuron.accuracy.testing.assert_close_three_way``.
The BF16 reference error has a floor of 1% of the largest FP32 logit, which is
about one BF16 ULP at the logit scale.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). The engine core runs
in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are
forked from it, so the registration is in effect where the model is built.

The tests download the config and the modeling code of the pinned checkpoint
revision (about 70 kB, no weights), or read them from
``LIMITE_CHECKPOINT_PATH``.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/limite/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_package
from limite_test_utils import (
    ARCHITECTURE,
    TINY_OVERRIDES,
    TINY_TP,
    load_hf_reference,
    make_tiny_checkpoint,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the V1 engine core subprocess hangs in
#   CPU mode. In-process mode prevents this. TP workers still start safely.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

VOCAB_SIZE = TINY_OVERRIDES["vocab_size"]
WINDOW = TINY_OVERRIDES["sliding_window"]
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

# Single-step prefill: a 150-token prompt in a 256-token prefill step.
SHORT_PROMPT_TOKENS = 150
SHORT_MAX_MODEL_LEN = 256
# Segmented prefill: a 700-token prompt in chunks of 512 tokens.
LONG_PROMPT_TOKENS = 700
LONG_MAX_MODEL_LEN = 1024
SEGMENT_TOKENS = 512


def _prompt(num_tokens: int) -> list[int]:
    """Return fixed token ids in [3, VOCAB_SIZE), with no special tokens."""
    return [3 + (i * 37) % (VOCAB_SIZE - 3) for i in range(num_tokens)]


@contextlib.contextmanager
def _env(overrides: dict[str, str]):
    old = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_limite_e2e")))


@contextlib.contextmanager
def _llm(model_dir: str, max_model_len: int, prefill_tokens: int, segments=None):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # Pass the class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    neuron_config = {
        "num_batched_tokens_buckets": [prefill_tokens],
        "num_seqs_buckets": [1],
        "on_device_sampling_config": {"all_greedy": True},
    }
    if segments:
        neuron_config["kv_segment_size_buckets"] = segments
    llm = LLM(
        model=model_dir,
        trust_remote_code=True,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=max_model_len,
        max_num_batched_tokens=prefill_tokens,
        block_size=32,
        tensor_parallel_size=TINY_TP,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={"neuron_config": neuron_config},
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model_dir: str, prompt, tokens: list[int], dtype):
    model = load_hf_reference(model_dir, dtype)
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


def _generate_and_check(model_dir: str, prompt: list[int], **llm_kwargs) -> None:
    from vllm import SamplingParams

    with _llm(model_dir, **llm_kwargs) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=VOCAB_SIZE,
            ),
        )
    assert len(outputs) == 1
    completion = outputs[0].outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"

    ref_fp32 = _hf_teacher_forced_logits(model_dir, prompt, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(model_dir, prompt, tokens, torch.bfloat16)

    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        assert sorted(step_logprobs) == list(range(VOCAB_SIZE)), (
            f"Step {step}: vLLM returned {len(step_logprobs)} logits, not all "
            f"{VOCAB_SIZE}. Check max_logprobs=-1."
        )
        got = torch.tensor([step_logprobs[i].logprob for i in range(VOCAB_SIZE)])
        fp32 = ref_fp32[step]
        bf16 = ref_bf16[step]
        tgt_err = (got - fp32).abs().max().item()
        base_err = max((bf16 - fp32).abs().max().item(), base_floor)
        print(
            f"step {step}: token={token} tgt_linf={tgt_err:.5f} "
            f"base_linf={base_err:.5f} ratio={tgt_err / base_err:.2f}"
        )
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
        )

        # Greedy token: compare with the FP32 argmax when the margin is
        # larger than the error bound. A smaller margin is a valid tie.
        top2 = torch.topk(fp32, 2)
        margin = (top2.values[0] - top2.values[1]).item()
        if margin > 2 * LINF_RATIO * base_err:
            assert token == top2.indices[0].item(), (
                f"Step {step}: vLLM selected token {token}, but the FP32 "
                f"argmax is {top2.indices[0].item()} (margin {margin:.4f})."
            )


@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
def test_tp2_logits_match_hf(tiny_checkpoint, nki_simulator):
    """TP 2, single-step prefill: every raw logit matches the HF reference."""
    prompt = _prompt(SHORT_PROMPT_TOKENS)
    assert len(prompt) > WINDOW + 1
    with _env({**_ENV_OVERRIDES, "NKI_SIMULATOR": nki_simulator}):
        _generate_and_check(
            tiny_checkpoint,
            prompt,
            max_model_len=SHORT_MAX_MODEL_LEN,
            prefill_tokens=SHORT_MAX_MODEL_LEN,
        )


@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
def test_tp2_segmented_prefill_logits_match_hf(tiny_checkpoint, nki_simulator):
    """TP 2, two prefill chunks with segmented prefill: logits match HF."""
    prompt = _prompt(LONG_PROMPT_TOKENS)
    assert SEGMENT_TOKENS < len(prompt) <= 2 * SEGMENT_TOKENS
    with _env({**_ENV_OVERRIDES, "NKI_SIMULATOR": nki_simulator}):
        _generate_and_check(
            tiny_checkpoint,
            prompt,
            max_model_len=LONG_MAX_MODEL_LEN,
            prefill_tokens=SEGMENT_TOKENS,
            segments=[SEGMENT_TOKENS],
        )
