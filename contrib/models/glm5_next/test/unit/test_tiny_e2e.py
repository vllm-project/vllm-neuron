# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for GLM-5.3-Flash in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 with the random-weight
tiny FP8 checkpoint of ``glm5_next_test_utils``: registration, the hybrid
cache layout of Model Runner V2 (a key-only latent cache for the MLA layer
and a recurrent state page for each KDA layer, with the attention block
sized to hold one state page), weight loading with the FP8 dequantization,
prefill, decode, on-device greedy sampling and the raw-logit return.
``glm5_next_test_utils.load_text_reference`` gives the HF reference.

The tiny checkpoint keeps the GLM-5.3-Flash paths (see
``glm5_next_test_utils.TINY_TEXT_OVERRIDES``): KDA layers 0, 1 and 3, MLA
layer 2 with the indexer weights, a dense MLP in layer 0 and MoE layers with
a shared expert, and mHC with 4 streams.

Two batch setups run:

* ``batch1``: one 70-token prompt (two KDA chunks in the prefill).
* ``batch2``: a 70-token and a 23-token prompt at once. They prefill in two
  steps and decode together, so each decode step reads and writes two state
  pages.

Accuracy rule: the test feeds the vLLM tokens back into the reference in FP32
and in BF16 (teacher forcing). On every vocabulary id, the error of vLLM
against FP32 must be at most 5x the BF16 reference error, the default
``max_linf_ratio`` of ``vllm_neuron.accuracy.testing.assert_close_three_way``.
The BF16 reference error has a floor of 1% of the largest FP32 logit, which is
about one BF16 ULP at the logit scale.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). The engine core
runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP
workers are forked from it, so the registration is in effect where the model
is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/glm5_next/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_package
from glm5_next_test_utils import (
    ARCHITECTURE,
    TINY_MAX_MODEL_LEN,
    TINY_TEXT_OVERRIDES,
    TINY_TP,
    load_text_reference,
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

VOCAB_SIZE = TINY_TEXT_OVERRIDES["vocab_size"]
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

_SETUPS = {"batch1": (70,), "batch2": (70, 23)}


def _prompt(num_tokens: int) -> list[int]:
    """Return a fixed prompt of random token ids (not the special ids 0 and 1)."""
    gen = torch.Generator().manual_seed(num_tokens)
    return torch.randint(2, VOCAB_SIZE, (num_tokens,), generator=gen).tolist()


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
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_glm5_next_e2e")))


@contextlib.contextmanager
def _llm(model_dir: str, batch_size: int):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # Pass the class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=batch_size,
        max_model_len=TINY_MAX_MODEL_LEN,
        max_num_batched_tokens=TINY_MAX_MODEL_LEN,
        tensor_parallel_size=TINY_TP,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=32,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        # The model dequantizes the FP8 blocks itself.
        hf_overrides={"quantization_config": None},
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [TINY_MAX_MODEL_LEN],
                "num_seqs_buckets": [batch_size],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


@pytest.fixture(scope="module")
def references(tiny_checkpoint):
    return (
        load_text_reference(tiny_checkpoint, torch.float32),
        load_text_reference(tiny_checkpoint, torch.bfloat16),
    )


def _teacher_forced(ref, prompt: list[int], tokens: list[int]) -> torch.Tensor:
    with torch.no_grad():
        logits = ref(torch.tensor([prompt + tokens]), use_cache=False).logits
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[0, start : start + len(tokens)].float()


@pytest.mark.parametrize("setup", list(_SETUPS))
def test_tp2_logits_match_reference(tiny_checkpoint, references, setup):
    """TP 2: the vLLM raw logits of every vocabulary id match the reference."""
    from vllm import SamplingParams

    prompts = [_prompt(n) for n in _SETUPS[setup]]
    with _env(_ENV_OVERRIDES):
        with _llm(tiny_checkpoint, len(prompts)) as llm:
            outputs = llm.generate(
                [{"prompt_token_ids": p} for p in prompts],
                SamplingParams(
                    temperature=0.0,
                    max_tokens=MAX_TOKENS,
                    ignore_eos=True,
                    logprobs=VOCAB_SIZE,
                ),
            )
    assert len(outputs) == len(prompts)
    ref32, ref16 = references
    for prompt, output in zip(prompts, outputs, strict=True):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), "vLLM did not return logprobs for each generated token"

        fp32 = _teacher_forced(ref32, prompt, tokens)
        bf16 = _teacher_forced(ref16, prompt, tokens)
        base_floor = BASE_FLOOR_FRACTION * fp32.abs().max().item()
        for step, (token, step_logprobs) in enumerate(
            zip(tokens, completion.logprobs, strict=True)
        ):
            assert sorted(step_logprobs) == list(range(VOCAB_SIZE)), (
                f"Step {step}: vLLM returned {len(step_logprobs)} logits, not all "
                f"{VOCAB_SIZE}. Check max_logprobs=-1."
            )
            got = torch.tensor([step_logprobs[i].logprob for i in range(VOCAB_SIZE)])
            tgt_err = (got - fp32[step]).abs().max().item()
            base_err = max((bf16[step] - fp32[step]).abs().max().item(), base_floor)
            print(
                f"prompt {len(prompt)} step {step}: token={token} "
                f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f} "
                f"ratio={tgt_err / base_err:.2f}"
            )
            assert tgt_err <= LINF_RATIO * base_err, (
                f"Prompt of {len(prompt)} tokens, step {step}: the vLLM logit "
                f"error {tgt_err:.5f} is more than {LINF_RATIO}x the BF16 "
                f"reference error {base_err:.5f}."
            )

            # Greedy token: compare with the FP32 argmax when the margin is
            # larger than the error bound. A smaller margin is a valid tie.
            top2 = torch.topk(fp32[step], 2)
            margin = (top2.values[0] - top2.values[1]).item()
            if margin > 2 * LINF_RATIO * base_err:
                assert token == top2.indices[0].item(), (
                    f"Step {step}: vLLM selected token {token}, but the FP32 "
                    f"argmax is {top2.indices[0].item()} (margin {margin:.4f})."
                )
