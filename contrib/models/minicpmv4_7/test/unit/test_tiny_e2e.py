# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of MiniCPM-V 4.7 (text stack) in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
checkpoint in the layout of the real one: registration, the ``minicpmv4_7``
config class, the hybrid cache of Model Runner V2 (a paged KV cache for the
attention layer and a recurrent state page for each GDN layer, with the
block size that the platform aligns to the state page), weight loading,
prefill, decode of two requests in one batch, on-device greedy sampling and
the raw-logit return. HF ``Qwen3_5MoeForCausalLM`` gives the independent
reference.

The checkpoint of this test routes each token to all 8 experts
(``num_experts_per_tok`` 8). A top-k choice with a near tie can flip under
BF16 rounding and move the logits far more than the rounding itself, so the
test removes that discontinuity. ``test_model_cpu.py`` checks the top-2
routing of the default tiny checkpoint in FP32.

The test runs without and with expert parallelism (``enable_expert_parallel``:
4 experts on each rank).

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). On every vocabulary id, the error of vLLM against FP32 must
be at most 5x the BF16 reference error, the default ``max_linf_ratio`` of
``vllm_neuron.accuracy.testing.assert_close_three_way``. The BF16 reference
error has a floor of 1% of the largest FP32 logit, which is about one BF16 ULP
at the logit scale.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). The engine core
runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP
workers are forked from it, so the registration is in effect where the model
is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/minicpmv4_7/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_package
from minicpmv4_7_test_utils import (
    ARCHITECTURE,
    TINY_TEXT_OVERRIDES,
    TINY_TP,
    load_text_stack_reference,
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
NUM_EXPERTS = TINY_TEXT_OVERRIDES["num_experts"]
MODEL_LEN = 128
MAX_TOKENS = 4
# Two prompts of different lengths, decoded together in one batch.
PROMPT_LENS = (37, 42)

LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


def _prompts() -> list[list[int]]:
    """Return fixed prompts of random token ids."""
    gen = torch.Generator().manual_seed(7)
    return [
        torch.randint(3, VOCAB_SIZE, (length,), generator=gen).tolist()
        for length in PROMPT_LENS
    ]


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
    return make_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_minicpmv4_7_e2e")),
        num_experts_per_tok=NUM_EXPERTS,
    )


@contextlib.contextmanager
def _llm(model_dir: str, enable_expert_parallel: bool):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    package = src_package()
    # The front end reads config.json before it builds the engine.
    package.register_hf_config()
    # Pass the class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, getattr(package, ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        tensor_parallel_size=TINY_TP,
        enable_expert_parallel=enable_expert_parallel,
        max_model_len=MODEL_LEN,
        max_num_batched_tokens=MODEL_LEN,
        max_num_seqs=len(PROMPT_LENS),
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MODEL_LEN],
                "num_seqs_buckets": [len(PROMPT_LENS)],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model, prompt: list[int], tokens: list[int]):
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.parametrize("enable_expert_parallel", [False, True], ids=["tp2", "ep2"])
def test_tp2_logits_match_hf(tiny_checkpoint, enable_expert_parallel):
    """TP 2, batch 2: the vLLM raw logits of every vocabulary id match HF."""
    from vllm import SamplingParams

    prompts = _prompts()
    with _env(_ENV_OVERRIDES):
        with _llm(tiny_checkpoint, enable_expert_parallel) as llm:
            outputs = llm.generate(
                [{"prompt_token_ids": prompt} for prompt in prompts],
                SamplingParams(
                    temperature=0.0,
                    max_tokens=MAX_TOKENS,
                    ignore_eos=True,
                    logprobs=VOCAB_SIZE,
                ),
            )
    assert len(outputs) == len(prompts)

    ref_fp32 = load_text_stack_reference(tiny_checkpoint, torch.float32)
    ref_bf16 = load_text_stack_reference(tiny_checkpoint, torch.bfloat16)
    for index, (prompt, output) in enumerate(zip(prompts, outputs)):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), "vLLM did not return logprobs for each generated token"
        fp32_rows = _hf_teacher_forced_logits(ref_fp32, prompt, tokens)
        bf16_rows = _hf_teacher_forced_logits(ref_bf16, prompt, tokens)
        base_floor = BASE_FLOOR_FRACTION * fp32_rows.abs().max().item()
        for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
            assert sorted(step_logprobs) == list(range(VOCAB_SIZE)), (
                f"Prompt {index}, step {step}: vLLM returned "
                f"{len(step_logprobs)} logits, not all {VOCAB_SIZE}. Check "
                "max_logprobs=-1."
            )
            got = torch.tensor([step_logprobs[i].logprob for i in range(VOCAB_SIZE)])
            fp32 = fp32_rows[step]
            tgt_err = (got - fp32).abs().max().item()
            base_err = max((bf16_rows[step] - fp32).abs().max().item(), base_floor)
            print(
                f"prompt {index} step {step}: token={token} tgt_linf={tgt_err:.5f} "
                f"base_linf={base_err:.5f} ratio={tgt_err / base_err:.2f}"
            )
            assert tgt_err <= LINF_RATIO * base_err, (
                f"Prompt {index}, step {step}: the vLLM logit error {tgt_err:.5f} "
                f"is more than {LINF_RATIO}x the BF16 reference error "
                f"{base_err:.5f}."
            )

            # Greedy token: compare with the FP32 argmax when the margin is
            # larger than the error bound. A smaller margin is a valid tie.
            top2 = torch.topk(fp32, 2)
            margin = (top2.values[0] - top2.values[1]).item()
            if margin > 2 * LINF_RATIO * base_err:
                assert token == top2.indices[0].item(), (
                    f"Prompt {index}, step {step}: vLLM selected token {token}, "
                    f"but the FP32 argmax is {top2.indices[0].item()} (margin "
                    f"{margin:.4f})."
                )
