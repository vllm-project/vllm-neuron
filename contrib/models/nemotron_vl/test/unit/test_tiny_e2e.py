# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for the Llama-3.1-Nemotron-Nano-VL contrib model in CPU mode.

The test runs the full vLLM pipeline on CPU with a random-weight tiny
checkpoint that has the layout of the real one (``config.json`` with
remote-code ``auto_map`` entries and a ``vision_config``; ``language_model.``,
``vision_model.`` and ``mlp1.`` tensors in one ``model.safetensors``): config
parsing without remote code, model resolution, the weight load, prefill,
decode and sampling, at TP 2. The tiny decoder has 8 query heads and 2 KV
heads, so TP 2 gives 4 query heads and 1 KV head per rank, the per-rank
layout of the real model at TP 8, and llama3 RoPE scaling.

Two setups run:

- ``batch1-eager``: one prompt, ``enforce_eager=True`` (Neuron Model Runner
  V1, no graph compile).
- ``batch2-compiled``: two prompts in one batch without ``enforce_eager``, so
  the engine uses Neuron Model Runner V2 and compiles the model graphs, as the
  integration test does on device.

The reference is the transformers ``LlamaForCausalLM`` loaded with the
``language_model.`` tensors (``load_text_reference_model``, the same loader as
the golden reference of the integration test).

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). On every vocabulary id, the error of vLLM against FP32 must
be at most 5x the BF16 reference error. The BF16 reference error has a floor
of 1% of the largest FP32 logit, about one BF16 ULP at the logit scale.

The test registers the config class and the factory in this process before it
builds the engine. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are forked from it,
so the registration is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/nemotron_vl/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os
import sys

import pytest
import torch

from nemotron_vl_test_utils import (
    TINY_TEXT_CONFIG,
    TINY_TP,
    load_text_reference_model,
    make_tiny_checkpoint,
    register_in_process,
)

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the engine core runs in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

VOCAB_SIZE = TINY_TEXT_CONFIG["vocab_size"]
MAX_MODEL_LEN = 256
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

# name: (prompt lengths, enforce_eager).
_SETUPS = {
    "batch1-eager": ((37,), True),
    "batch2-compiled": ((37, 61), False),
}


def _prompt(num_tokens: int) -> list[int]:
    """Return a fixed prompt of random token ids (no special token)."""
    gen = torch.Generator().manual_seed(num_tokens)
    return torch.randint(3, VOCAB_SIZE, (num_tokens,), generator=gen).tolist()


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the env vars for the tiny E2E test. Restore them at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_nemotron_vl")))


@pytest.fixture(scope="module")
def references(tiny_checkpoint):
    """The FP32 and BF16 HF references of the tiny checkpoint."""
    return (
        load_text_reference_model(tiny_checkpoint, torch.float32),
        load_text_reference_model(tiny_checkpoint, torch.bfloat16),
    )


@contextlib.contextmanager
def _llm(model_dir: str, batch: int, eager: bool):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM

    register_in_process()
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=batch,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        block_size=128,
        tensor_parallel_size=TINY_TP,
        enforce_eager=eager,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [128, MAX_MODEL_LEN],
                "num_seqs_buckets": [batch],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _teacher_forced_logits(model, prompt: list[int], tokens: list[int]):
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.parametrize("setup", list(_SETUPS))
def test_tp2_logits_match_hf(tiny_checkpoint, references, setup):
    """TP 2: the vLLM raw logits of every vocabulary id match the HF reference."""
    from vllm import SamplingParams

    prompt_lens, eager = _SETUPS[setup]
    prompts = [_prompt(n) for n in prompt_lens]
    with _llm(tiny_checkpoint, len(prompts), eager) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=VOCAB_SIZE,
            ),
        )
    assert [m for m in sys.modules if m.startswith("transformers_modules")] == []
    assert len(outputs) == len(prompts)

    ref_fp32, ref_bf16 = references
    for prompt, output in zip(prompts, outputs):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), "vLLM did not return logprobs for each generated token"
        fp32_logits = _teacher_forced_logits(ref_fp32, prompt, tokens)
        bf16_logits = _teacher_forced_logits(ref_bf16, prompt, tokens)
        base_floor = BASE_FLOOR_FRACTION * fp32_logits.abs().max().item()
        for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
            assert sorted(step_logprobs) == list(range(VOCAB_SIZE)), (
                f"Step {step}: vLLM returned {len(step_logprobs)} logits, not "
                f"all {VOCAB_SIZE}. Check max_logprobs=-1."
            )
            got = torch.tensor([step_logprobs[i].logprob for i in range(VOCAB_SIZE)])
            fp32 = fp32_logits[step]
            bf16 = bf16_logits[step]
            tgt_err = (got - fp32).abs().max().item()
            base_err = max((bf16 - fp32).abs().max().item(), base_floor)
            print(
                f"{setup} prompt_len={len(prompt)} step {step}: token={token} "
                f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f} "
                f"ratio={tgt_err / base_err:.2f}"
            )
            assert tgt_err <= LINF_RATIO * base_err, (
                f"Step {step} of the {len(prompt)}-token prompt: the vLLM logit "
                f"error {tgt_err:.5f} is more than {LINF_RATIO}x the BF16 "
                f"reference error {base_err:.5f}."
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
