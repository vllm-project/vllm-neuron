# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for MiniCPM in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
checkpoint in the ``.bin`` format: the remote config code, registration,
model build, weight loading through ``src/bin_checkpoint.py``, prefill,
decode, on-device greedy sampling and the raw-logit return. The torch
reference of ``test/minicpm_reference.py`` on the same weights gives the
independent reference (``test_components.py`` checks it against the remote
modeling code).

The tiny checkpoint keeps the MiniCPM-specific settings of MiniCPM-2B (see
``minicpm_test_utils.TINY_OVERRIDES``): head_dim 64, MHA, the three scale
factors and a tied LM head. Its vocabulary (515) does not divide by 2, so the
embedding and the LM head carry one padding row, and the test checks that
vLLM returns logits for exactly the 515 real ids.

Two prompts of 37 and 21 tokens run in one batch (``max_num_seqs`` 2), so
each prefill is padded to the 128-token bucket (padding slots -1) and decode
runs at batch 2. The engine has a 128-token model length and a 128-token
prefill step, so a prompt prefills in one step.

``test_tp2_logits_match_reference`` runs twice: once through the NKI kernels
in the simulator (``NKI_SIMULATOR=1``, the device code path) and once through
the torch fallbacks (``NKI_SIMULATOR=0``).

Accuracy rule: the test feeds the vLLM tokens back into the reference in FP32
and in BF16 (teacher forcing). On every vocabulary id, the error of vLLM
against FP32 must be at most 5x the BF16 reference error. The BF16 reference
error has a floor of 1% of the largest FP32 logit, which is about one BF16 ULP
at the logit scale.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). vLLM has its own
``MiniCPMForCausalLM`` class, and this registration replaces that entry. The
engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and
the TP workers are forked from it, so the registration is in effect where the
model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/minicpm/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

import minicpm_reference as ref
from _local_src import src_package
from minicpm_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    TINY_OVERRIDES,
    make_tiny_checkpoint,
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
PROMPTS = [[1, *range(3, 39)], [1, *range(100, 120)]]
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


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
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_minicpm_e2e")))


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM has its own MiniCPMForCausalLM, so the contrib class must replace
    # it in the registry before the engine resolves the architecture. Pass the
    # class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        trust_remote_code=True,
        dtype="bfloat16",
        max_num_seqs=len(PROMPTS),
        max_model_len=128,
        max_num_batched_tokens=128,
        block_size=32,
        tensor_parallel_size=DEVICE_TP,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [128],
                "num_seqs_buckets": [len(PROMPTS)],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _teacher_forced_logits(model, prompt: list[int], tokens: list[int]):
    ids = torch.tensor([prompt + tokens], dtype=torch.long)
    logits = model(ids, use_cache=False).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
def test_tp2_logits_match_reference(tiny_checkpoint, nki_simulator):
    """TP 2: the vLLM raw logits of every vocabulary id match the reference."""
    from vllm import SamplingParams

    with _env({**_ENV_OVERRIDES, "NKI_SIMULATOR": nki_simulator}):
        with _llm(tiny_checkpoint) as llm:
            outputs = llm.generate(
                [{"prompt_token_ids": p} for p in PROMPTS],
                SamplingParams(
                    temperature=0.0,
                    max_tokens=MAX_TOKENS,
                    ignore_eos=True,
                    logprobs=VOCAB_SIZE,
                ),
            )
    assert len(outputs) == len(PROMPTS)

    ref_fp32 = ref.load_minicpm_reference(tiny_checkpoint, torch.float32)
    ref_bf16 = ref.load_minicpm_reference(tiny_checkpoint, torch.bfloat16)
    for prompt, output in zip(PROMPTS, outputs):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), "vLLM did not return logprobs for each generated token"

        fp32_rows = _teacher_forced_logits(ref_fp32, prompt, tokens)
        bf16_rows = _teacher_forced_logits(ref_bf16, prompt, tokens)
        base_floor = BASE_FLOOR_FRACTION * fp32_rows.abs().max().item()
        for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
            assert sorted(step_logprobs) == list(range(VOCAB_SIZE)), (
                f"Step {step}: vLLM returned {len(step_logprobs)} logits, not the "
                f"{VOCAB_SIZE} real ids. Check max_logprobs=-1 and the vocab padding."
            )
            got = torch.tensor([step_logprobs[i].logprob for i in range(VOCAB_SIZE)])
            fp32 = fp32_rows[step]
            bf16 = bf16_rows[step]
            tgt_err = (got - fp32).abs().max().item()
            base_err = max((bf16 - fp32).abs().max().item(), base_floor)
            print(
                f"prompt len {len(prompt)} step {step}: token={token} "
                f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f} "
                f"ratio={tgt_err / base_err:.2f}"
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
