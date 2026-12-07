# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for the Phi-4-multimodal text decoder in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
checkpoint: registration, model build, weight loading, prefill, decode,
on-device greedy sampling and the raw-logit return. The reference is the
loader of the integration test, ``phi4mm_test_utils.load_reference_model``
(transformers ``Phi3ForCausalLM`` with the base weights), so the test also
checks that loader.

The tiny checkpoint (``phi4mm_test_utils.make_tiny_checkpoint``) has the key
layout of the real one: the base weight of each projection under
``base_layer``, vision and speech LoRA tensors that must not be read, and an
encoder tensor. It keeps head_dim 128, 96 rotary dims, LongRoPE factors that
differ from 1 with an attention factor, the tied LM head, and at TP 2 two Q
heads and one KV head on each rank. Its ``config.json`` has ``model_type``
``phi3`` (the real checkpoint needs remote configuration code) and names the
``Phi4MMForCausalLM`` architecture.

Two cases:
  * ``short_factors``: ``original_max_position_embeddings`` 128 and a
    128-token engine. The engine and transformers both use the short factors.
  * ``long_factors``: ``original_max_position_embeddings`` 64, a 128-token
    engine and a 70-token prompt. The engine uses the long factors because
    ``max_model_len`` is above 64, and transformers uses them because the
    sequence is longer than 64.

The engine has a 128-token model length and a 128-token prefill step, so the
prompt prefills in one step and segmented prefill stays off. Each case runs
twice: once through the NKI kernels in the simulator (``NKI_SIMULATOR=1``,
the device code path) and once through the torch fallbacks
(``NKI_SIMULATOR=0``).

Accuracy check: the test feeds the vLLM tokens back into the reference in FP32
and in BF16 (teacher forcing). On every vocabulary id, the error of vLLM
against FP32 must be at most 5x the BF16 reference error, the default
``max_linf_ratio`` of ``vllm_neuron.accuracy.testing.assert_close_three_way``.
The BF16 reference error has a floor of 1% of the largest FP32 logit, which is
about one BF16 ULP at the logit scale.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). vLLM ships its own
``Phi4MMForCausalLM``, and this registration replaces that entry. The engine
core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP
workers are forked from it, so the registration is in effect where the model
is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/phi4mm/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_package
from phi4mm_test_utils import (
    ARCHITECTURE,
    TINY_OVERRIDES,
    TINY_TP,
    load_reference_model,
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
MAX_MODEL_LEN = 128
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

# case id: (original_max_position_embeddings, prompt token ids)
CASES = {
    "short_factors": (128, list(range(3, 40))),
    "long_factors": (64, [(7 * i) % 500 + 3 for i in range(70)]),
}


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
def tiny_checkpoints(tmp_path_factory) -> dict[str, str]:
    return {
        case: make_tiny_checkpoint(
            str(tmp_path_factory.mktemp(f"tiny_phi4mm_{case}")),
            original_max_position_embeddings=original_max,
        )
        for case, (original_max, _) in CASES.items()
    }


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM ships Phi4MMForCausalLM, so the contrib class must replace it in
    # the registry before the engine resolves the architecture. Pass the class
    # object: vLLM inspects a "module:Class" string in a fresh interpreter,
    # which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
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
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _reference_teacher_forced_logits(
    model_dir: str, prompt: list[int], tokens: list[int], dtype
) -> torch.Tensor:
    model = load_reference_model(model_dir, dtype)
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
def test_tp2_logits_match_reference(tiny_checkpoints, case: str, nki_simulator: str):
    """TP 2: the vLLM raw logits of every vocabulary id match the reference."""
    from vllm import SamplingParams

    model_dir = tiny_checkpoints[case]
    _, prompt = CASES[case]
    with _env({**_ENV_OVERRIDES, "NKI_SIMULATOR": nki_simulator}):
        with _llm(model_dir) as llm:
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

    ref_fp32 = _reference_teacher_forced_logits(
        model_dir, prompt, tokens, torch.float32
    )
    ref_bf16 = _reference_teacher_forced_logits(
        model_dir, prompt, tokens, torch.bfloat16
    )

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
            f"{case} step {step}: token={token} tgt_linf={tgt_err:.5f} "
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
