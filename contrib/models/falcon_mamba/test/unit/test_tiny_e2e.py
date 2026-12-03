# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for FalconMamba in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
BF16 checkpoint (see ``falcon_mamba_test_utils.make_tiny_checkpoint``):
registration, the factory checks, the state layout in the paged cache,
prefill, decode, on-device greedy sampling and the raw-logit return. The HF
``FalconMambaForCausalLM``, loaded from the same checkpoint, gives the
independent reference: one prefill of the prompt, then one cached decode
step for each generated token, as the golden generator of
``vllm_neuron.accuracy`` computes it.

Three prompt setups run:

* ``batch1``: one 37-token prompt. The prompt prefills in one step.
* ``batch2``: two prompts of 37 and 61 tokens at ``max_num_seqs`` 2. Each
  prompt prefills in its own step, and the decode steps run both requests in
  one batch, so each mixer reads and writes the state of two requests in one
  step.
* ``chunked``: ``max_num_batched_tokens`` 64 and a 150-token prompt. The
  prompt prefills in three steps, and each later step continues from the SSM
  and conv state that the step before wrote to the cache. The integration
  test does not run this path.

``batch2`` runs three times. With ``enforce_eager=True`` (Neuron Model
Runner V1), it runs once with the linear scan NKI kernel in the simulator
(``NKI_SIMULATOR=1``, the device code path) and once with the torch loop
(``NKI_SIMULATOR=0``). ``batch2-compiled`` runs without ``enforce_eager``, so
the engine uses Neuron Model Runner V2 and compiles the model graphs, as the
integration test does on device. The other setups run eagerly on V1.

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). On every vocabulary id, the error of vLLM against FP32 must
be at most 5x the BF16 reference error, the default ``max_linf_ratio`` of
``vllm_neuron.accuracy.testing.assert_close_three_way``, and the distance of
vLLM to BF16 must be at most the BF16 reference error. The BF16 reference
error has a floor of 1% of the largest FP32 logit, which is about one BF16 ULP
at the logit scale. Where the FP32 top-2 margin is larger than the error
bound, the greedy token must be the FP32 argmax.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). vLLM registers
``FalconMambaForCausalLM`` itself, and this registration replaces that entry.
The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the registration is in effect where
the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/falcon_mamba/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_package
from falcon_mamba_test_utils import (
    ARCHITECTURE,
    BLOCK_SIZE,
    TINY_OVERRIDES,
    TINY_TP,
    hf_teacher_forced_logits,
    load_reference_model,
    make_tiny_checkpoint,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the V1 engine core subprocess hangs in
#   CPU mode. In-process mode prevents this. TP workers still start safely.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker and the NKI
#   simulator need a concrete platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

VOCAB_SIZE = TINY_OVERRIDES["vocab_size"]
MAX_TOKENS = 8
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

# name: (model length, prefill step, prompt lengths, NKI_SIMULATOR, eager).
_SETUPS = {
    "batch1": (128, 128, (37,), "0", True),
    "batch2-torch": (128, 128, (37, 61), "0", True),
    "batch2-nki": (128, 128, (37, 61), "1", True),
    "batch2-compiled": (128, 128, (37, 61), "0", False),
    "chunked": (256, 64, (150,), "0", True),
}


def _prompt(num_tokens: int) -> list[int]:
    """Return a fixed prompt of random token ids (not the special token 0)."""
    gen = torch.Generator().manual_seed(num_tokens)
    return torch.randint(1, VOCAB_SIZE, (num_tokens,), generator=gen).tolist()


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
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_falcon_mamba_e2e")))


@pytest.fixture(scope="module")
def references(tiny_checkpoint):
    return (
        load_reference_model(tiny_checkpoint, torch.float32),
        load_reference_model(tiny_checkpoint, torch.bfloat16),
    )


@contextlib.contextmanager
def _llm(
    model_dir: str, max_model_len: int, prefill_step: int, batch: int, eager: bool
):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM registers FalconMambaForCausalLM itself, so the contrib class must
    # replace it in the registry before the engine resolves the architecture.
    # Pass the class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=batch,
        max_model_len=max_model_len,
        max_num_batched_tokens=prefill_step,
        enable_chunked_prefill=prefill_step < max_model_len,
        block_size=BLOCK_SIZE,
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
                "num_batched_tokens_buckets": [prefill_step],
                "num_seqs_buckets": [batch],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


@pytest.mark.parametrize("setup", list(_SETUPS))
def test_tp2_logits_match_hf(tiny_checkpoint, references, setup):
    """TP 2: the vLLM raw logits of every vocabulary id match the HF reference."""
    from vllm import SamplingParams

    max_model_len, prefill_step, prompt_lens, nki_simulator, eager = _SETUPS[setup]
    prompts = [_prompt(n) for n in prompt_lens]
    with _env({**_ENV_OVERRIDES, "NKI_SIMULATOR": nki_simulator}):
        with _llm(
            tiny_checkpoint, max_model_len, prefill_step, len(prompts), eager
        ) as llm:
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

    ref_fp32, ref_bf16 = references
    for prompt, output in zip(prompts, outputs):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), "vLLM did not return logprobs for each generated token"
        fp32_logits = hf_teacher_forced_logits(ref_fp32, prompt, tokens)
        bf16_logits = hf_teacher_forced_logits(ref_bf16, prompt, tokens)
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
            to_bf16 = (got - bf16).abs().max().item()
            print(
                f"{setup} prompt_len={len(prompt)} step {step}: token={token} "
                f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f} "
                f"ratio={tgt_err / base_err:.2f} to_bf16_linf={to_bf16:.5f}"
            )
            assert tgt_err <= LINF_RATIO * base_err, (
                f"Step {step} of the {len(prompt)}-token prompt: the vLLM logit "
                f"error {tgt_err:.5f} is more than {LINF_RATIO}x the BF16 "
                f"reference error {base_err:.5f}."
            )
            # The model rounds where the HF BF16 model rounds, so its logits
            # are at least as close to the HF BF16 logits as those are to the
            # FP32 logits.
            assert to_bf16 <= base_err, (
                f"Step {step} of the {len(prompt)}-token prompt: the vLLM logits "
                f"are {to_bf16:.5f} from the HF BF16 logits, more than the BF16 "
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
