# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for BailingMoeV3 in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
checkpoint: registration, the hybrid cache layout of Model Runner V2 (a
key-only cache for each MLA layer and a recurrent state page for each KDA
layer, with the attention block sized to hold one state page), weight
loading, the sequence-parallel prefill, decode, on-device greedy sampling and
the raw-logit return. ``test/bailing_moe_v3_reference.py`` gives the
independent reference.

The tiny checkpoint keeps the BailingMoeV3 paths (see
``bailing_moe_v3_test_utils.TINY_OVERRIDES``): KDA and MLA layers, a dense
first layer and MoE layers with a shared expert and group-limited routing.
Its router has small logits and a large expert bias (``stable_routing``), so
that the BF16 runs of vLLM and of the reference select the same experts.

Two batch setups run:

* ``batch1``: one 150-token prompt, which crosses two boundaries between the
  64-token KDA prefill chunks.
* ``batch2``: a 150-token and a 37-token prompt at once. They prefill in two
  steps and decode together, so each decode step reads and writes two state
  pages of each KDA layer.

``test_tp2_logits_match_reference`` runs each setup twice: once with the NKI
simulator on (``NKI_SIMULATOR=1``, the device code path of the state page
access) and once with the torch paths (``NKI_SIMULATOR=0``).

Accuracy rule: the test feeds the vLLM tokens back into the reference in FP32
and in BF16 (teacher forcing). On every vocabulary id, the error of vLLM
against FP32 must be at most 5x the BF16 reference error, the default
``max_linf_ratio`` of ``vllm_neuron.accuracy.testing.assert_close_three_way``.
The BF16 reference error has a floor of 1% of the largest FP32 logit, which is
about one BF16 ULP at the logit scale. Where the FP32 top-2 margin is larger
than the error bound, the greedy token must be the FP32 argmax.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). The engine core
runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP
workers are forked from it, so the registration is in effect where the model
is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/bailing_moe_v3/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_package
from bailing_moe_v3_reference import BailingMoeV3Reference
from bailing_moe_v3_test_utils import (
    ARCHITECTURE,
    TINY_OVERRIDES,
    TINY_TP,
    make_tiny_checkpoint,
    reference_teacher_forced_logits,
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
MAX_TOKENS = 6
MAX_MODEL_LEN = 256
# A small block pool: the NKI simulator copies a whole cache tensor for each
# state page access.
NUM_BLOCKS = 32
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

_SETUPS = {"batch1": (150,), "batch2": (150, 37)}


def _prompt(num_tokens: int) -> list[int]:
    """Return a fixed prompt of random token ids."""
    gen = torch.Generator().manual_seed(num_tokens)
    return torch.randint(4, VOCAB_SIZE, (num_tokens,), generator=gen).tolist()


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
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_bailing_e2e")))


@contextlib.contextmanager
def _llm(model_dir: str, batch_size: int):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # Pass the class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        trust_remote_code=True,
        dtype="bfloat16",
        max_num_seqs=batch_size,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        tensor_parallel_size=TINY_TP,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=NUM_BLOCKS,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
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
        BailingMoeV3Reference(tiny_checkpoint, torch.float32),
        BailingMoeV3Reference(tiny_checkpoint, torch.bfloat16),
    )


@pytest.mark.parametrize("setup", list(_SETUPS))
@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
def test_tp2_logits_match_reference(tiny_checkpoint, references, nki_simulator, setup):
    """TP 2: the vLLM raw logits of every vocabulary id match the reference."""
    from vllm import SamplingParams

    prompts = [_prompt(n) for n in _SETUPS[setup]]
    with _env({**_ENV_OVERRIDES, "NKI_SIMULATOR": nki_simulator}):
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

        fp32 = reference_teacher_forced_logits(ref32, prompt, tokens)
        bf16 = reference_teacher_forced_logits(ref16, prompt, tokens)
        base_floor = BASE_FLOOR_FRACTION * fp32.abs().max().item()
        for step, (token, step_logprobs) in enumerate(
            zip(tokens, completion.logprobs, strict=True)
        ):
            assert sorted(step_logprobs) == list(range(VOCAB_SIZE)), (
                f"Step {step}: vLLM returned {len(step_logprobs)} logits, not all "
                f"{VOCAB_SIZE}."
            )
            got = torch.tensor(
                [step_logprobs[i].logprob for i in range(VOCAB_SIZE)],
                dtype=torch.float32,
            )
            base_err = max((bf16[step] - fp32[step]).abs().max().item(), base_floor)
            err = (got - fp32[step]).abs().max().item()
            assert err <= LINF_RATIO * base_err, (
                f"Step {step}: the max logit error against FP32 is {err:.4f}, "
                f"more than {LINF_RATIO}x the BF16 reference error "
                f"{base_err:.4f}."
            )
            top2 = fp32[step].topk(2).values
            if (top2[0] - top2[1]).item() > 2 * LINF_RATIO * base_err:
                assert token == int(fp32[step].argmax()), (
                    f"Step {step}: vLLM picked token {token}, the FP32 "
                    f"reference picks {int(fp32[step].argmax())}."
                )
