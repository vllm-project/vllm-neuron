# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for PLaMo-2 in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 and LNC 1 with a
random-weight tiny checkpoint: registration, the hybrid cache layout of Model
Runner V2 (a K/V cache for each attention layer and a recurrent state page for
each Mamba layer, with the attention block sized to hold one state page),
weight loading, prefill, decode, on-device greedy sampling and the raw-logit
return.
``test/plamo2_reference.py`` gives the independent reference.

The tiny checkpoint keeps the PLaMo-2 paths (see
``plamo2_test_utils.TINY_CONFIG``): Mamba layers 0 and 2 and attention layers
1 and 3, 128-wide heads, one KV head that each rank replicates, a 64-wide SSM
state, a 4-tap conv, the offset norms and tied embeddings.

Two batch setups run:

* ``batch1``: one 37-token prompt.
* ``batch2``: a 37-token and a 20-token prompt at once. They prefill in two
  steps and decode together, so each decode step reads and writes two state
  pages.

``test_tp2_logits_match_reference`` runs each setup twice: once through the
NKI kernels in the simulator (``NKI_SIMULATOR=1``, the device code path of
the attention, projection and MLP kernels) and once through the torch
fallbacks (``NKI_SIMULATOR=0``).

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
        pytest contrib/models/plamo2/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_package
from plamo2_reference import Plamo2Reference
from plamo2_test_utils import (
    ARCHITECTURE,
    TINY_BLOCK_SIZE,
    TINY_CONFIG,
    TINY_TP,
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

VOCAB_SIZE = TINY_CONFIG["vocab_size"]
MAX_TOKENS = 4
MAX_MODEL_LEN = 256
LOGICAL_NC_CONFIG = 1
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

_SETUPS = {"batch1": (37,), "batch2": (37, 20)}


def _prompt(num_tokens: int) -> list[int]:
    """Return a fixed prompt of random token ids (not special tokens 0 to 3)."""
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
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_plamo2_e2e")))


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
        block_size=TINY_BLOCK_SIZE,
        tensor_parallel_size=TINY_TP,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=16,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        # LNC 1, the degree the model is served at. logical_nc_config
        # overrides NEURON_LOGICAL_NC_CONFIG, which a Neuron host can set to 2.
        # The NKI simulator launches each kernel on that many cores.
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [batch_size],
                "on_device_sampling_config": {"all_greedy": True},
            },
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


@pytest.fixture(scope="module")
def references(tiny_checkpoint):
    return (
        Plamo2Reference(tiny_checkpoint, torch.float32),
        Plamo2Reference(tiny_checkpoint, torch.bfloat16),
    )


def _teacher_forced(ref: Plamo2Reference, prompt: list[int], tokens: list[int]):
    logits = ref(torch.tensor([prompt + tokens])).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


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
    for prompt, output in zip(prompts, outputs):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), "vLLM did not return logprobs for each generated token"

        fp32 = _teacher_forced(ref32, prompt, tokens)
        bf16 = _teacher_forced(ref16, prompt, tokens)
        base_floor = BASE_FLOOR_FRACTION * fp32.abs().max().item()
        for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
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
