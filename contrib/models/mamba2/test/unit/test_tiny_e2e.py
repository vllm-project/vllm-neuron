# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for Mamba-2 in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
checkpoint: registration, the state layout of ``src/state_cache.py`` (one
paged cache for each mixer, the state of a request in its first block),
weight loading from the indexed shards, prefill, decode, on-device greedy
sampling and the raw-logit return. The HF ``Mamba2ForCausalLM`` with the
group gated RMSNorm (``test/mamba2_test_utils.py``) is the reference.

The tiny checkpoint keeps the Mamba-2 paths of Mamba-Codestral (see
``mamba2_test_utils.TINY_OVERRIDES``): 2 SSM groups (one on each rank), 8
heads, a 16-wide state, a 4-tap conv with a bias and untied embeddings.

Four setups run. Each one uses a block of the model length, so each request
takes one cache block.

* ``batch1``: one 37-token prompt, prefilled in one step.
* ``batch2``: a 37-token and a 20-token prompt at once. They prefill in two
  steps and decode together, so each decode step reads and writes two state
  blocks.
* ``batch2-nki``: ``batch2`` with the NKI kernels in the simulator
  (``NKI_SIMULATOR=1``, the device code path of the scan, conv and projection
  kernels).
* ``chunked``: one 100-token prompt with a 64-token step, so the prompt
  prefills in two chunks and the second chunk continues from the state that
  the first chunk wrote.

Every setup runs at LNC 1 (``"logical_nc_config": 1``), the degree of the
integration test and the README serve command. The configured degree overrides
a ``NEURON_LOGICAL_NC_CONFIG=2`` in the environment (a Kubernetes Neuron device
plugin can set it), and the NKI projection kernels take their launch grid from
it. At LNC 2 the QKV projection kernel needs a hidden size that is a multiple
of 256, and the tiny model has 128.

``batch1`` and ``batch2`` run without ``enforce_eager``, so the engine uses
Neuron Model Runner V2 and compiles the model graphs, as the integration test
does on device. ``batch2-nki`` and ``chunked`` run with ``enforce_eager=True``
(Neuron Model Runner V1 in CPU mode): Model Runner V2 runs a chunked prefill
only with segmented prefill, and the integration test does not run this path.

Accuracy rule: the test feeds the vLLM tokens back into the reference in FP32
and in BF16 (teacher forcing). On every vocabulary id, the error of vLLM
against FP32 must be at most 5x the BF16 reference error, the default
``max_linf_ratio`` of ``vllm_neuron.accuracy.testing.assert_close_three_way``.
The BF16 reference error has a floor of 1% of the largest FP32 logit, which is
about one BF16 ULP at the logit scale.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). vLLM registers
``Mamba2ForCausalLM`` itself, and this registration replaces that entry. The
engine core
runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP
workers are forked from it, so the registration is in effect where the model
is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/mamba2/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_package
from mamba2_test_utils import (
    ARCHITECTURE,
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
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

# The engine writes this variable from additional_config["logical_nc_config"].
# _env restores it after each setup.
_LNC_ENV = "NEURON_LOGICAL_NC_CONFIG"
LOGICAL_NC_CONFIG = 1

VOCAB_SIZE = TINY_OVERRIDES["vocab_size"]
MAX_TOKENS = 4
MAX_MODEL_LEN = 256
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

# name: (model length, prefill step, prompt lengths, NKI_SIMULATOR, eager)
_SETUPS = {
    "batch1": (MAX_MODEL_LEN, MAX_MODEL_LEN, (37,), "0", False),
    "batch2": (MAX_MODEL_LEN, MAX_MODEL_LEN, (37, 20), "0", False),
    "batch2-nki": (MAX_MODEL_LEN, MAX_MODEL_LEN, (37, 20), "1", True),
    "chunked": (MAX_MODEL_LEN, 64, (100,), "0", True),
}


def _prompt(num_tokens: int) -> list[int]:
    """Return a fixed prompt of random token ids (not the special tokens 0 to 3)."""
    gen = torch.Generator().manual_seed(num_tokens)
    return torch.randint(4, VOCAB_SIZE, (num_tokens,), generator=gen).tolist()


@contextlib.contextmanager
def _env(overrides: dict[str, str]):
    old = {k: os.environ.get(k) for k in (*overrides, _LNC_ENV)}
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
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_mamba2_e2e")))


@contextlib.contextmanager
def _llm(
    model_dir: str, max_model_len: int, prefill_step: int, batch: int, eager: bool
):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM registers Mamba2ForCausalLM itself, so the contrib class must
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
        block_size=max_model_len,
        tensor_parallel_size=TINY_TP,
        enforce_eager=eager,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=16,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "num_batched_tokens_buckets": [prefill_step],
                "num_seqs_buckets": [batch],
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
        load_reference_model(tiny_checkpoint, torch.float32),
        load_reference_model(tiny_checkpoint, torch.bfloat16),
    )


@pytest.mark.parametrize("setup", list(_SETUPS))
def test_tp2_logits_match_reference(tiny_checkpoint, references, setup):
    """TP 2: the vLLM raw logits of every vocabulary id match the reference."""
    from vllm import SamplingParams

    max_model_len, prefill_step, lengths, nki_simulator, eager = _SETUPS[setup]
    prompts = [_prompt(n) for n in lengths]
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
    ref32, ref16 = references
    for prompt, output in zip(prompts, outputs):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), "vLLM did not return logprobs for each generated token"

        fp32 = hf_teacher_forced_logits(ref32, prompt, tokens)
        bf16 = hf_teacher_forced_logits(ref16, prompt, tokens)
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
                f"{setup} prompt {len(prompt)} step {step}: token={token} "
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
