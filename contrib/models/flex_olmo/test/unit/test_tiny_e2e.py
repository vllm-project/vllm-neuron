# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of FlexOlmo in CPU mode.

The test runs the full vLLM offline pipeline on CPU at TP 2 with a seeded
tiny FlexOlmo checkpoint: registration, the factory checks, model build,
weight loading (``load_weights`` through ``SafetensorsCheckpoint``), prefill,
decode, on-device greedy sampling and the raw-logit return. The HF
``FlexOlmoForCausalLM`` gives the independent reference. CPU mode runs the
torch fallbacks of the kernels, so this test checks the model code and the
checkpoint layout, not the NKI kernels.

The tiny checkpoint (``TINY_GQA_DIMS`` in ``flex_olmo_test_utils``, 2 layers)
keeps the FlexOlmo-specific paths of ``allenai/FlexOlmo-7x7B-1T``:

* the post-norm decoder layer, and the Q/K RMSNorm over the full projection
  width, which sums the squares over the TP ranks;
* a softmax router over all experts with top-k equal to the expert count, and
  SiLU gated experts in the per-expert checkpoint layout, with an expert
  intermediate shard (224) that the loader pads to 256;
* an untied LM head and an FP32 checkpoint that the engine serves in BF16;
* 2 KV heads on each rank at TP 2, so decode runs the 4D-cache layout that
  FlexOlmo-7x7B-1T has at TP 8 (4 KV heads on each rank).

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). For each step, the largest error of the vLLM logits over
the whole vocabulary against FP32 must be at most 5x the BF16 reference
error. The BF16 reference error has a floor of 1% of the largest FP32 logit,
which is about one BF16 ULP at the logit scale.

A second test builds an engine whose token budget would split a prompt
without segmented prefill, and checks that the factory stops the build.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine. vLLM registers ``FlexOlmoForCausalLM`` itself
(its Transformers backend class), and this registration replaces that entry.
The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the registration is in effect where
the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/flex_olmo/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch
from flex_olmo_test_utils import (
    ARCHITECTURE,
    TINY_GQA_DIMS,
    TINY_TP,
    write_tiny_checkpoint,
)

from vllm_neuron import envs

from _local_src import src_package

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM budget.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

DIMS = TINY_GQA_DIMS
NUM_LAYERS = 2
SEED = 42
MAX_MODEL_LEN = 256
PROMPT = list(range(3, 40))
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the environment of the tiny engine. Restore it at teardown."""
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
    directory = str(tmp_path_factory.mktemp("tiny_flex_olmo"))
    return write_tiny_checkpoint(directory, DIMS, NUM_LAYERS, SEED)


def _make_llm(model_dir: str, max_num_batched_tokens: int = MAX_MODEL_LEN):
    from vllm import LLM, ModelRegistry

    # vLLM registers FlexOlmoForCausalLM itself, so the contrib class must
    # replace it in the registry before the engine resolves the architecture.
    # Pass the class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    return LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=max_num_batched_tokens,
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
                "num_batched_tokens_buckets": [max_num_batched_tokens],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    llm = _make_llm(model_dir)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model_dir: str, tokens: list[int], dtype):
    from transformers import FlexOlmoForCausalLM as HFFlexOlmoForCausalLM

    model = HFFlexOlmoForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    )
    model.eval()
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(PROMPT) - 1
    return logits[start : start + len(tokens)]


def test_tp2_logits_match_hf(tiny_checkpoint):
    """TP 2: the vLLM raw logits of every vocabulary id match the HF reference."""
    from vllm import SamplingParams

    vocab = DIMS.vocab_size
    with _llm(tiny_checkpoint) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": PROMPT}],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=vocab,
            ),
        )
    assert len(outputs) == 1
    completion = outputs[0].outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"

    ref_fp32 = _hf_teacher_forced_logits(tiny_checkpoint, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(tiny_checkpoint, tokens, torch.bfloat16)

    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        assert sorted(step_logprobs) == list(range(vocab)), (
            f"Step {step}: vLLM returned {len(step_logprobs)} logits, not all "
            f"{vocab}. Check max_logprobs=-1."
        )
        got = torch.tensor([step_logprobs[i].logprob for i in range(vocab)])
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


def test_engine_refuses_chunked_prefill_without_segments(tiny_checkpoint, capfd):
    """The factory stops a build that would split a prompt without segmented prefill.

    A token budget of 128 is below the 256-token model length, and no KV
    segment size is set, so segmented prefill stays off. A prompt longer than
    128 tokens would then prefill in two steps, and the second step would not
    read the tokens of the first. The check runs when the engine builds the
    model, so it also shows that the factory sees the engine's vLLM config.

    The model is built in the forked TP workers. vLLM's multiprocess executor
    raises its own initialization error in this process, and the factory's
    message is in the worker log, so the test reads both.
    """
    with pytest.raises(Exception) as excinfo:
        llm = _make_llm(tiny_checkpoint, max_num_batched_tokens=128)
        llm.llm_engine.engine_core.shutdown()
    captured = capfd.readouterr()
    logs = f"{excinfo.value}\n{captured.out}\n{captured.err}"
    assert "needs segmented prefill" in logs, (
        f"The engine build failed without the factory's message: {excinfo.value!r}"
    )
