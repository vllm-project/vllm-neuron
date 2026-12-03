# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for LFM2 in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
checkpoint: registration, model build, the KV cache layout of the hybrid layer
stack (a K/V cache for each attention layer and a key-only ``B * x`` state
cache for each conv layer), weight loading, prefill, decode, on-device greedy
sampling and the raw-logit return. HF ``Lfm2ForCausalLM`` gives the
independent reference.

The tiny checkpoint keeps the LFM2-specific paths of ``LiquidAI/LFM2-1.2B``
(see ``lfm2_test_utils.TINY_OVERRIDES``): conv layers 0 and 2 and attention
layers 1 and 3, the gated short convolution with 3 taps, QK-norm, head_dim
64, tied embeddings and 2 KV heads on each rank. Each decode step of a conv
layer reads the two ``B * x`` values before its token from the state cache.

Two engine setups run:

* ``one_step``: a 128-token model length and a 128-token prefill step. The
  37-token prompt prefills in one step, and segmented prefill stays off. The
  factory accepts that configuration (see ``test_loading.py``).
* ``chunked``: a 1024-token model length, chunked prefill with 512-token
  steps and segmented prefill (``kv_segment_size_buckets`` [512]). The
  integration test prefills each prompt in one step and does not run this
  path. The 514-token prompt prefills in two steps, of 512 and 2 tokens. The
  second step reads the K/V of the first step through segmented attention,
  and each conv layer reads the ``B * x`` values of the last two tokens of
  the first step from its state cache. The first generated token comes from
  the second step, so its logits depend directly on that state hand-off.

``test_tp2_logits_match_hf`` runs each setup twice: once through the NKI
kernels in the simulator (``NKI_SIMULATOR=1``, the device code path, where the
short convolution runs the ``short_conv_gated`` kernel of ``src/kernels``) and
once through the torch fallbacks (``NKI_SIMULATOR=0``).

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). On every vocabulary id, the error of vLLM against FP32 must
be at most 5x the BF16 reference error, the default ``max_linf_ratio`` of
``vllm_neuron.accuracy.testing.assert_close_three_way``. The BF16 reference
error has a floor of 1% of the largest FP32 logit, which is about one BF16 ULP
at the logit scale.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). vLLM registers
``Lfm2ForCausalLM`` itself, and this registration replaces that entry. The
engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and
the TP workers are forked from it, so the registration is in effect where the
model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/lfm2/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_package
from lfm2_test_utils import ARCHITECTURE, TINY_OVERRIDES, TINY_TP, make_tiny_checkpoint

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
MAX_TOKENS = 4

# (model length, prefill step, KV segment size or None, prompt length).
_SETUPS = {
    "one_step": (128, 128, None, 37),
    "chunked": (1024, 512, 512, 514),
}


def _prompt(num_tokens: int) -> list[int]:
    """Return a fixed prompt of random token ids (not special tokens 0 to 2)."""
    gen = torch.Generator().manual_seed(num_tokens)
    return torch.randint(3, VOCAB_SIZE, (num_tokens,), generator=gen).tolist()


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
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_lfm2_e2e")))


@contextlib.contextmanager
def _llm(model_dir: str, max_model_len: int, prefill_step: int, segment: int | None):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM registers Lfm2ForCausalLM itself, so the contrib class must replace it
    # in the registry before the engine resolves the architecture. Pass the
    # class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    neuron_config = {
        "num_batched_tokens_buckets": [prefill_step],
        "num_seqs_buckets": [1],
        "on_device_sampling_config": {"all_greedy": True},
    }
    if segment is not None:
        neuron_config["kv_segment_size_buckets"] = [segment]
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=max_model_len,
        max_num_batched_tokens=prefill_step,
        enable_chunked_prefill=segment is not None,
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
        additional_config={"neuron_config": neuron_config},
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(
    model_dir: str, prompt: list[int], tokens: list[int], dtype
):
    from transformers import Lfm2ForCausalLM as HFLfm2ForCausalLM

    model = HFLfm2ForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    )
    model.eval()
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.parametrize("setup", list(_SETUPS))
@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
def test_tp2_logits_match_hf(tiny_checkpoint, nki_simulator, setup):
    """TP 2: the vLLM raw logits of every vocabulary id match the HF reference."""
    from vllm import SamplingParams

    max_model_len, prefill_step, segment, prompt_len = _SETUPS[setup]
    prompt = _prompt(prompt_len)
    with _env({**_ENV_OVERRIDES, "NKI_SIMULATOR": nki_simulator}):
        with _llm(tiny_checkpoint, max_model_len, prefill_step, segment) as llm:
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

    ref_fp32 = _hf_teacher_forced_logits(tiny_checkpoint, prompt, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(
        tiny_checkpoint, prompt, tokens, torch.bfloat16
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
