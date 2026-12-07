# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of MiniMax-M2 in CPU mode.

The test runs the full vLLM offline pipeline on CPU at TP 4 with a seeded
tiny FP8 checkpoint: registration, the factory checks, the padded head count
override, model build, weight loading (``load_weights`` through
``SafetensorsCheckpoint`` with the FP8 block dequant), prefill, decode,
on-device greedy sampling and the raw-logit return. The transformers
``MiniMaxM2ForCausalLM`` gives the independent reference. CPU mode runs the
torch fallbacks of the kernels, so this test checks the model code and the
checkpoint layout, not the NKI kernels.

The tiny checkpoint (``TinyDims`` in ``minimax_m2_test_utils``, 2 layers) keeps
the MiniMax-M2-specific paths of ``MiniMaxAI/MiniMax-M2.5``:

* FP8 e4m3 weights with 128 x 128 block scales, converted to bfloat16 at load;
* the full-width Q and K RMSNorm before a partial RoPE (64 of 128 channels),
  with the Q sum of squares added over the TP ranks;
* 6 Q heads and 2 KV heads. 6 does not divide by TP 4, so the engine gets the
  padded slot count (16) through ``hf_overrides``, as the serve command of the
  README does with 64 slots for MiniMax-M2.5. Two of the four ranks hold only
  zero heads;
* a float32 sigmoid router with a selection-only correction bias, top-8 over
  16 experts, 4 experts on each rank.

Accuracy check: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). For each step, the largest error of the vLLM logits over
the whole vocabulary against FP32 must be at most 5x the BF16 reference
error. The BF16 reference error has a floor of 1% of the largest FP32 logit,
which is about one BF16 ULP at the logit scale.

A second test builds the same engine without the padded head count, and
checks that vLLM refuses TP 4 for 6 heads.

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the registration in this process is
in effect where the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/minimax_m2/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch
from minimax_m2_test_utils import (
    ARCHITECTURE,
    TinyDims,
    load_hf_reference,
    write_dequantized_checkpoint,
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

DIMS = TinyDims()
SEED = 42
TP = 4
MAX_MODEL_LEN = 256
PROMPT = list(range(3, 40))
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

# The serve overrides of the README, for the tiny head counts: no vLLM
# quantization setup, and the padded slot count (2 KV heads x 8 slots).
HF_OVERRIDES = {
    "quantization_config": {},
    "num_attention_heads": DIMS.num_key_value_heads * 8,
    "unpadded_num_attention_heads": DIMS.num_attention_heads,
}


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
def checkpoints(tmp_path_factory) -> tuple[str, str]:
    fp8_dir = str(tmp_path_factory.mktemp("tiny_minimax_m2_e2e"))
    write_tiny_checkpoint(fp8_dir, DIMS, SEED)
    ref_dir = str(tmp_path_factory.mktemp("tiny_minimax_m2_e2e_ref"))
    write_dequantized_checkpoint(fp8_dir, ref_dir)
    return fp8_dir, ref_dir


def _make_llm(model_dir: str, hf_overrides: dict):
    from vllm import LLM, ModelRegistry

    # vLLM ships its own MiniMaxM2ForCausalLM, so the contrib class must
    # replace it in the registry before the engine resolves the architecture.
    # Pass the class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    return LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        block_size=32,
        tensor_parallel_size=TP,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        hf_overrides=hf_overrides,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )


@contextlib.contextmanager
def _llm(model_dir: str, hf_overrides: dict):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    llm = _make_llm(model_dir, hf_overrides)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(ref_dir: str, tokens: list[int], dtype):
    model = load_hf_reference(ref_dir, dtype)
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(PROMPT) - 1
    return logits[start : start + len(tokens)]


def test_tp4_logits_match_hf(checkpoints):
    """TP 4: the vLLM raw logits of every vocabulary id match the HF reference."""
    from vllm import SamplingParams

    fp8_dir, ref_dir = checkpoints
    vocab = DIMS.vocab_size
    with _llm(fp8_dir, HF_OVERRIDES) as llm:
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

    ref_fp32 = _hf_teacher_forced_logits(ref_dir, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(ref_dir, tokens, torch.bfloat16)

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
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: vLLM max |error| vs FP32 is {tgt_err:.4f}, above "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.4f}."
        )
        # Greedy sampling picks the largest raw logit.
        assert token == int(got.argmax()), f"Step {step}: token is not the argmax."


def test_vllm_refuses_tp4_without_padded_head_count(checkpoints):
    """Without the override, vLLM refuses TP 4 because 6 heads do not divide by 4."""
    overrides = {"quantization_config": {}}
    with pytest.raises(ValueError) as excinfo:
        with _llm(checkpoints[0], overrides):
            pass
    message = str(excinfo.value)
    assert (
        f"Total number of attention heads ({DIMS.num_attention_heads}) must be "
        f"divisible by tensor parallel size ({TP})" in message
    ), message
