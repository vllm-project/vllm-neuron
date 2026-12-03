# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of Step-3.7-Flash through the vLLM engine in CPU mode.

The test writes a seeded 5-layer checkpoint in the published layout
(``test/helpers/tiny.py``): a top-level multimodal config with a vision
config, two full-attention layers with partial RoPE and llama3 scaling, three
sliding-window layers with a 16-token window and more query heads, two dense
layers, three MoE layers with a selection-only router bias, SwiGLU clamps,
one MTP layer, and a vision shard. The decoder reads none of the MTP or
vision tensors. It serves the checkpoint through the full vLLM offline
pipeline at TP 8 with ``trust_remote_code`` and the default layout of the
model, as in the TP 64 serving setup: 2 replicas of a 4-rank attention
sub-group, so each rank has 4 or 6 Q heads and 2 KV heads (16 or 24 Q heads
and 2 KV heads at TP 64), and each replica holds 4 of the 8 experts: registration, factory checks,
the config of the engine, ``load_weights``, prefill, batched decode past the
window, the trimmed sliding-window block tables, greedy on-device sampling
and the raw-logit return. Both prompts are longer than the window, and the
decode steps move the window further.

The reference is the transformers ``Step3p7TextModel`` with the checkpoint
LM head (``test/helpers/reference.py``), the same loader as the integration
test. The test feeds the vLLM tokens back into it in fp32 and in bf16 (teacher
forcing). For each step, the largest error of the vLLM logits against fp32
must be at most 5x the bf16 reference error, which has a floor of 1% of the
largest fp32 logit. Greedy sampling must pick the largest raw logit.

CPU mode runs the torch fallbacks of the NF ops, so this test checks the model
code, the parallel layout and the checkpoint layout, not the NKI kernels.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/step3p7/test/unit/test_tiny_engine.py -v
"""

import contextlib
import importlib.util
import os
from pathlib import Path

import pytest
import torch

from vllm_neuron import envs

_LOADER = importlib.util.spec_from_file_location(
    "contrib_step3p7_local_src",
    Path(__file__).resolve().parents[1] / "_local_src.py",
)
_local_src = importlib.util.module_from_spec(_LOADER)
_LOADER.loader.exec_module(_local_src)

tiny = _local_src.load_helper("tiny")
reference = _local_src.load_helper("reference")

VOCAB = tiny.TINY_TEXT["vocab_size"]
WINDOW = tiny.TINY_TEXT["sliding_window"]

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process, so
#   the registration below is in effect where the model is built.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM budget.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a platform.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}
# The model splits TP 8 into 2 replicas of its default 4-rank sub-group.
ENGINE_TP = 8
MAX_MODEL_LEN = 256
BATCH = 2
MAX_TOKENS = 8
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


def _prompts() -> list[list[int]]:
    gen = torch.Generator().manual_seed(7)
    lengths = (40, 29)
    return [torch.randint(3, VOCAB, (n,), generator=gen).tolist() for n in lengths]


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("This is a CPU test. Set VLLM_NEURON_CPU_MODE=1 to run it.")


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> str:
    return tiny.write_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_step3p7")))


@pytest.fixture
def _engine_env():
    """Set the environment of the tiny engine. Restore it at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM ships its own multimodal Step3p7ForConditionalGeneration, so the
    # contrib class must replace it before the engine resolves the
    # architecture. Pass the class object: vLLM inspects a "module:Class"
    # string in a fresh interpreter, which cannot import the package that
    # _local_src loaded.
    ModelRegistry.register_model(
        tiny.ARCHITECTURE, getattr(_local_src.load(), tiny.ARCHITECTURE)
    )
    llm = LLM(
        model=model_dir,
        trust_remote_code=True,
        dtype="bfloat16",
        max_num_seqs=BATCH,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        block_size=32,
        tensor_parallel_size=ENGINE_TP,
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
                "num_seqs_buckets": [BATCH],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _teacher_forced(model, prompt: list[int], tokens: list[int]) -> torch.Tensor:
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


def test_tp8_engine_logits_match_hf(tiny_dir, _engine_env):
    """TP 8 (tp_sub 4, 2 replicas) through vLLM: the raw logits match HF."""
    from vllm import SamplingParams

    prompts = _prompts()
    assert all(len(p) > WINDOW for p in prompts)
    with _llm(tiny_dir) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=VOCAB
            ),
        )
    assert len(outputs) == len(prompts)

    loader = reference.Step3p7Reference()
    ref_fp32 = loader(tiny_dir, torch.float32)
    ref_bf16 = loader(tiny_dir, torch.bfloat16)
    for prompt, output in zip(prompts, outputs):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None
        assert len(completion.logprobs) == MAX_TOKENS
        fp32 = _teacher_forced(ref_fp32, prompt, tokens)
        bf16 = _teacher_forced(ref_bf16, prompt, tokens)
        base_floor = BASE_FLOOR_FRACTION * fp32.abs().max().item()
        for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
            assert sorted(step_logprobs) == list(range(VOCAB)), (
                f"Step {step}: vLLM returned {len(step_logprobs)} logits, not all "
                f"{VOCAB}. Check max_logprobs=-1."
            )
            got = torch.tensor([step_logprobs[i].logprob for i in range(VOCAB)])
            tgt_err = (got - fp32[step]).abs().max().item()
            base_err = max((bf16[step] - fp32[step]).abs().max().item(), base_floor)
            assert tgt_err <= LINF_RATIO * base_err, (
                f"Prompt of {len(prompt)} tokens, step {step}: vLLM max |error| "
                f"vs fp32 is {tgt_err:.4f}, above {LINF_RATIO}x the bf16 "
                f"reference error {base_err:.4f}."
            )
            assert token == int(got.argmax()), f"Step {step}: token is not the argmax."
