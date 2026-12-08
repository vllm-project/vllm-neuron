# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of Spark2.5 through vLLM in CPU mode.

The test runs the full vLLM pipeline on CPU with a random-weight tiny
checkpoint: the config parse through the registered ``Spark2_5HFConfig``
(the checkpoint keeps its ``auto_map``, and no remote code is present),
registration, model build, weight loading (``load_weights``, tied LM head),
prefill, decode and on-device greedy sampling. ``spark2_5_reference.py``
gives the independent reference. CPU mode runs the torch paths of the NF
APIs, so this test checks the model code, the weight layout and the
sliding-window decode metadata of the model runner, not the NKI kernels.

The tiny config (``spark2_5_test_utils.TINY_CONFIG``) keeps the Spark2.5
layout: three sliding-window layers with a 32-token window, then one
full-attention layer with partial RoPE; head_dim 256; the head-wise gate; the
FP32 residual stream; exact GELU; tied embeddings. The prompts have 150 and
70 tokens, so the prefill and every decode step of the sliding layers cross
the window, and decode reads the block table that the model runner trims to
the window.

Accuracy rule: the test feeds the vLLM tokens back into the reference in FP32
and in BF16 (teacher forcing). For each step, the largest error of the vLLM
logits against FP32 must be at most 5x the BF16 reference error. The BF16
reference error has a floor of 1% of the largest FP32 logit, which is about
one BF16 ULP at the logit scale.

A last test builds an engine whose token budget would split a prompt
without segmented prefill, and checks that the factory stops the build.

The test registers the config class and the architecture before it builds
the engine. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are forked from it,
so the registrations are in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/spark2_5/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os
import shutil

import pytest
import torch

import spark2_5_reference as reference
import spark2_5_test_utils as utils
from _local_src import src_module, src_package

ARCHITECTURE = utils.ARCHITECTURE

# CPU-mode engine settings:
# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM budget.
# - NEURON_LOGICAL_NC_CONFIG=1: the LNC degree of the device test.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_LOGICAL_NC_CONFIG": "1",
}

PROMPTS = [list(range(3, 153)), list(range(200, 270))]
MAX_TOKENS = 8
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

# vLLM's worker message queues reserve this much /dev/shm (sparse) at startup
# and refuse to start with less free space.
MIN_SHM_BYTES = 512 * 1024 * 1024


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


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    from vllm_neuron import envs

    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.skip("This test runs in CPU mode (VLLM_NEURON_CPU_MODE=1).")
    if os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free < MIN_SHM_BYTES:
        pytest.skip(
            "vLLM worker queues need at least 512 MiB of free /dev/shm "
            "(for example docker run --shm-size=1g)."
        )


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    """Save the random-weight tiny checkpoint one time."""
    model_dir = utils.make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_spark")))
    from safetensors import safe_open

    with safe_open(os.path.join(model_dir, "model.safetensors"), "pt") as f:
        assert set(f.keys()) == utils.checkpoint_keys(4)
    return model_dir


def _make_llm(
    model_dir: str,
    tp_size: int,
    max_num_seqs: int,
    max_num_batched_tokens: int = 256,
):
    from vllm import LLM, ModelRegistry

    src_module("hf_config").register_hf_config()
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    return LLM(
        model=model_dir,
        tensor_parallel_size=tp_size,
        dtype="bfloat16",
        max_model_len=256,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        block_size=32,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async path returns before it computes logprobs.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [max_num_batched_tokens],
                "num_seqs_buckets": [max_num_seqs],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )


@contextlib.contextmanager
def _llm(model_dir: str, tp_size: int, max_num_seqs: int):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    llm = _make_llm(model_dir, tp_size, max_num_seqs)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _generate(llm, prompts):
    from vllm import SamplingParams

    outputs = llm.generate(
        [{"prompt_token_ids": p} for p in prompts],
        SamplingParams(
            temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=-1
        ),
    )
    assert len(outputs) == len(prompts)
    return [o.outputs[0] for o in outputs]


def _teacher_forced_logits(model_dir: str, prompt, tokens: list[int], dtype):
    ref = reference.load_spark2_5_reference(model_dir, dtype)
    ids = torch.tensor([prompt + tokens], dtype=torch.long)
    logits = ref(ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


def _check_completion(model_dir: str, prompt, completion, label: str):
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token."

    ref_fp32 = _teacher_forced_logits(model_dir, prompt, tokens, torch.float32)
    ref_bf16 = _teacher_forced_logits(model_dir, prompt, tokens, torch.bfloat16)
    vocab_size = ref_fp32.shape[-1]

    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        ids = sorted(step_logprobs)
        assert ids == list(range(vocab_size)), (
            f"Step {step}: vLLM returned {len(ids)} logits, not {vocab_size}."
        )
        got = torch.tensor([step_logprobs[i].logprob for i in ids])
        assert torch.isfinite(got).all(), f"Step {step}: non-finite logits."
        tgt_err = (got - ref_fp32[step]).abs().max().item()
        base_err = max((ref_bf16[step] - ref_fp32[step]).abs().max().item(), base_floor)
        print(
            f"{label}, prompt of {len(prompt)} tokens, step {step}: token={token} "
            f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f} "
            f"ratio={tgt_err / base_err:.2f}"
        )
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
        )

        # Greedy token: compare with the FP32 argmax when the margin is
        # larger than the error bound. A smaller margin is a valid tie.
        top2 = torch.topk(ref_fp32[step], 2)
        margin = (top2.values[0] - top2.values[1]).item()
        if margin > 2 * LINF_RATIO * base_err:
            assert token == top2.indices[0].item(), (
                f"Step {step}: vLLM selected token {token}, but the FP32 "
                f"argmax is {top2.indices[0].item()} (margin {margin:.4f})."
            )


# TP 2 runs first. A TP 1 engine builds the model in this process, and the
# tensor-parallel group of size 1 that it sets up stays set after the engine
# shuts down, so an engine at TP 2 after it would fail its group-size check.
@pytest.mark.usefixtures("dist_cleanup")
def test_tp2_logits_match_reference_past_the_window(tiny_dir):
    """TP 2, batch 1: a 150-token prompt, about 5x the sliding window."""
    with _llm(tiny_dir, tp_size=2, max_num_seqs=1) as llm:
        (completion,) = _generate(llm, PROMPTS[:1])
    _check_completion(tiny_dir, PROMPTS[0], completion, "TP 2 batch 1")


@pytest.mark.usefixtures("dist_cleanup")
def test_tp2_batch2_logits_match_reference(tiny_dir):
    """TP 2, batch 2: two prompts of different lengths decode in one batch."""
    with _llm(tiny_dir, tp_size=2, max_num_seqs=2) as llm:
        completions = _generate(llm, PROMPTS)
    for prompt, completion in zip(PROMPTS, completions):
        _check_completion(tiny_dir, prompt, completion, "TP 2 batch 2")


@pytest.mark.usefixtures("dist_cleanup")
def test_tp1_logits_match_reference(tiny_dir):
    """TP 1, batch 1: each rank holds 2 KV heads and the full vocabulary."""
    with _llm(tiny_dir, tp_size=1, max_num_seqs=1) as llm:
        (completion,) = _generate(llm, PROMPTS[:1])
    _check_completion(tiny_dir, PROMPTS[0], completion, "TP 1 batch 1")


@pytest.mark.usefixtures("dist_cleanup")
def test_engine_rejects_chunked_prefill_without_segments(tiny_dir):
    """The factory stops a build that would split a prompt without segmented prefill.

    A token budget of 128 is below the 256-token model length, and no segment
    size is set, so segmented prefill stays off. A prompt longer than 128
    tokens would then prefill in two steps, and the second step would not read
    the tokens of the first. The check runs when the engine builds the model,
    so it also shows that the factory sees the engine's vLLM config.
    """
    with pytest.raises(Exception, match="needs segmented prefill"):
        llm = _make_llm(tiny_dir, tp_size=1, max_num_seqs=1, max_num_batched_tokens=128)
        llm.llm_engine.engine_core.shutdown()
