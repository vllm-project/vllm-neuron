# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of Ouro through vLLM in CPU mode (TP 2).

The test runs the full vLLM pipeline on CPU with the tiny random-weight
checkpoint (``ouro_test_utils.TINY_CONFIG``): the config parse of the
``"ouro"`` model type without remote code, the registration, the KV spec of
2 layers x 4 UT steps, model construction, weight loading, prefill, decode
and on-device greedy sampling. The raw logits of the whole vocabulary come
back through ``logprobs_mode="raw_logits"``. The independent torch reference
in ``ouro_reference.py`` gives the expected logits.

Two cases:

* ``single_step``: a 40-token prompt that prefills in one step
  (``max_num_batched_tokens`` 128 = ``max_model_len``).
* ``chunked``: a 900-token prompt that prefills in 2 chunks (512 and 388
  tokens) with 512-token KV segments (``max_model_len`` 1024, the
  ``max_position_embeddings`` of the tiny checkpoint). Each chunk runs the
  segmented attention path, and the second chunk attends to the KV cache of
  the first one. This is the prefill path of the README configuration, at a
  smaller size.

Registration: the test calls ``register()`` of ``src/plugin.py`` (what the
installed ``vllm.general_plugins`` entry point runs), with the factory
registered as a class object, because ``src/`` is not installed here. The
engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and
the TP workers are forked from it, so the registrations are in effect
everywhere the model is built.

Accuracy rule: the test feeds the vLLM tokens back into the reference in
FP32 and in BF16 (teacher forcing). The L-inf error of the vLLM logits
against FP32 must be at most 5x the reference BF16 error (the default
``max_linf_ratio`` of ``assert_close_three_way``). The BF16 error has a floor
of 1% of the largest FP32 logit, which is about one BF16 ULP at the logit
scale.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/ouro/test/unit/test_tiny_e2e.py -v -s
"""

import os
import shutil

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_module, src_package
from ouro_reference import OuroReferenceModel
from ouro_test_utils import ARCHITECTURE, make_tiny_checkpoint

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the engine core subprocess hangs in CPU
#   mode. In-process mode prevents this. The TP workers still start.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   needs a concrete platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

# TP 2 gives 2 of the 4 KV heads to each rank, as TP 8 does for Ouro-1.4B.
TP_SIZE = 2

# vLLM's multiprocess executor gives each TP worker a 240 MiB shared-memory
# response queue, and refuses to start when /dev/shm has less free space (a
# default container has 64 MiB). Skip with a clear reason instead.
_MIN_SHM_FREE_BYTES = 240 * 2**20
MAX_TOKENS = 8
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01
BLOCK_SIZE = 32

# name: (prompt length, max_model_len, max_num_batched_tokens, KV segment size)
CASES = {
    "single_step": (40, 128, 128, None),
    "chunked": (900, 1024, 512, 512),
}


def _prompt(length: int) -> list[int]:
    """Token ids 3..502, repeated. The tiny vocabulary has 512 tokens."""
    return [3 + i % 500 for i in range(length)]


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the env vars for the tiny E2E test. Restore them at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_ouro_e2e")))


def _generate(model_dir: str, case: str):
    from vllm import LLM, ModelRegistry, SamplingParams

    prompt_len, max_model_len, max_batched, segment = CASES[case]
    # register() of the plugin entry point: the "ouro" config type and the
    # architecture. src/ is not installed, so then register the factory class
    # object over the lazy "ouro_neuron.factory" string.
    src_module("plugin").register()
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    neuron_config = {
        "num_batched_tokens_buckets": [max_batched],
        "num_seqs_buckets": [1],
        "on_device_sampling_config": {"all_greedy": True},
    }
    if segment is not None:
        neuron_config["kv_segment_size_buckets"] = [segment]
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=TP_SIZE,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_batched_tokens=max_batched,
        max_num_seqs=1,
        block_size=BLOCK_SIZE,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=1 + max_model_len // BLOCK_SIZE,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async path returns before it computes logprobs.
        async_scheduling=False,
        additional_config={"neuron_config": neuron_config},
    )
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": _prompt(prompt_len)}],
            SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=-1
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
    assert len(outputs) == 1
    return outputs[0].outputs[0]


def _reference_teacher_forced_logits(
    model_dir: str, prompt: list[int], tokens: list[int], dtype
):
    model = OuroReferenceModel(model_dir, dtype)
    ids = torch.tensor([prompt + tokens], dtype=torch.long)
    out = model(ids, use_cache=False)
    logits = out.logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)], out.exit_steps[0]


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("case", list(CASES))
def test_tp2_logits_match_reference(tiny_checkpoint, case):
    """TP 2: the vLLM raw logits of the full vocabulary match the reference."""
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.skip("This test runs in CPU mode (VLLM_NEURON_CPU_MODE=1).")
    if (
        os.path.isdir("/dev/shm")
        and shutil.disk_usage("/dev/shm").free < _MIN_SHM_FREE_BYTES
    ):
        pytest.skip(
            "/dev/shm has less than 240 MiB free; vLLM's TP workers cannot start. "
            "Run the container with a larger --shm-size or --ipc=host."
        )

    completion = _generate(tiny_checkpoint, case)
    prompt = _prompt(CASES[case][0])
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token."

    ref_fp32, _ = _reference_teacher_forced_logits(
        tiny_checkpoint, prompt, tokens, torch.float32
    )
    ref_bf16, exit_steps = _reference_teacher_forced_logits(
        tiny_checkpoint, prompt, tokens, torch.bfloat16
    )
    vocab_size = ref_fp32.shape[-1]
    print(f"reference exit steps (bf16): {sorted(set(exit_steps.tolist()))}")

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
            f"step {step}: token={token} tgt_linf={tgt_err:.5f} "
            f"base_linf={base_err:.5f} ratio={tgt_err / base_err:.2f}"
        )
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
        )

        # Greedy token: it must be the FP32 argmax when the margin is larger
        # than the error bound. A smaller margin is a valid tie.
        top2 = torch.topk(ref_fp32[step], 2)
        margin = (top2.values[0] - top2.values[1]).item()
        if margin > 2 * LINF_RATIO * base_err:
            assert token == top2.indices[0].item(), (
                f"Step {step}: vLLM selected token {token}, but the FP32 "
                f"argmax is {top2.indices[0].item()} (margin {margin:.4f})."
            )
