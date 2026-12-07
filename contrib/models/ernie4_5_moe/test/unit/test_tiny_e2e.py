# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of the ERNIE 4.5 MoE implementation through vLLM, in CPU mode.

The test runs the whole vLLM pipeline on CPU at TP 1 and TP 4 with a
random-weight 3-layer checkpoint in the layout of the hub checkpoint
(``test/_ernie_moe_utils.py``): model build, weight loading (the Q/K RoPE
permutation, the expert packing, the 3-part router weight split), prefill,
decode with the in-kernel KV cache update, and on-device greedy sampling. The
HF ``Ernie4_5_MoeForCausalLM`` of transformers, loaded from the same files, is
the independent reference.

The tiny model keeps the ERNIE 4.5 MoE specific paths: interleaved RoPE, a
dense layer 0 and MoE layers 1 and 2 with 16 routed experts (top-4), 2 shared
experts, the FP32 router weight with a correction bias on the selection only,
and tied embeddings. At TP 4 each rank holds 2 query heads and 1 KV head, as
the real model at TP 4 holds 5 query heads and 1 KV head, and prefill runs
sequence-parallel across the 4 ranks. TP 1 runs the same model in one process.
The engine runs at LNC 2, the LNC of the serving configuration.

Two prefill paths are covered:

- ``single``: ``max_num_batched_tokens`` equals the model length, as in the
  integration test and the serve example in README.md, so a 37-token prompt
  prefills in one step through ``NF.qkv_proj``, ``NF.flash_attention`` and
  ``NF.o_proj``.
- ``segmented``: ``max_num_batched_tokens`` 512 is below the model length
  1024, so prefill runs as segmented (chunked) prefill. vLLM Neuron turns
  segmented prefill on by default only for a supported segment size (512 and
  up), so the chunk is 512 tokens. A 600-token prompt runs as two chunks
  through ``NF.qkv_proj`` with the in-kernel KV write and
  ``NF.segmented_attention``. The second chunk attends to the K/V of the
  first chunk in the paged cache. Each chunk runs the MoE prefill path
  (``NF.build_blockwise_mapping`` and ``NF.moe_cte``).

Two kernel modes are covered:

- ``torch``: CPU mode without the NKI simulator. Each ``NF`` call takes its
  torch path, the router takes the torch reference of its kernel, and the
  routed experts of decode take ``torch_routed_experts``.
- ``nki_sim`` (TP 1): ``NKI_SIMULATOR=1``. Each call whose kernel check
  passes runs its NKI kernel in the NKI CPU simulator, including the router
  kernel of ``src/kernels/ernie45_router_topk.py``.

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). The error of vLLM against FP32 must be at most 5x the BF16
reference error, with a floor of 1% of the largest FP32 logit for the BF16
error (about one BF16 ULP at the logit scale).

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine. Each ``LLM`` starts its own engine-core process,
and at TP 4 its own TP worker processes. They are forked from this process
(the default start method of vLLM for a Python script), so the registration
is in effect everywhere the model is built, and each case builds its process
groups in fresh processes. vLLM ships its own ``Ernie4_5_MoeForCausalLM``, and
the registration replaces it.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ernie4_5_moe/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_ernie4_5_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.load_helper("ernie_moe_utils")

ARCHITECTURE = _utils.ARCHITECTURE

# CPU-mode engine settings:
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM budget.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
# - NEURON_LOGICAL_NC_CONFIG=2: the LNC degree of the serving configuration
#   (README and integration test).
_ENV_OVERRIDES = {
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
    "NEURON_LOGICAL_NC_CONFIG": "2",
}

MAX_TOKENS = 4
TOP_LOGPROBS = 5
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

# name -> (prompt, max_model_len, max_num_batched_tokens, prefill buckets)
_PREFILL_CASES = {
    "single": (list(range(3, 40)), 256, 256, [256]),
    "segmented": ([3 + (7 * i) % 500 for i in range(600)], 1024, 512, [512]),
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
def tiny_ernie_moe_dir(tmp_path_factory):
    """Write a random-weight tiny ERNIE 4.5 MoE checkpoint, one time."""
    return _utils.write_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_ernie_moe")))


def _make_llm(
    model_dir: str,
    tp_size: int,
    max_model_len: int,
    max_num_batched_tokens: int,
    buckets: list[int],
):
    from vllm import LLM, ModelRegistry

    # vLLM has its own Ernie4_5_MoeForCausalLM, so the contrib class must
    # replace it in the registry before the engine resolves the architecture.
    ModelRegistry.register_model(ARCHITECTURE, getattr(_local_src.load(), ARCHITECTURE))
    return LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=128,
        tensor_parallel_size=tp_size,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=128,
        max_logprobs=TOP_LOGPROBS,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": buckets,
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )


@contextlib.contextmanager
def _llm(model_dir: str, tp_size: int, prefill: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    _, max_model_len, max_num_batched_tokens, buckets = _PREFILL_CASES[prefill]
    llm = _make_llm(model_dir, tp_size, max_model_len, max_num_batched_tokens, buckets)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model_dir: str, prompt: list[int], tokens, dtype):
    from transformers import Ernie4_5_MoeForCausalLM

    model = Ernie4_5_MoeForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    )
    model.eval()
    # transformers keeps the router weight and the correction bias in FP32.
    assert model.model.layers[1].mlp.gate.weight.dtype == torch.float32
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.parametrize(
    "tp_size, prefill, kernels",
    [
        (1, "single", "torch"),
        (1, "segmented", "torch"),
        (1, "single", "nki_sim"),
        (1, "segmented", "nki_sim"),
        (4, "single", "torch"),
        (4, "segmented", "torch"),
    ],
)
def test_tiny_ernie_moe_logits_match_hf(
    tiny_ernie_moe_dir, tp_size: int, prefill: str, kernels: str, monkeypatch
):
    """The vLLM raw logits of prefill and decode must match the HF reference."""
    from vllm import SamplingParams

    from vllm_neuron.utils.bucket_utils import get_default_kv_segment_size_buckets

    # The engine core and the TP workers are forked from this process, so they
    # inherit the simulator switch. can_run_kernel reads it at call time.
    if kernels == "nki_sim":
        monkeypatch.setenv("NKI_SIMULATOR", "1")
    else:
        monkeypatch.delenv("NKI_SIMULATOR", raising=False)

    prompt, max_model_len, max_num_batched_tokens, _ = _PREFILL_CASES[prefill]
    # The runner turns segmented prefill on exactly when this default is not
    # None. Check that each case takes the prefill path it is named for.
    segment_buckets = get_default_kv_segment_size_buckets(
        max_num_batched_tokens, max_model_len
    )
    if prefill == "segmented":
        assert segment_buckets == [max_num_batched_tokens]
        assert len(prompt) > max_num_batched_tokens
    else:
        assert segment_buckets is None
    with _llm(tiny_ernie_moe_dir, tp_size, prefill) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=TOP_LOGPROBS,
            ),
        )
    assert len(outputs) == 1
    completion = outputs[0].outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"

    ref_fp32 = _hf_teacher_forced_logits(
        tiny_ernie_moe_dir, prompt, tokens, torch.float32
    )
    ref_bf16 = _hf_teacher_forced_logits(
        tiny_ernie_moe_dir, prompt, tokens, torch.bfloat16
    )

    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        ids = sorted(step_logprobs)
        assert token in ids
        got = torch.tensor([step_logprobs[i].logprob for i in ids])
        assert torch.isfinite(got).all(), f"Step {step}: non-finite logits {got}"
        fp32 = ref_fp32[step, ids]
        bf16 = ref_bf16[step, ids]
        tgt_err = (got - fp32).abs().max().item()
        base_err = max((bf16 - fp32).abs().max().item(), base_floor)
        print(
            f"tp{tp_size} {prefill} {kernels} step {step}: token={token} "
            f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f} "
            f"ratio={tgt_err / base_err:.2f}"
        )
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
        )

        # Greedy token: compare with the FP32 argmax when the margin is larger
        # than the error bound. A smaller margin is a valid tie.
        top2 = torch.topk(ref_fp32[step], 2)
        margin = (top2.values[0] - top2.values[1]).item()
        if margin > 2 * LINF_RATIO * base_err:
            assert token == top2.indices[0].item(), (
                f"Step {step}: vLLM selected token {token}, but the FP32 "
                f"argmax is {top2.indices[0].item()} (margin {margin:.4f})."
            )
