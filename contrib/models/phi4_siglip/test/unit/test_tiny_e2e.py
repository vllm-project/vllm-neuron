# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of the Phi-4-reasoning-vision text decoder in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
checkpoint: the HF config read through the native ``phi4-siglip`` class,
registration, model build, weight loading (the vision keys of the checkpoint
are skipped), prefill, decode, on-device greedy sampling and the raw-logit
return. The HF ``Phi3ForCausalLM`` reference of ``phi4_siglip_test_utils``
(the ``model_loader`` of the integration test) gives the expected logits.

The tiny checkpoint keeps the paths of the 15B checkpoint (see
``phi4_siglip_test_utils.TINY_OVERRIDES``): head_dim 128, the fused QKV and
gate/up keys, an untied ``lm_head``, more than one KV head on each rank (the
per-head block table of the decode kernel), and the ``phi4-siglip`` config with
its ``auto_map`` to the remote code, which the directory does not have.

The engine has a 128-token model length and a 128-token prefill step, so the
prompt prefills in one step and segmented prefill stays off. The factory
accepts that configuration (see ``test_config.py``).

``test_tp2_logits_match_hf`` runs twice: once through the NKI kernels in the
simulator (``NKI_SIMULATOR=1``, the device code path) and once through the
torch fallbacks (``NKI_SIMULATOR=0``).

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). On every vocabulary id, the error of vLLM against FP32 must
be at most 5x the BF16 reference error, the default ``max_linf_ratio`` of
``vllm_neuron.accuracy.testing.assert_close_three_way``. The BF16 reference
error has a floor of 1% of the largest FP32 logit, which is about one BF16 ULP
at the logit scale.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). vLLM registers its
own ``Phi4ForCausalLMV``, and this registration replaces that entry. The engine
core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP
workers are forked from it, so the registration is in effect where the model
is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/phi4_siglip/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import importlib.util
import os
import pathlib
import sys

import pytest
import torch

from vllm_neuron import envs


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_phi4_siglip_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.helper("phi4_siglip_test_utils")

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

VOCAB_SIZE = _utils.TINY_OVERRIDES["vocab_size"]
PROMPT = list(range(5, 42))
MAX_TOKENS = 4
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
    return _utils.make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_phi4")))


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # The native HF config must be registered before vLLM reads config.json.
    _local_src.load("hf_config").register_hf_config()
    # Pass the class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(
        _utils.ARCHITECTURE, _local_src.load().Phi4ForCausalLMV
    )
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=128,
        max_num_batched_tokens=128,
        block_size=32,
        tensor_parallel_size=_utils.TINY_TP,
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
                "num_batched_tokens_buckets": [128],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model_dir: str, tokens: list[int], dtype):
    model = _utils.load_hf_text_reference(model_dir, dtype)
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(PROMPT) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
def test_tp2_logits_match_hf(tiny_checkpoint, nki_simulator):
    """TP 2: the vLLM raw logits of every vocabulary id match the HF reference."""
    from vllm import SamplingParams

    with _env({**_ENV_OVERRIDES, "NKI_SIMULATOR": nki_simulator}):
        with _llm(tiny_checkpoint) as llm:
            outputs = llm.generate(
                [{"prompt_token_ids": PROMPT}],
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

    ref_fp32 = _hf_teacher_forced_logits(tiny_checkpoint, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(tiny_checkpoint, tokens, torch.bfloat16)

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
