# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for the Granite 4 Vision text decoder in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
checkpoint: model build, weight loading (BF16 checkpoint, tied ``lm_head``),
prefill, decode and on-device greedy sampling. The HF
``Granite4VisionForConditionalGeneration`` gives the independent reference.

The tiny checkpoint (``granite4_vision_test_utils.make_tiny_checkpoint``)
has the tensor names, the shard files and the index of the real checkpoint,
the four Granite multipliers of the real config and head_dim 64. Its 10 Q
heads and 2 KV heads give each rank 5 Q heads and 1 KV head at TP 2, as 40 Q
heads and 8 KV heads do at TP 8. The vocabulary (511 ids) does not divide by
the TP size, so the ``lm_head`` pads its shards.
The 37-token prompt prefills in a 128-token bucket, so the prefill KV write
also gets padding slots.

``test_golden_reference_loader`` checks that the golden loader of the
integration test decodes the HF model on text input with a KV cache.

``test_tp2_logits_match_hf`` runs twice: once through the NKI kernels in the
simulator (``NKI_SIMULATOR=1``, the device code path) and once through the
torch fallbacks (``NKI_SIMULATOR=0``).

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). The error of vLLM against FP32 must be at most 5x the BF16
reference error, the default ``max_linf_ratio`` of
``vllm_neuron.accuracy.testing.assert_close_three_way``. The BF16 reference
error has a floor of 1% of the largest FP32 logit.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). The engine core runs
in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are
forked from it, so the registration is in effect where the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/granite4_vision/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from _local_src import src_package
from granite4_vision_test_utils import ARCHITECTURE, make_tiny_checkpoint

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process. The
#   TP workers are still forked from it.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

TP_SIZE = 2
PROMPT = list(range(3, 40))
MAX_TOKENS = 4
TOP_LOGPROBS = 5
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
def tiny_checkpoint_dir(tmp_path_factory):
    """Make a random-weight tiny Granite 4 Vision checkpoint, one time."""
    model_dir = str(tmp_path_factory.mktemp("tiny_granite4_vision"))
    make_tiny_checkpoint(model_dir)
    return model_dir


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=256,
        max_num_batched_tokens=256,
        block_size=128,
        tensor_parallel_size=TP_SIZE,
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
                "num_batched_tokens_buckets": [128, 256],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model_dir: str, tokens: list[int], dtype):
    from transformers import Granite4VisionForConditionalGeneration

    model = Granite4VisionForConditionalGeneration.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    )
    model.eval()
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(PROMPT) - 1
    return logits[start : start + len(tokens)]


def test_tiny_checkpoint_loads_in_hf(tiny_checkpoint_dir):
    """HF loads every tensor of the tiny checkpoint, so its names are the real ones."""
    from transformers import Granite4VisionForConditionalGeneration

    model, info = Granite4VisionForConditionalGeneration.from_pretrained(
        tiny_checkpoint_dir, output_loading_info=True
    )
    assert not info["missing_keys"], info["missing_keys"]
    assert not info["unexpected_keys"], info["unexpected_keys"]
    assert not info["mismatched_keys"], info["mismatched_keys"]
    # The head is tied to the embedding, as in the real checkpoint.
    assert model.lm_head.weight is model.model.language_model.embed_tokens.weight


def test_golden_reference_loader(tiny_checkpoint_dir):
    """The golden loader of the integration test decodes with a KV cache.

    ``get_cached_reference_goldens`` decodes the reference one token at a time
    and passes the ``past_key_values`` of each step to the next one.
    ``load_reference_model`` loads the HF model with the plugin's
    ``init_hf_model`` and gives the first step a cache. The decoded logits must
    equal one forward pass over the prompt and the generated tokens with no
    cache, which holds only when each decode step attends to the prompt.
    """
    from transformers import Granite4VisionForConditionalGeneration

    from granite4_vision_reference import CachedDecodeReference, load_reference_model
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_reference_logits,
    )

    model = load_reference_model(tiny_checkpoint_dir, torch.float32)
    assert isinstance(model, CachedDecodeReference)
    assert isinstance(model.model, Granite4VisionForConditionalGeneration)
    prompt = torch.tensor([PROMPT], dtype=torch.long)
    logits = generate_reference_logits(model, prompt, MAX_TOKENS)
    assert logits.shape == (MAX_TOKENS, 1, 511)
    assert torch.isfinite(logits).all()

    tokens = logits.argmax(dim=-1)[:, 0].tolist()
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens[:-1]], dtype=torch.long)
        full = model.model(input_ids=ids, use_cache=False).logits[0]
    start = len(PROMPT) - 1
    torch.testing.assert_close(
        logits[:, 0], full[start : start + MAX_TOKENS], rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
def test_tp2_logits_match_hf(tiny_checkpoint_dir, nki_simulator):
    """TP 2: the vLLM raw logits must match the HF reference (three-way)."""
    from vllm import SamplingParams

    with _env({**_ENV_OVERRIDES, "NKI_SIMULATOR": nki_simulator}):
        with _llm(tiny_checkpoint_dir) as llm:
            outputs = llm.generate(
                [{"prompt_token_ids": PROMPT}],
                SamplingParams(
                    temperature=0.0,
                    max_tokens=MAX_TOKENS,
                    ignore_eos=True,
                    logprobs=TOP_LOGPROBS,
                ),
            )
    completion = outputs[0].outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"

    ref_fp32 = _hf_teacher_forced_logits(tiny_checkpoint_dir, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(tiny_checkpoint_dir, tokens, torch.bfloat16)

    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        ids = sorted(step_logprobs)
        assert token in ids
        got = torch.tensor([step_logprobs[i].logprob for i in ids])
        fp32 = ref_fp32[step, ids]
        bf16 = ref_bf16[step, ids]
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

        # Greedy token: compare with the FP32 argmax when the margin is larger
        # than the error bound. A smaller margin is a valid tie.
        top2 = torch.topk(ref_fp32[step], 2)
        margin = (top2.values[0] - top2.values[1]).item()
        if margin > 2 * LINF_RATIO * base_err:
            assert token == top2.indices[0].item(), (
                f"Step {step}: vLLM selected token {token}, but the FP32 argmax "
                f"is {top2.indices[0].item()} (margin {margin:.4f})."
            )
