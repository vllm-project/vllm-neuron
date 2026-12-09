# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of BLIP-2 through vLLM in CPU mode.

The test runs the full vLLM pipeline on CPU with a random-weight tiny BLIP-2
checkpoint (``blip2_reference.save_tiny_checkpoint``): registration, the vLLM
BLIP-2 multimodal processor, model construction on the meta device, weight
loading (FP32 checkpoint, BF16 served dtype), the encoder warmup, the image
encoder run of ``embed_multimodal`` into the encoder cache, the prefill with
the image merge, decode and on-device greedy sampling, with the raw logits of
the whole vocabulary (``logprobs_mode="raw_logits"``). The transformers
``Blip2ForConditionalGeneration`` (eager attention) gives the independent
reference.

The tiny geometry keeps the head dimensions of the real model: text
head_dim 80 with 2 heads on each of the 2 ranks (the split of the 32-head
checkpoint at TP 16), and vision head_dim 88 with 1 head on each rank (the
16-head tower at encoder TP 16). The image prompt has 8 image tokens, BOS and
5 text tokens. It is padded to the 128-token prefill bucket (padding slots
-1), and the 8 decode steps cross a KV block boundary (block size 16).

Accuracy rule: the test feeds the vLLM tokens back into transformers in FP32
and in BF16 (teacher forcing). The L-inf error of the vLLM logits against FP32
must be at most 5x the BF16 error. The BF16 error has a floor of 1% of the
largest FP32 logit, about one BF16 ULP at the logit scale.

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and
the TP workers are forked from it, so the registration of the test is in
effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/blip2/test/unit/test_tiny_e2e.py -v -s
"""

import importlib.util
import os
import pathlib
import shutil
import sys

import pytest
import torch

from vllm_neuron import envs


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_blip2_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("blip2_reference")

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the engine core subprocess hangs in CPU
#   mode. In-process mode prevents this. The TP workers still start.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
# - NKI_SIMULATOR=0: every kernel takes its torch path, so the test checks the
#   torch math of the model on CPU.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

TP_SIZE = 2
BUCKET = 128
KV_BLOCK_SIZE = 16
MAX_TOKENS = 8
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01
# BOS, then 5 words of the tiny vocabulary.
IMAGE_PROMPT = [2, 11, 57, 93, 140, 7]
TEXT_PROMPT = [2, 21, 34, 55, 89, 144, 233, 13, 31]

# vLLM's worker message queues reserve this much /dev/shm (sparse) at startup
# and refuse to start with less free space.
MIN_SHM_BYTES = 512 * 1024 * 1024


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
    return _reference.save_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_blip2")))


def _generate(model_dir: str):
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.inputs import TokensPrompt

    ModelRegistry.register_model(
        _reference.ARCHITECTURE, _local_src.load().Blip2ForConditionalGeneration
    )
    n_query = _reference.TINY_NUM_QUERY_TOKENS
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=TP_SIZE,
        dtype="bfloat16",
        max_model_len=BUCKET,
        max_num_batched_tokens=BUCKET,
        max_num_seqs=1,
        block_size=KV_BLOCK_SIZE,
        enforce_eager=True,
        enable_prefix_caching=False,
        num_gpu_blocks_override=32,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async path returns before it computes logprobs.
        async_scheduling=False,
        limit_mm_per_prompt={"image": 1},
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [BUCKET],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            },
            "encoder_neuron_config": {
                "tp_size": TP_SIZE,
                "num_encoder_input_buckets": [n_query],
                "encoder_attention_block_size": n_query,
            },
        },
    )
    vocab_size = _reference.TINY_TEXT["vocab_size"]
    try:
        outputs = llm.generate(
            [
                TokensPrompt(
                    prompt_token_ids=IMAGE_PROMPT,
                    multi_modal_data={"image": _reference.make_image()},
                ),
                TokensPrompt(prompt_token_ids=TEXT_PROMPT),
            ],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=vocab_size,
                detokenize=False,
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
    assert len(outputs) == 2
    return outputs


def _hf_logits(model_dir, prompt_ids, tokens, pixels, dtype):
    model = _reference.load_hf_model(model_dir, dtype)
    if pixels is not None:
        pixels = pixels.to(dtype)
    return _reference.teacher_forced_logits(model, prompt_ids, pixels, tokens)[:, 0]


def _check_three_way(name, completion, ref_fp32, ref_bf16):
    tokens = list(completion.token_ids)
    vocab_size = ref_fp32.shape[-1]
    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        ids = sorted(step_logprobs)
        assert ids == list(range(vocab_size)), (
            f"{name} step {step}: vLLM returned {len(ids)} logits, not {vocab_size}."
        )
        got = torch.tensor([step_logprobs[i].logprob for i in ids])
        assert torch.isfinite(got).all(), f"{name} step {step}: non-finite logits."
        tgt_err = (got - ref_fp32[step]).abs().max().item()
        base_err = max((ref_bf16[step] - ref_fp32[step]).abs().max().item(), base_floor)
        print(
            f"{name} step {step}: token={token} tgt_linf={tgt_err:.5f} "
            f"base_linf={base_err:.5f} ratio={tgt_err / base_err:.2f}"
        )
        assert tgt_err <= LINF_RATIO * base_err, (
            f"{name} step {step}: the vLLM logit error {tgt_err:.5f} is more than "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
        )
        # The greedy token must be the FP32 argmax when the margin is larger
        # than the error bound. A smaller margin is a valid tie.
        top2 = torch.topk(ref_fp32[step], 2)
        margin = (top2.values[0] - top2.values[1]).item()
        if margin > 2 * LINF_RATIO * base_err:
            assert token == top2.indices[0].item(), (
                f"{name} step {step}: vLLM selected token {token}, but the FP32 "
                f"argmax is {top2.indices[0].item()} (margin {margin:.4f})."
            )


@pytest.mark.usefixtures("dist_cleanup")
def test_tp2_image_and_text_logits_match_hf(tiny_checkpoint):
    """The raw vLLM logits of an image prompt and a text prompt match HF."""
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.skip("This test runs in CPU mode (VLLM_NEURON_CPU_MODE=1).")
    if os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free < MIN_SHM_BYTES:
        pytest.skip(
            "vLLM worker queues need at least 512 MiB of free /dev/shm "
            "(for example docker run --shm-size=1g)."
        )

    image_out, text_out = _generate(tiny_checkpoint)
    image_ids = _reference.expand_prompt(
        IMAGE_PROMPT,
        num_query_tokens=_reference.TINY_NUM_QUERY_TOKENS,
        image_token_id=_reference.TINY_IMAGE_TOKEN_ID,
    )
    assert list(image_out.prompt_token_ids) == image_ids, (
        "vLLM did not put the image tokens first. Check the BLIP-2 processor."
    )
    assert list(text_out.prompt_token_ids) == TEXT_PROMPT

    pixels = _reference.pixel_values(tiny_checkpoint, _reference.make_image())
    for name, out, prompt_ids, pix in (
        ("image", image_out, image_ids, pixels),
        ("text", text_out, TEXT_PROMPT, None),
    ):
        completion = out.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), f"{name}: vLLM did not return logprobs for each generated token."
        ref_fp32 = _hf_logits(tiny_checkpoint, prompt_ids, tokens, pix, torch.float32)
        ref_bf16 = _hf_logits(tiny_checkpoint, prompt_ids, tokens, pix, torch.bfloat16)
        _check_three_way(name, completion, ref_fp32, ref_bf16)

    # The image must change the logits: a prompt without the image gives other
    # first-step logits.
    model = _reference.load_hf_model(tiny_checkpoint, torch.float32)
    with torch.no_grad():
        no_image = model.language_model(input_ids=torch.tensor([IMAGE_PROMPT])).logits
    first = torch.tensor(
        [image_out.outputs[0].logprobs[0][i].logprob for i in range(no_image.shape[-1])]
    )
    assert (first - no_image[0, -1]).abs().max() > 0.1
