# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end requests through vLLM in CPU mode. CPU only.

The test runs the full vLLM pipeline on CPU with a random-weight tiny
checkpoint (``paddleocr_vl_reference.save_tiny_checkpoint``: 2 text layers and
2 vision layers with the head geometry of PaddleOCR-VL-1.6, the real
vocabulary, tokenizer and processor). One batch holds two requests:

1. An OCR chat request with an image. The front end treats the registered
   factory as a multimodal model and runs vLLM's PaddleOCR-VL processor, which
   expands the image placeholder. The runner sizes the on-device encoder
   cache, warms up the vision encoder, and calls ``embed_multimodal``, which
   writes the projected image rows into the cache. The runner computes the
   M-RoPE positions through ``get_mrope_input_positions``, and the prefill
   graph merges the image rows into the prompt through the encoder slot
   mapping.
2. The text prompt ``"The color of the sky is"``.

Then the decode steps run with on-device greedy sampling. The raw logits of
the whole vocabulary come back through ``logprobs_mode="raw_logits"``. The HF
``PaddleOCRVLForConditionalGeneration`` gives the reference: the test feeds
the vLLM tokens back into HF in FP32 and in BF16 (teacher forcing). The L-inf
error of the vLLM logits against FP32 must be at most 5x the HF BF16 error,
with a floor of 1% of the largest FP32 logit. The test also checks that vLLM's
expanded prompt ids are the HF processor's ids.

The image is the test page, resized to 448 x 308 pixels: 32 x 22 = 704
patches in one 1024-row encoder block, and 176 image tokens. The engine runs
at TP 1: one rank with the 16 Q heads and 2 KV heads of the text decoder and
the 16 vision heads.

The test registers the architecture with vLLM's ``ModelRegistry`` before it
builds the engine (option 1 in ``contrib/README.md``). The engine core runs in
this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP worker is
forked from it, so the registration is in effect everywhere the model is
built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/paddleocr_vl/test/unit -v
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
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_paddleocr_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("paddleocr_vl_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs in CPU mode (VLLM_NEURON_CPU_MODE=1).",
    ),
]

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the engine core subprocess hangs in CPU
#   mode. In-process mode prevents this. The TP worker still starts.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   needs a concrete platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

TP = 1
IMAGE_SIZE = (448, 308)  # width x height, multiples of 28
IMAGE_TOKENS = (448 // 28) * (308 // 28)
TEXT_PROMPT = "The color of the sky is"
VISION_BLOCK = 1024
MAX_MODEL_LEN = 512
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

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


def _generate(model_dir: str, prompts: list):
    from vllm import LLM, ModelRegistry, SamplingParams

    ModelRegistry.register_model(
        _reference.ARCHITECTURE, _local_src.load().PaddleOCRVLForConditionalGeneration
    )
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=TP,
        # Run the worker in a forked process, also at TP 1. An in-process
        # worker would leave vLLM's tensor parallel group set in this process,
        # and the MPExecutor workers that later tests fork from it would then
        # fail ("tensor model parallel group is already initialized").
        distributed_executor_backend="mp",
        dtype="bfloat16",
        # Each prompt prefills in one step, so segmented prefill is off.
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=len(prompts),
        block_size=32,
        enforce_eager=True,
        enable_prefix_caching=False,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async path returns before it computes logprobs.
        async_scheduling=False,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs={"max_pixels": _reference.MAX_PIXELS},
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [len(prompts)],
                "on_device_sampling_config": {"all_greedy": True},
            },
            "encoder_neuron_config": {
                "num_encoder_input_buckets": [VISION_BLOCK],
                "encoder_attention_block_size": VISION_BLOCK,
            },
        },
    )
    try:
        outputs = llm.generate(
            prompts,
            SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=-1
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
    assert len(outputs) == len(prompts)
    return outputs


def _hf_teacher_forced_logits(model_dir, inputs, tokens, dtype):
    """Run HF on the prompt plus the vLLM tokens. Return the selecting rows."""
    model = _reference.load_hf_model(model_dir, dtype)
    prompt_ids = inputs["input_ids"][0].tolist()
    ids = torch.tensor([prompt_ids + tokens], dtype=torch.long)
    kwargs = {}
    if "pixel_values" in inputs:
        type_ids = inputs["mm_token_type_ids"]
        kwargs = {
            "pixel_values": inputs["pixel_values"].to(dtype),
            "image_grid_thw": inputs["image_grid_thw"],
            "mm_token_type_ids": torch.cat(
                [type_ids, torch.zeros(1, len(tokens), dtype=type_ids.dtype)], dim=1
            ),
        }
    with torch.no_grad():
        logits = model(input_ids=ids, **kwargs).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt_ids) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.usefixtures("dist_cleanup")
def test_image_and_text_requests_match_hf(tiny_checkpoint):
    """An OCR image request and a text request through vLLM give the HF logits."""
    from vllm.inputs import TokensPrompt

    if os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free < MIN_SHM_BYTES:
        pytest.skip(
            "vLLM worker queues need at least 512 MiB of free /dev/shm "
            "(for example docker run --shm-size=1g)."
        )

    processor = _reference.load_processor(tiny_checkpoint)
    image = _reference.make_ocr_image().resize(IMAGE_SIZE)
    image_inputs = _reference.chat_inputs(processor, _reference.OCR_INSTRUCTION, image)
    text_inputs = _reference.text_inputs(processor.tokenizer, TEXT_PROMPT)
    image_ids = image_inputs["input_ids"][0].tolist()
    assert image_ids.count(_reference.IMAGE_TOKEN_ID) == IMAGE_TOKENS
    prompts = [
        TokensPrompt(
            prompt_token_ids=_reference.collapse_image_runs(image_ids),
            multi_modal_data={"image": image},
        ),
        TokensPrompt(prompt_token_ids=text_inputs["input_ids"][0].tolist()),
    ]

    outputs = _generate(tiny_checkpoint, prompts)
    for inputs, output in zip((image_inputs, text_inputs), outputs):
        assert list(output.prompt_token_ids) == inputs["input_ids"][0].tolist(), (
            "vLLM's prompt ids differ from the HF processor ids."
        )
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None
        assert len(completion.logprobs) == len(tokens)

        ref = {
            dtype: _hf_teacher_forced_logits(tiny_checkpoint, inputs, tokens, dtype)
            for dtype in (torch.float32, torch.bfloat16)
        }
        ref_fp32, ref_bf16 = ref[torch.float32], ref[torch.bfloat16]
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
            base_err = max(
                (ref_bf16[step] - ref_fp32[step]).abs().max().item(), base_floor
            )
            print(
                f"step {step}: token={token} tgt_linf={tgt_err:.5f} "
                f"base_linf={base_err:.5f} ratio={tgt_err / base_err:.2f}"
            )
            assert tgt_err <= LINF_RATIO * base_err, (
                f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
                f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
            )
