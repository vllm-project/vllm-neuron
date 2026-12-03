# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end OCR request through vLLM in CPU mode. CPU only.

The test runs the full vLLM pipeline on CPU with a random-weight tiny
checkpoint (``dots_ocr_reference.save_tiny_checkpoint``: 2 text layers and 2
vision layers, the real vocabulary, tokenizer, processor and remote config
code). One request carries an image:

- vLLM parses ``config.json`` with the checkpoint's remote config code
  (``trust_remote_code=True``), treats the registered factory as a multimodal
  model and runs vLLM's dots.ocr processor, which expands the ``<|imgpad|>``
  placeholder;
- the runner sizes the on-device encoder cache, warms up the vision tower,
  and calls ``embed_multimodal``, which writes the merged image tokens into
  the cache;
- the prefill graph merges them into the prompt through the encoder slot
  mapping, then the decode steps run with on-device greedy sampling.

The raw logits of the whole vocabulary come back through
``logprobs_mode="raw_logits"``. The HF reference (``Qwen2ForCausalLM`` and
the remote-code vision tower) gives the logits of the vLLM tokens, fed back in
FP32 and in BF16 (teacher forcing). The L-inf error of the vLLM logits
against FP32 must be at most 5x the HF BF16 error, with a floor of 1% of the
largest FP32 logit. The test also checks that vLLM's expanded prompt ids are
the HF prompt ids.

The image is the test page, resized to 224 x 280 pixels: 16 x 20 = 320
patches in one 384-row encoder block, and 80 image tokens. The engine runs at
TP 1 and LNC 1. The test sets the LNC degree itself, in the environment and in
``additional_config``, so the result does not depend on the
``NEURON_LOGICAL_NC_CONFIG`` of the host.

The test registers the architecture with vLLM's ``ModelRegistry`` before it
builds the engine (option 1 in ``contrib/README.md``). The engine core runs in
this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP worker is
forked from it, so the registration is in effect everywhere the model is
built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/dots_ocr/test/unit -v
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
    name = "contrib_dots_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("dots_ocr_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs in CPU mode (VLLM_NEURON_CPU_MODE=1).",
    ),
]

# The LNC degree of the engine: LNC 1, the degree of the device configuration
# in the README. The environment of a trn2 instance can set
# NEURON_LOGICAL_NC_CONFIG=2, and the NKI kernels then run in the simulator at a
# launch grid of 2; this test does not cover that degree. The test sets the
# degree in the environment, which the forked worker inherits, and in
# additional_config, as the serve command does.
LOGICAL_NC_CONFIG = 1

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the engine core subprocess hangs in CPU
#   mode. In-process mode prevents this. The TP worker still starts.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   needs a concrete platform target.
# - NEURON_LOGICAL_NC_CONFIG: LOGICAL_NC_CONFIG, whatever the host sets. The
#   fixture restores the value of the host at teardown.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
    "NEURON_LOGICAL_NC_CONFIG": str(LOGICAL_NC_CONFIG),
}

TP = 1
IMAGE_SIZE = (224, 280)  # width x height, multiples of 28
VISION_BLOCK = 384
MAX_PIXELS = VISION_BLOCK * 14 * 14
MAX_MODEL_LEN = 256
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


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_dots_ocr_e2e"))
    return _reference.save_tiny_checkpoint(path)


def _generate(model_dir: str, prompt_ids: list[int], image):
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.inputs import TokensPrompt

    ModelRegistry.register_model(
        _reference.ARCHITECTURE, _local_src.load().DotsOCRForCausalLM
    )
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=TP,
        # Run the worker in a forked process, also at TP 1. An in-process
        # worker would leave vLLM's tensor parallel group set in this process,
        # and the MPExecutor workers that later tests fork from it would then
        # fail ("tensor model parallel group is already initialized").
        distributed_executor_backend="mp",
        trust_remote_code=True,
        dtype="bfloat16",
        # The prompt prefills in one step, so segmented prefill is off.
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=1,
        block_size=32,
        enforce_eager=True,
        enable_prefix_caching=False,
        num_gpu_blocks_override=32,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async path returns before it computes logprobs.
        async_scheduling=False,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs={"max_pixels": MAX_PIXELS},
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            },
            "encoder_neuron_config": {
                "num_encoder_input_buckets": [VISION_BLOCK],
                "encoder_attention_block_size": VISION_BLOCK,
                "tp_size": TP,
            },
        },
    )
    try:
        prompt = TokensPrompt(
            prompt_token_ids=_reference.collapse_image_runs(prompt_ids),
            multi_modal_data={"image": image},
        )
        outputs = llm.generate(
            [prompt],
            SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=-1
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
    assert len(outputs) == 1
    return outputs[0]


def _hf_teacher_forced_logits(model_dir, prompt_ids, tokens, pixel_values, grid, dtype):
    embeds = _reference.reference_image_embeds(model_dir, dtype, pixel_values, grid)
    model = _reference.load_reference_text_model(model_dir, dtype)
    logits = _reference.reference_logits(model, prompt_ids + tokens, embeds)
    # Row i gives the logits that select generated token i.
    start = len(prompt_ids) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.timeout(3600)
def test_ocr_request_matches_hf(tiny_checkpoint):
    """An image request through vLLM gives the HF logits (three-way)."""
    from transformers import AutoTokenizer

    if os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free < MIN_SHM_BYTES:
        pytest.skip(
            "vLLM worker queues need at least 512 MiB of free /dev/shm "
            "(for example docker run --shm-size=1g)."
        )

    image = _reference.make_page_image().resize(IMAGE_SIZE)
    pixel_values, grid = _reference.reference_pixel_values(
        tiny_checkpoint, image, max_pixels=MAX_PIXELS
    )
    tokenizer = AutoTokenizer.from_pretrained(tiny_checkpoint)
    prompt_ids = _reference.image_prompt_ids(
        tiny_checkpoint, tokenizer, _reference.image_tokens(image), "Read the text."
    )

    output = _generate(tiny_checkpoint, prompt_ids, image)
    assert list(output.prompt_token_ids) == prompt_ids, (
        "vLLM expanded the image placeholder to other prompt ids than the HF prompt."
    )
    completion = output.outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token."

    ref = {
        dtype: _hf_teacher_forced_logits(
            tiny_checkpoint, prompt_ids, tokens, pixel_values, grid, dtype
        )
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
        base_err = max((ref_bf16[step] - ref_fp32[step]).abs().max().item(), base_floor)
        print(
            f"step {step}: token={token} tgt_linf={tgt_err:.5f} "
            f"base_linf={base_err:.5f} ratio={tgt_err / base_err:.2f}"
        )
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
        )
