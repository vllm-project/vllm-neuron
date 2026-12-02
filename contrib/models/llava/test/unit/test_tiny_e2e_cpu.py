# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end requests through vLLM in CPU mode. CPU only.

The test runs the full vLLM pipeline on CPU with a random-weight tiny
checkpoint (``llava_test_utils.save_tiny_checkpoint``: 2 text layers and 3
CLIP layers, the real vocabulary, tokenizer, processor and chat template).
The engine serves two requests in one batch, one with an image and one with
text only:

- the front end treats the registered factory as a multimodal model and runs
  vLLM's LLaVA processor, which expands the ``<image>`` placeholder to 576
  image tokens;
- the runner sizes the on-device encoder cache, warms up the vision encoder
  (with the inputs of ``build_encoder_synthetic_inputs``), and calls
  ``embed_multimodal``, which writes the image features into the cache;
- the prefill graph merges them into the prompt through the encoder slot
  mapping, then the decode steps run with on-device greedy sampling.

The raw logits of the whole vocabulary come back through
``logprobs_mode="raw_logits"``. The HF ``LlavaForConditionalGeneration`` gives
the reference: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing), and compares the three with ``assert_close_three_way``. The
test also checks that vLLM's expanded prompt ids are the HF processor's ids.

The engine runs at TP 1 in a forked worker. With ``NKI_SIMULATOR=1`` the
prefill merge runs the NKI kernel of ``NF.merge_multimodal_embeddings`` in the
simulator. At TP 2 the simulator would get the output of a CPU collective,
which the NKI kernel wrapper does not accept, so ``test_tiny_model_cpu.py``
checks TP 2 (sequence-parallel prefill, encoder DP 2) through the torch paths
instead.

The test registers the architecture with vLLM's ``ModelRegistry`` before it
builds the engine (option 1 in ``contrib/README.md``). The engine core runs in
this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are
forked from it, so the registration is in effect everywhere the model is
built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/llava/test/unit -v
"""

import os
import shutil

import llava_test_utils as utils
import pytest
import torch
from _local_src import src_package

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE,
    reason="This test runs in CPU mode (VLLM_NEURON_CPU_MODE=1).",
)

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

TP = 1
QUESTION = "Describe the picture in one sentence."
TEXT_PROMPT = "The color of the sky is"
MAX_MODEL_LEN = 1024
MAX_TOKENS = 4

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
    path = str(tmp_path_factory.mktemp("tiny_llava_e2e"))
    return utils.save_tiny_checkpoint(path, layout="pinned")


def _generate(model_dir: str, prompts: list):
    from vllm import LLM, ModelRegistry, SamplingParams

    ModelRegistry.register_model(
        utils.ARCHITECTURE, src_package().LlavaForConditionalGeneration
    )
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=TP,
        # Run the worker in a forked process, also at TP 1. An in-process
        # worker would leave vLLM's tensor parallel group set in this process,
        # and the MPExecutor workers that later tests fork from it would then
        # fail.
        distributed_executor_backend="mp",
        dtype="bfloat16",
        # A whole prompt prefills in one step, so segmented prefill is off.
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=2,
        block_size=32,
        enforce_eager=True,
        enable_prefix_caching=False,
        num_gpu_blocks_override=128,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async path returns before it computes logprobs.
        async_scheduling=False,
        limit_mm_per_prompt={"image": 1},
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [2],
                "on_device_sampling_config": {"all_greedy": True},
            },
            "encoder_neuron_config": {
                "num_encoder_input_buckets": [utils.NUM_IMAGE_TOKENS],
                "encoder_attention_block_size": utils.NUM_IMAGE_TOKENS,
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


def _hf_teacher_forced_logits(model_dir, ids, pixel_values, tokens, dtype):
    """Return the HF logits that select each generated token, ``[n, vocab]``.

    The HF model uses eager attention, which rounds the attention weights to
    BF16 before the product with the values, as the torch paths of the
    plugin's attention functions do on CPU.
    """
    model = utils.load_hf_model(model_dir, dtype, "eager")
    kwargs = {}
    if pixel_values is not None:
        kwargs["pixel_values"] = pixel_values.to(dtype)
    with torch.no_grad():
        full = torch.tensor([ids + tokens], dtype=torch.long)
        logits = model(input_ids=full, **kwargs).logits[0].float()
    start = len(ids) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.usefixtures("dist_cleanup")
def test_image_and_text_requests_match_hf(tiny_checkpoint):
    """An image request and a text request through vLLM give the HF logits."""
    from vllm.inputs import TokensPrompt

    if os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free < MIN_SHM_BYTES:
        pytest.skip(
            "vLLM worker queues need at least 512 MiB of free /dev/shm "
            "(for example docker run --shm-size=1g)."
        )

    processor = utils.load_processor(tiny_checkpoint)
    image = utils.make_image()
    image_item = utils.encode_image_prompt(processor, QUESTION, image)
    assert image_item["ids"].count(utils.IMAGE_TOKEN_ID) == utils.NUM_IMAGE_TOKENS
    text_ids = processor.tokenizer(TEXT_PROMPT)["input_ids"]
    assert text_ids[0] == processor.tokenizer.bos_token_id

    outputs = _generate(
        tiny_checkpoint,
        [
            TokensPrompt(
                prompt_token_ids=utils.collapse_image_runs(image_item["ids"]),
                multi_modal_data={"image": image},
            ),
            TokensPrompt(prompt_token_ids=text_ids),
        ],
    )
    assert list(outputs[0].prompt_token_ids) == image_item["ids"], (
        "vLLM expanded the image placeholder to other prompt ids than the HF processor."
    )
    assert list(outputs[1].prompt_token_ids) == text_ids

    cases = [
        ("image", image_item["ids"], image_item["pixel_values"], outputs[0]),
        ("text", text_ids, None, outputs[1]),
    ]
    for name, ids, pixel_values, output in cases:
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None
        assert len(completion.logprobs) == len(tokens)

        ref = {
            dtype: _hf_teacher_forced_logits(
                tiny_checkpoint, ids, pixel_values, tokens, dtype
            )
            for dtype in (torch.float32, torch.bfloat16)
        }
        vocab_size = ref[torch.float32].shape[-1]
        got = []
        for step, step_logprobs in enumerate(completion.logprobs):
            vocab_ids = sorted(step_logprobs)
            assert vocab_ids == list(range(vocab_size)), (
                f"{name} step {step}: vLLM returned {len(vocab_ids)} logits, not "
                f"{vocab_size}."
            )
            row = torch.tensor([step_logprobs[i].logprob for i in vocab_ids])
            assert torch.isfinite(row).all(), f"{name} step {step}: non-finite logits."
            got.append(row)
        # Greedy decoding: each token is the argmax of the logits of its step.
        assert [int(row.argmax()) for row in got] == tokens

        assert_close_three_way(
            list(ref[torch.float32]),
            list(ref[torch.bfloat16]),
            got,
            name=f"tiny_e2e_{name}_tp{TP}",
        )
