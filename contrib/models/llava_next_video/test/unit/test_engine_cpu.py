# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""A tiny checkpoint served through the vLLM engine in CPU mode (TP 2). CPU only.

The test builds a vLLM ``LLM(...)`` engine with ``VLLM_NEURON_CPU_MODE=1``,
the factory of this folder, and the engine arguments of the integration test
at a smaller scale: the tiny random checkpoint of
``llava_next_video_reference.save_tiny_checkpoint``, the tokenizer and the
processor files of the pinned checkpoint, and a video processor config with
the 112-pixel frames of the tiny vision tower. This covers the path from vLLM
to the model that ``test_tiny_model_cpu.py`` does not take:

- vLLM's LLaVA-NeXT-Video processor, which expands the one ``<video>`` token
  of the prompt to 16 tokens per frame and gives the model
  ``pixel_values_videos``;
- the Neuron platform and the model runner: the encoder config, the
  on-device encoder cache, the ``embed_multimodal`` call and the encoder slot
  mapping of the prefill;
- a text prompt and a video prompt in one batch, and the full-vocabulary raw
  logits of the logit test.

The logits of each generated step must match the HF model along the tokens
that the engine generated (FP32 and BF16 references, three-way).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/llava_next_video/test/unit -v
"""

import importlib.util
import json
import os
import pathlib
import shutil
import sys

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_llava_next_video_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("llava_next_video_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the vLLM engine in CPU mode (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 2
VOCAB = _reference.TINY_TEXT_CONFIG["vocab_size"]
FRAME = _reference.TINY_VISION_CONFIG["image_size"]
NUM_FRAMES = 4
#: 64 patches per frame. The bucket holds the 4 frames of the video.
ENCODER_NEURON_CONFIG = {
    "num_encoder_input_buckets": [NUM_FRAMES * 64],
    "encoder_attention_block_size": 64,
    "tp_size": TP,
}
MAX_MODEL_LEN = 256
OUTPUT_LENGTH = 4
TEXT_PROMPT = "The color of the sky is"
#: The files of the pinned checkpoint that the engine reads, besides the
#: config, the weights and the video processor config.
CHECKPOINT_FILES = [
    "added_tokens.json",
    "chat_template.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
]


@pytest.fixture(scope="module")
def tiny_engine_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_llava_next_video_engine"))
    _reference.save_tiny_checkpoint(path)
    source = _reference.config_dir()
    for name in CHECKPOINT_FILES:
        shutil.copy(os.path.join(source, name), os.path.join(path, name))
    # The video and image processors of the pinned checkpoint, at the frame
    # size of the tiny vision tower.
    for name in ("video_preprocessor_config.json", "preprocessor_config.json"):
        with open(os.path.join(source, name)) as f:
            config = json.load(f)
        config["crop_size"] = {"height": FRAME, "width": FRAME}
        config["size"] = {"shortest_edge": FRAME}
        with open(os.path.join(path, name), "w") as f:
            json.dump(config, f)
    return path


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entry of the architecture after a test."""
    from vllm import ModelRegistry

    arch = _reference.ARCHITECTURE
    saved = ModelRegistry.models.get(arch)
    yield arch
    if saved is None:
        ModelRegistry.models.pop(arch, None)
    else:
        ModelRegistry.models[arch] = saved


def _logit_rows(completion) -> list[torch.Tensor]:
    rows = []
    for logprob_dict in completion.logprobs:
        assert len(logprob_dict) >= VOCAB
        row = torch.full((VOCAB,), -float("inf"))
        ids = torch.tensor(list(logprob_dict.keys()))
        values = torch.tensor([lp.logprob for lp in logprob_dict.values()])
        keep = ids < VOCAB
        row[ids[keep]] = values[keep]
        rows.append(row)
    return rows


@pytest.mark.timeout(1800)
def test_engine_text_and_video_logits_match_hf(
    tiny_engine_checkpoint, restore_registry, dist_cleanup, monkeypatch
):
    """The engine's per-step logits match HF along the generated tokens."""
    from transformers import AutoProcessor, AutoTokenizer
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.inputs import TokensPrompt

    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork") != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            "Unset VLLM_WORKER_MULTIPROC_METHOD."
        )
    ModelRegistry.register_model(
        restore_registry, _local_src.load().LlavaNextVideoForConditionalGeneration
    )
    # The engine core is a fork of this process. At startup it runs the video
    # processor on a dummy video, and with more than one OpenMP thread that
    # run hung in libgomp in the fork. One thread keeps it out of OpenMP.
    monkeypatch.setenv("OMP_NUM_THREADS", "1")

    tokenizer = AutoTokenizer.from_pretrained(tiny_engine_checkpoint)
    processor = AutoProcessor.from_pretrained(tiny_engine_checkpoint)
    video = _reference.make_video(NUM_FRAMES, FRAME)
    pixels, hf_video_ids = _reference.processor_pixels(processor, video)
    video_token_id = _reference.TINY_TOKEN_IDS["video_token_index"]
    collapsed_ids, video_ids = _reference.video_prompt_ids(
        tokenizer, video_token_id, NUM_FRAMES * 16
    )
    assert hf_video_ids == video_ids
    text_ids = tokenizer(TEXT_PROMPT)["input_ids"]

    llm = LLM(
        model=tiny_engine_checkpoint,
        tensor_parallel_size=TP,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=2,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        limit_mm_per_prompt={"video": 1},
        additional_config={
            "logical_nc_config": 1,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [2],
            },
            "encoder_neuron_config": dict(ENCODER_NEURON_CONFIG),
        },
    )
    try:
        assert llm.llm_engine.model_config.multimodal_config is not None
        outputs = llm.generate(
            [
                TokensPrompt(prompt_token_ids=text_ids),
                TokensPrompt(
                    prompt_token_ids=collapsed_ids, multi_modal_data={"video": video}
                ),
            ],
            SamplingParams(
                temperature=0,
                max_tokens=OUTPUT_LENGTH,
                ignore_eos=True,
                logprobs=VOCAB,
                detokenize=False,
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    # vLLM expands the <video> token to the ids of the HF processor.
    assert list(outputs[0].prompt_token_ids) == text_ids
    assert list(outputs[1].prompt_token_ids) == video_ids
    ours, generated = [], []
    for output in outputs:
        completion = output.outputs[0]
        assert len(completion.token_ids) == OUTPUT_LENGTH
        generated.append(list(completion.token_ids))
        ours += _logit_rows(completion)

    # HF logits along the engine's own tokens: the step-k logits come from the
    # prompt and the first k generated tokens.
    reference = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = _reference.load_hf_model(tiny_engine_checkpoint, dtype)
        rows = []
        for ids, tokens, pixel_values in (
            (text_ids, generated[0], None),
            (video_ids, generated[1], pixels),
        ):
            seq = torch.tensor([ids + tokens[:-1]])
            kwargs = {}
            if pixel_values is not None:
                kwargs["pixel_values_videos"] = pixel_values.to(dtype)
            with torch.no_grad():
                logits = model(input_ids=seq, use_cache=False, **kwargs).logits[0]
            rows += [logits[len(ids) - 1 + k].float() for k in range(OUTPUT_LENGTH)]
        reference[dtype] = rows
        del model

    assert_close_three_way(
        reference[torch.float32],
        reference[torch.bfloat16],
        ours,
        name="tiny/engine_text_and_video",
    )
