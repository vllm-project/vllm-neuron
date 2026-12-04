# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Reference helpers of the Mage-VL tests.

The reference is the checkpoint's own HuggingFace code (``trust_remote_code``):
``MageVLForConditionalGeneration`` for the logits, and the image path of
``MageVLProcessor`` for the image inputs (its ``Qwen2VLImageProcessor`` and
the patch positions of ``video_processing_mage_vl.py``). This module also builds the tiny random checkpoint of the
CPU tests and the test picture.

* ``code_dir()``: a directory with the checkpoint's config, tokenizer and code
  files (no weights): ``MAGE_VL_CHECKPOINT_PATH``, or a download of those files
  at ``REVISION``.
* ``resolve_checkpoint_dir()``: the whole checkpoint (about 9.5 GB), for the
  integration test.
* ``compute_goldens()``: the FP32 greedy logits and the target-dtype logits
  teacher-forced along the FP32 tokens, for text and image prompts.
* ``save_tiny_checkpoint()``: a tiny random checkpoint with the real key names
  and the checkpoint's code.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
from types import SimpleNamespace
from typing import Any

import torch

MODEL_ID = "microsoft/Mage-VL"
#: The checkpoint revision that the tests and the READMEs pin.
REVISION = "d88b153285f1633a61b2f693c59c8576693af185"
#: A local snapshot of REVISION overrides the download.
CHECKPOINT_ENV = "MAGE_VL_CHECKPOINT_PATH"
ARCHITECTURE = "MageVLForConditionalGeneration"

IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"

#: The test picture: 448 x 448 pixels give 28 x 28 patches of 16 x 16, which
#: the 2 x 2 merge turns into 196 image tokens.
IMAGE_SIZE = 448
IMAGE_GRID = (1, 28, 28)
NUM_IMAGE_PATCHES = 784
NUM_IMAGE_TOKENS = 196

#: The checkpoint's code files that ``trust_remote_code`` loads.
CODE_FILES = (
    "configuration_mage_vl.py",
    "modeling_mage_vl.py",
    "streammind_gate.py",
    "processing_mage_vl.py",
    "video_processing_mage_vl.py",
)
#: The small files of the checkpoint: config, tokenizer, processor and code.
SMALL_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "model.safetensors.index.json",
) + CODE_FILES


def local_checkpoint_dir() -> str | None:
    """Return the local snapshot that ``MAGE_VL_CHECKPOINT_PATH`` names, or None."""
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path} has no config.json. Point it at a snapshot "
            f"of {MODEL_ID} at revision {REVISION}."
        )
    return path


def code_dir() -> str:
    """Return a directory with the config, tokenizer and code files (no weights)."""
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=SMALL_FILES)


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the whole checkpoint at REVISION."""
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=list(SMALL_FILES) + ["model-*.safetensors"],
    )


def read_config(checkpoint_dir: str | None = None) -> dict[str, Any]:
    """Return the ``config.json`` dict of a checkpoint directory."""
    with open(os.path.join(checkpoint_dir or code_dir(), "config.json")) as f:
        return json.load(f)


def read_weight_map(checkpoint_dir: str | None = None) -> dict[str, str]:
    """Return the tensor name to file map of the checkpoint's safetensors index."""
    path = os.path.join(checkpoint_dir or code_dir(), "model.safetensors.index.json")
    with open(path) as f:
        return json.load(f)["weight_map"]


# ---------------------------------------------------------------------------
# HF reference model and processor
# ---------------------------------------------------------------------------


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the checkpoint's ``MageVLForConditionalGeneration`` on the CPU."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_dir, trust_remote_code=True, dtype=dtype, attn_implementation="eager"
    )
    return model.eval()


def load_processor(checkpoint_dir: str, **kwargs) -> SimpleNamespace:
    """Return the image processor and the tokenizer of the checkpoint.

    The image processor is ``Qwen2VLImageProcessor``, the class that the
    checkpoint's ``MageVLProcessor`` builds from ``preprocessor_config.json``.
    ``kwargs`` go to it, for example ``max_pixels``.
    """
    from transformers import AutoTokenizer, Qwen2VLImageProcessor

    return SimpleNamespace(
        checkpoint_dir=checkpoint_dir,
        image_processor=Qwen2VLImageProcessor.from_pretrained(checkpoint_dir, **kwargs),
        tokenizer=AutoTokenizer.from_pretrained(checkpoint_dir),
    )


def remote_module(checkpoint_dir: str, name: str, class_name: str):
    """Import one code file of the checkpoint, through a class it defines.

    Example:
        >>> modeling = remote_module(path, "modeling_mage_vl", "MageVLModel")  # doctest: +SKIP
    """
    import sys

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cls = get_class_from_dynamic_module(f"{name}.{class_name}", checkpoint_dir)
    return sys.modules[cls.__module__]


def make_image():
    """Draw the 448 x 448 test picture: a red disk, a blue square and a yellow
    triangle above a green strip, on a light ground."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (235, 238, 242))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 330, IMAGE_SIZE, IMAGE_SIZE), fill=(96, 160, 72))
    draw.ellipse((40, 60, 200, 220), fill=(220, 40, 40))
    draw.rectangle((250, 80, 400, 230), fill=(40, 80, 210))
    draw.polygon([(120, 320), (220, 250), (320, 320)], fill=(250, 200, 30))
    return image


def image_digest(image) -> str:
    """Return the SHA-256 of the RGB pixels, for the golden cache key."""
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def image_chat_text(processor, question: str) -> str:
    """Return the chat-template text of one user turn with one image."""
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }
    ]
    return processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def image_item(processor: SimpleNamespace, question: str, image) -> dict[str, Any]:
    """Return the reference inputs of one image prompt.

    The steps are those of the image path of the checkpoint's
    ``MageVLProcessor``: the image processor gives the patches and the grid,
    the one ``<|image_pad|>`` of the chat text becomes one pad per merged
    token, and ``build_patch_positions`` of the checkpoint's
    ``video_processing_mage_vl.py`` gives the patch positions.

    Returns:
        A dict with ``ids`` (the prompt ids with the image tokens expanded),
        ``collapsed_ids`` (the same prompt with one ``<|image_pad|>``, which
        vLLM's processor expands), ``pixel_values``, ``image_grid_thw`` and
        ``patch_positions``.
    """
    tokenizer = processor.tokenizer
    merge = processor.image_processor.merge_size
    text = image_chat_text(processor, question)
    assert text.count(IMAGE_PAD) == 1
    inputs = processor.image_processor(images=[image], return_tensors="pt")
    grid = inputs["image_grid_thw"]
    num_tokens = int(grid.prod()) // merge**2
    video = remote_module(
        processor.checkpoint_dir, "video_processing_mage_vl", "MageVLVideoProcessor"
    )
    return {
        "ids": tokenizer(text.replace(IMAGE_PAD, IMAGE_PAD * num_tokens))["input_ids"],
        "collapsed_ids": tokenizer(text)["input_ids"],
        "pixel_values": inputs["pixel_values"],
        "image_grid_thw": grid,
        "patch_positions": video.build_patch_positions(grid, spatial_merge_size=merge),
    }


def _forward(model, ids: torch.Tensor, start: int, past, item: dict | None):
    """One forward of the HF model with the KV cache; images only on the prefill."""
    kwargs = {}
    if item is not None and start == 0 and item.get("pixel_values") is not None:
        kwargs = {
            "pixel_values": item["pixel_values"],
            "image_grid_thw": item["image_grid_thw"],
            "patch_positions": item["patch_positions"],
        }
    out = model(
        input_ids=ids,
        past_key_values=past,
        use_cache=True,
        cache_position=torch.arange(start, start + ids.shape[1]),
        return_dict=True,
        **kwargs,
    )
    return out.logits[:, -1, :].float(), out.past_key_values


@torch.inference_mode()
def model_logits(
    model, item: dict, steps: int, teacher: list[int] | None = None
) -> torch.Tensor:
    """Return ``[steps, 1, vocab]`` next-token logits of one prompt.

    Without ``teacher`` the model decodes greedily. With it, step ``i + 1``
    feeds ``teacher[i]`` (teacher forcing).
    """
    ids = torch.tensor([item["ids"]], dtype=torch.long)
    logits, past = _forward(model, ids, 0, None, item)
    rows = [logits]
    position = ids.shape[1]
    for step in range(steps - 1):
        token = teacher[step] if teacher is not None else int(logits.argmax(-1))
        logits, past = _forward(model, torch.tensor([[token]]), position, past, None)
        rows.append(logits)
        position += 1
    return torch.stack(rows, dim=0)


def compute_goldens(
    checkpoint_dir: str, items: list[dict], output_length: int, dtype: torch.dtype
) -> dict[str, list]:
    """Return the golden logits of each prompt.

    ``fp32_logits`` is the FP32 greedy run. ``dtype_logits`` runs the model in
    ``dtype``, teacher-forced along the FP32 greedy tokens.

    Returns:
        ``{"input_ids": [[ids]], "fp32_logits": [...], "dtype_logits": [...]}``,
        one entry per prompt, each logits tensor ``[output_length, 1, vocab]``.
    """
    model = load_hf_model(checkpoint_dir, torch.float32)
    fp32 = [model_logits(model, item, output_length) for item in items]
    del model
    gc.collect()
    model = load_hf_model(checkpoint_dir, dtype)
    teacher = [logits.argmax(-1)[:, 0].tolist() for logits in fp32]
    low = [
        model_logits(model, item, output_length, teacher=t)
        for item, t in zip(items, teacher)
    ]
    del model
    gc.collect()
    return {
        "input_ids": [[list(item["ids"])] for item in items],
        "fp32_logits": fp32,
        "dtype_logits": low,
    }


# ---------------------------------------------------------------------------
# Tiny random checkpoint for the CPU tests
# ---------------------------------------------------------------------------

#: 4 Q heads and 2 KV heads of size 128: TP 2 gives each rank 2 Q heads and 1
#: KV head. The intermediate size gives 544 channels per rank at TP 2, which
#: the MLP pads to 640. The vocabulary is the real one, so the checkpoint's
#: tokenizer and special token ids apply.
TINY_TEXT_CONFIG: dict[str, Any] = {
    "hidden_size": 512,
    "intermediate_size": 1088,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 151936,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 4096,
}
#: 4 vision heads of size 32 (2 on each rank at TP 2; 32 is the smallest head
#: size of the 4:6:6 RoPE split), the real 16 x 16 patches of the image
#: processor and the 2 x 2 merge.
TINY_VISION_CONFIG: dict[str, Any] = {
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "patch_size": 16,
    "image_size": 448,
    "spatial_merge_size": 2,
    "temporal_patch_size": 1,
    "out_hidden_size": 512,
    "text_hidden_size": 512,
    "layer_norm_eps": 1e-6,
}


def tiny_config_json(source_dir: str | None = None) -> dict[str, Any]:
    """Return the checkpoint's ``config.json`` with the tiny sizes."""
    config = read_config(source_dir)
    text = config["text_config"]
    text.update(TINY_TEXT_CONFIG)
    text["layer_types"] = ["full_attention"] * TINY_TEXT_CONFIG["num_hidden_layers"]
    text["max_window_layers"] = TINY_TEXT_CONFIG["num_hidden_layers"]
    config["vision_config"].update(TINY_VISION_CONFIG)
    return config


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random BF16 checkpoint with the checkpoint's files to ``path``.

    The tokenizer, image processor, chat template and code files are those of
    the pinned checkpoint. The weights are random, with random LayerNorm and
    RMSNorm scales and biases, so that each part of the model changes the
    output.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    source = code_dir()
    os.makedirs(path, exist_ok=True)
    for name in SMALL_FILES:
        if name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy(os.path.join(source, name), os.path.join(path, name))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(tiny_config_json(source), f, indent=2)

    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(
        config, trust_remote_code=True, dtype=torch.float32
    )
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight") or ".layer_norm" in name or "ln_q" in name:
                if name.endswith("weight"):
                    param.copy_(1.0 + 0.1 * torch.randn(param.shape, generator=gen))
                else:
                    param.copy_(0.1 * torch.randn(param.shape, generator=gen))
            elif name.endswith("layernorm_pre.weight"):
                param.copy_(1.0 + 0.1 * torch.randn(param.shape, generator=gen))
            else:
                param.copy_(0.05 * torch.randn(param.shape, generator=gen))
    model.to(torch.bfloat16).save_pretrained(path, safe_serialization=True)
    # save_pretrained writes the FP32 dtype of the model it built. Keep the
    # checkpoint's config.json with the tiny sizes, which says BF16.
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(tiny_config_json(source), f, indent=2)
    return path


def tiny_state(path: str) -> dict[str, torch.Tensor]:
    """Return the tensors of a tiny checkpoint by name."""
    from safetensors.torch import load_file

    state = {}
    for name in sorted(os.listdir(path)):
        if name.endswith(".safetensors"):
            state.update(load_file(os.path.join(path, name)))
    return state


def attn_metadata(
    num_layers: int,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    max_query_len: int,
) -> dict[str, dict]:
    """Return the attention metadata of one step for every layer.

    ``max_query_len`` above 1 makes a prefill step (one-step prefill, no
    segmented prefill), 1 a decode step.
    """
    meta = {
        "slot_mapping": slot_mapping,
        "block_size": block_size,
        "block_table_tensor": block_table,
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
    }
    return {f"layers.{i}.self_attn": dict(meta) for i in range(num_layers)}
