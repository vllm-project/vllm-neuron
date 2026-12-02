# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the LLaVA-NeXT tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference: ``transformers`` ``LlavaNextForConditionalGeneration``
  and ``LlavaNextProcessor``. This module does not use the model code in
  ``src/``.
- The test image: a picture drawn in code, so that the folder needs no binary
  asset, and the chat prompt that asks the model to describe it.
- A tiny random checkpoint with the key layout of the pinned checkpoint, for
  the CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os

import torch

MODEL_ID = "llava-hf/llava-v1.6-mistral-7b-hf"
# The HF revision that the tests and the README pin.
REVISION = "2424fdd47412fccc66d91719126b420e9fbd7065"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "LLAVA_NEXT_CHECKPOINT_PATH"

ARCHITECTURE = "LlavaNextForConditionalGeneration"
# The key prefixes of the checkpoint.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"
HF_VISION_PREFIX = "vision_tower.vision_model"
HF_PROJECTOR_PREFIX = "multi_modal_projector"
HF_IMAGE_NEWLINE_KEY = "image_newline"

IMAGE_TOKEN_ID = 32000
BOS_TOKEN_ID = 1

# The tokenizer, processor and chat template files, which the tiny checkpoint
# reuses.
PROCESSOR_FILES = (
    "added_tokens.json",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
)

#: The ``config.json`` of the checkpoint at REVISION.
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "ignore_index": -100,
    "image_grid_pinpoints": [
        [336, 672],
        [672, 336],
        [672, 672],
        [1008, 336],
        [336, 1008],
    ],
    "image_token_index": IMAGE_TOKEN_ID,
    "model_type": "llava_next",
    "projector_hidden_act": "gelu",
    "text_config": {
        "_name_or_path": "mistralai/Mistral-7B-Instruct-v0.2",
        "architectures": ["MistralForCausalLM"],
        "intermediate_size": 14336,
        "max_position_embeddings": 32768,
        "model_type": "mistral",
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_theta": 1000000.0,
        "sliding_window": None,
        "vocab_size": 32064,
    },
    "torch_dtype": "float16",
    "transformers_version": "4.39.0.dev0",
    "use_image_newline_parameter": True,
    "vision_config": {
        "hidden_size": 1024,
        "image_size": 336,
        "intermediate_size": 4096,
        "model_type": "clip_vision_model",
        "num_attention_heads": 16,
        "num_hidden_layers": 24,
        "patch_size": 14,
        "projection_dim": 768,
        "vocab_size": 32000,
    },
    "vision_feature_layer": -2,
    "vision_feature_select_strategy": "default",
    "vocab_size": 32064,
}


# ============================================================================
# Checkpoint access
# ============================================================================


def local_checkpoint_dir() -> str | None:
    """Return the local snapshot of ``CHECKPOINT_ENV``, or None when it is unset."""
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "model.safetensors.index.json")):
        raise RuntimeError(
            f"{CHECKPOINT_ENV}={path} has no model.safetensors.index.json. Point "
            f"it to a snapshot of {MODEL_ID} at revision {REVISION}."
        )
    return path


def checkpoint_file(name: str) -> str:
    """Return the local path of one small checkpoint file, such as config.json."""
    local = local_checkpoint_dir()
    if local is not None:
        return os.path.join(local, name)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_ID, name, revision=REVISION)


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the configs, tokenizer and weights of REVISION.

    Without ``LLAVA_NEXT_CHECKPOINT_PATH``, this downloads REVISION (about
    15 GB) from the HuggingFace Hub.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
    )


def resolve_processor_dir() -> str:
    """Return a local directory with the config, tokenizer and processor files."""
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=["config.json", *PROCESSOR_FILES]
    )


def read_config(checkpoint_dir: str) -> dict:
    """Return the ``config.json`` of a checkpoint directory as a dict."""
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


def weight_map_keys() -> set[str]:
    """Return the tensor names of the pinned checkpoint (from its index file)."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return set(json.load(f)["weight_map"])


def safetensors_keys(checkpoint_dir: str) -> set[str]:
    """Return the tensor names of a single-file checkpoint (header read only)."""
    from safetensors import safe_open

    with safe_open(os.path.join(checkpoint_dir, "model.safetensors"), "pt") as f:
        return set(f.keys())


def read_tensors(checkpoint_dir: str, names: list[str]) -> dict:
    """Read the named tensors of a single-file checkpoint on CPU, as stored."""
    from safetensors import safe_open

    out = {}
    with safe_open(os.path.join(checkpoint_dir, "model.safetensors"), "pt") as f:
        for name in names:
            out[name] = f.get_tensor(name)
    return out


# ============================================================================
# HF reference
# ============================================================================


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the HF LLaVA-NeXT model of a checkpoint directory on CPU, in eval mode.

    The model loads straight from the float16 checkpoint in ``dtype``.
    """
    from transformers import LlavaNextForConditionalGeneration

    model = LlavaNextForConditionalGeneration.from_pretrained(
        checkpoint_dir, dtype=dtype, attn_implementation="sdpa"
    )
    return model.eval()


def load_processor(checkpoint_dir: str):
    """Return the HF ``LlavaNextProcessor`` of a checkpoint directory."""
    from transformers import LlavaNextProcessor

    return LlavaNextProcessor.from_pretrained(checkpoint_dir)


def chat_text(processor, question: str) -> str:
    """Return the chat-template text of one user turn with one image."""
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }
    ]
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def encode_image_prompt(processor, question: str, image) -> dict:
    """Run the HF processor on one chat turn with one image.

    Returns:
        A dict with ``ids`` (the prompt ids with the expanded image tokens),
        ``pixel_values`` (``[1, crops, 3, 336, 336]``, float32) and
        ``image_sizes`` (``[1, 2]``, height and width).
    """
    out = processor(
        text=[chat_text(processor, question)], images=[image], return_tensors="pt"
    )
    return {
        "ids": out["input_ids"][0].tolist(),
        "pixel_values": out["pixel_values"].to(torch.float32),
        "image_sizes": out["image_sizes"],
    }


def collapse_image_runs(ids: list[int]) -> list[int]:
    """Collapse each run of image tokens to one image token.

    The HF processor expands one ``<image>`` into one contiguous run of
    ``IMAGE_TOKEN_ID``. The ``image_newline`` positions use the same id, so one
    image gives one run. vLLM expands the placeholder again.

    Example:
        >>> collapse_image_runs([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2])
        [1, 32000, 2]
    """
    out: list[int] = []
    for t in ids:
        if t == IMAGE_TOKEN_ID and out and out[-1] == IMAGE_TOKEN_ID:
            continue
        out.append(t)
    return out


def hf_logits(
    model,
    ids: list[int],
    output_length: int,
    pixel_values: torch.Tensor | None = None,
    image_sizes: torch.Tensor | None = None,
    teacher: list[int] | None = None,
) -> torch.Tensor:
    """Run a prompt through the HF model with its KV cache.

    The model generates ``output_length`` tokens greedily, or follows
    ``teacher`` (teacher forcing). The pixel values go to the prefill step.

    Returns:
        ``[output_length, 1, vocab]`` float32 logits: row ``i`` selects
        generated token ``i``.
    """
    dtype = next(model.parameters()).dtype
    kwargs = {}
    if pixel_values is not None:
        kwargs = {"pixel_values": pixel_values.to(dtype), "image_sizes": image_sizes}
    input_ids = torch.tensor([ids], dtype=torch.long)
    mask = torch.ones_like(input_ids)
    logits = []
    with torch.inference_mode():
        out = model(
            input_ids=input_ids,
            attention_mask=mask,
            use_cache=True,
            return_dict=True,
            **kwargs,
        )
        for step in range(output_length):
            step_logits = out.logits[:, -1, :].float()
            logits.append(step_logits)
            if step == output_length - 1:
                break
            if teacher is not None:
                token = torch.tensor([[teacher[step]]], dtype=torch.long)
            else:
                token = step_logits.argmax(dim=-1, keepdim=True)
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            out = model(
                input_ids=token,
                attention_mask=mask,
                past_key_values=out.past_key_values,
                use_cache=True,
                return_dict=True,
            )
    return torch.stack(logits, dim=0)


def compute_goldens(
    model_checkpoint: str, dtype: torch.dtype, output_length: int, items: list[dict]
) -> dict:
    """Compute the FP32 greedy logits and the teacher-forced ``dtype`` logits.

    Args:
        model_checkpoint: The checkpoint directory.
        dtype: The serving dtype of the engine.
        output_length: Generated tokens per prompt.
        items: One dict per prompt with ``ids`` and, for an image prompt,
            ``pixel_values`` and ``image_sizes``.

    Returns:
        The ``get_cached_reference_goldens`` dict: ``input_ids`` (one
        ``[[ids]]`` per prompt), ``fp32_logits`` and ``dtype_logits`` (one
        ``[output_length, 1, vocab]`` tensor per prompt).
    """

    def run(pass_dtype, teachers):
        model = load_hf_model(model_checkpoint, pass_dtype)
        out = [
            hf_logits(
                model,
                item["ids"],
                output_length,
                item.get("pixel_values"),
                item.get("image_sizes"),
                None if teachers is None else teachers[i],
            )
            for i, item in enumerate(items)
        ]
        del model
        gc.collect()
        return out

    fp32_logits = run(torch.float32, None)
    teachers = [logits.argmax(dim=-1)[:, 0].tolist() for logits in fp32_logits]
    dtype_logits = run(dtype, teachers)
    return {
        "input_ids": [[list(item["ids"])] for item in items],
        "fp32_logits": fp32_logits,
        "dtype_logits": dtype_logits,
    }


# ============================================================================
# Test image
# ============================================================================


def make_image(width: int = 640, height: int = 480):
    """Draw the test picture: a house, a tree and the sun over a field.

    The picture uses no font, so it does not depend on the fonts of the host.
    ``image_digest`` keys the goldens to the pixels.
    """
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)
    horizon = int(height * 0.62)
    for y in range(height):
        if y < horizon:
            t = y / horizon
            color = (int(90 + 80 * t), int(150 + 60 * t), 235)
        else:
            t = (y - horizon) / max(height - horizon, 1)
            color = (int(70 - 30 * t), int(160 - 50 * t), int(60 - 20 * t))
        draw.line([(0, y), (width, y)], fill=color)
    s = width / 640
    draw.ellipse([520 * s, 40 * s, 600 * s, 120 * s], fill=(255, 215, 0))
    draw.rectangle([150 * s, 200 * s, 330 * s, 340 * s], fill=(200, 40, 40))
    draw.polygon(
        [(130 * s, 205 * s), (240 * s, 120 * s), (350 * s, 205 * s)],
        fill=(110, 60, 30),
    )
    draw.rectangle([220 * s, 270 * s, 260 * s, 340 * s], fill=(80, 50, 20))
    draw.rectangle([170 * s, 225 * s, 205 * s, 260 * s], fill=(180, 220, 255))
    draw.rectangle([400 * s, 230 * s, 425 * s, 330 * s], fill=(100, 70, 40))
    draw.ellipse([360 * s, 150 * s, 465 * s, 260 * s], fill=(30, 120, 40))
    return image


def image_digest(image) -> str:
    """Return the SHA-256 of the image size, mode and pixels."""
    h = hashlib.sha256()
    h.update(f"{image.size}{image.mode}".encode())
    h.update(image.tobytes())
    return h.hexdigest()


# ============================================================================
# Tiny random checkpoint (CPU tests)
# ============================================================================

#: The text config of the tiny checkpoint: 2 layers with the head geometry of
#: the 7B model in miniature (4 Q heads and 2 KV heads of head_dim 128).
TINY_TEXT_CONFIG = {
    "model_type": "mistral",
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-05,
    "rope_theta": 1000000.0,
    "sliding_window": None,
    "vocab_size": 32064,
    "tie_word_embeddings": False,
}
#: The vision config of the tiny checkpoint: 3 CLIP layers (the feature layer
#: -2 reads 2 of them), 4 heads of head_dim 64, and the 336 x 336 crops of
#: 14 x 14 patches of the 7B model.
TINY_VISION_CONFIG = {
    "model_type": "clip_vision_model",
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_attention_heads": 4,
    "num_hidden_layers": 3,
    "image_size": 336,
    "patch_size": 14,
    "projection_dim": 256,
    "hidden_act": "quick_gelu",
    "layer_norm_eps": 1e-05,
}


def tiny_config_json() -> dict:
    """Return the ``config.json`` of the tiny checkpoint."""
    config = {
        key: value
        for key, value in PINNED_CONFIG.items()
        if key not in ("text_config", "vision_config", "transformers_version")
    }
    config["text_config"] = dict(TINY_TEXT_CONFIG)
    config["vision_config"] = dict(TINY_VISION_CONFIG)
    config["tie_word_embeddings"] = False
    return config


def hf_config(config: dict):
    """Return the HF ``LlavaNextConfig`` of a ``config.json`` dict."""
    from transformers import LlavaNextConfig

    raw = {k: v for k, v in config.items() if k not in ("architectures",)}
    return LlavaNextConfig(**raw)


#: The HF state-dict prefixes of transformers 5 and the prefixes of the
#: checkpoint. The checkpoint keeps the older names.
_HF_TO_CHECKPOINT = (
    ("model.language_model.", "language_model.model."),
    ("model.vision_tower.", "vision_tower."),
    ("model.multi_modal_projector.", "multi_modal_projector."),
    ("model.image_newline", "image_newline"),
    ("lm_head.", "language_model.lm_head."),
)


def checkpoint_key(name: str) -> str:
    """Map an HF state-dict key to the key name of the checkpoint.

    Example:
        >>> checkpoint_key("model.language_model.norm.weight")
        'language_model.model.norm.weight'
        >>> checkpoint_key("model.vision_tower.post_layernorm.bias")
        'vision_tower.vision_model.post_layernorm.bias'
    """
    for new, old in _HF_TO_CHECKPOINT:
        if name.startswith(new):
            rest = name[len(new) :]
            # transformers 5 builds the CLIP tower without the "vision_model"
            # level of the checkpoint names.
            if old == "vision_tower." and not rest.startswith("vision_model."):
                rest = "vision_model." + rest
            return old + rest
    return name


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random LLaVA-NeXT checkpoint (float16) with the processor files.

    The HF model draws the weights. The norm weights get random values near 1,
    so that every norm changes its input. The checkpoint uses the key names and
    the dtype of the pinned checkpoint. The tokenizer, processor and chat
    template files come from the pinned checkpoint.
    """
    import shutil

    from safetensors.torch import save_file
    from transformers import LlavaNextForConditionalGeneration

    config = tiny_config_json()
    torch.manual_seed(seed)
    model = LlavaNextForConditionalGeneration(hf_config(config)).eval()
    state = {}
    for name, tensor in model.state_dict().items():
        if "norm" in name and name.endswith("weight"):
            tensor = 1.0 + 0.1 * torch.randn_like(tensor)
        elif "norm" in name and name.endswith("bias"):
            tensor = 0.1 * torch.randn_like(tensor)
        else:
            tensor = 0.05 * torch.randn_like(tensor)
        state[checkpoint_key(name)] = tensor.to(torch.float16).contiguous()
    os.makedirs(path, exist_ok=True)
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    processor_dir = resolve_processor_dir()
    for name in PROCESSOR_FILES:
        shutil.copy(os.path.join(processor_dir, name), os.path.join(path, name))
    return path


def attn_metadata(
    num_layers: int,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    max_query_len: int,
) -> dict:
    """Build the per-layer attention metadata that the model runner gives.

    Args:
        num_layers: Number of decoder layers.
        block_table: ``[B, max_blocks_per_seq]`` int32 block table.
        slot_mapping: ``[T]`` flat KV write slots, -1 for a padding token.
        block_size: Tokens per KV block.
        max_query_len: Largest number of new tokens of a sequence. 1 is decode.
    """
    entry = {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.long),
        "max_query_len": max_query_len,
        "block_size": block_size,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }
    return {f"layers.{i}.self_attn": dict(entry) for i in range(num_layers)}
