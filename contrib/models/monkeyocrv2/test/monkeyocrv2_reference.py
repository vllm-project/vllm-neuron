# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the MonkeyOCRv2 tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference: the checkpoint's own ``MonkeyOCRv2ForCausalLM``
  (``trust_remote_code``), a ``Qwen3ForCausalLM`` with the vision tower. The
  loader makes two settings that the CPU needs:

  1. The vision attention runs the ``eager`` path. The config selects flash
     attention, which needs a GPU, and its fallback uses an SDPA backend that
     the CPU does not have.
  2. The vision RoPE frequencies are set again after the load. They are a
     non-persistent buffer that the checkpoint does not hold, and the
     transformers load leaves that buffer uninitialized.

  The image embeddings come from the vision tower in the dtype of the model,
  and the prompt embeddings are built as the checkpoint's
  ``prepare_inputs_embeds`` builds them.

- The test image: black text drawn on a white page in code, so that the
  folder needs no binary asset, and the OCR prompt that asks the model to read
  it.
- A tiny random checkpoint with the checkpoint key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import hashlib
import json
import os

import torch

MODEL_ID = "zenosai/MonkeyOCRv2-B-Parsing"
# The HF revision that the tests and the README pin.
REVISION = "e8871a0057c98378219b369f924a25ba10f392bf"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "MONKEYOCRV2_CHECKPOINT_DIR"

ARCHITECTURE = "MonkeyOCRv2ForCausalLM"

# The files that the tests read: the configs, the chat template, the tokenizer,
# the processor, the checkpoint's Python code (the HF reference and the
# processor) and the weights.
CHECKPOINT_PATTERNS = ["*.json", "*.jinja", "*.py", "*.txt", "*.safetensors"]
# The checkpoint's code: the config, the processor and the HF model.
REMOTE_CODE_FILES = (
    "configuration_monkeyocrv2.py",
    "modeling_monkeyocrv2.py",
    "modeling_monkeyocrv2_vision.py",
)
# The tokenizer and processor files, which the tiny checkpoint reuses.
PROCESSOR_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)

IMAGE_TOKEN_ID = 151655
VISION_START_ID = 151652
VISION_END_ID = 151653
# patch_size (14) * spatial_merge_size (2): one image token covers 28 x 28
# pixels.
EFFECTIVE_PATCH = 28

# The OCR test image: 448 x 448 pixels, a multiple of 28 that the processor
# keeps, so the vision encoder runs 32 x 32 = 1024 patches and the prompt has
# 256 image tokens. MAX_PIXELS caps the processor at this size.
IMAGE_SIDE = 448
MAX_PIXELS = IMAGE_SIDE * IMAGE_SIDE
IMAGE_TOKENS = (IMAGE_SIDE // EFFECTIVE_PATCH) ** 2
# Four lines of text, so that the transcription is longer than the 16 tokens
# that the tests generate.
OCR_TEXT_LINES = (
    "THE QUICK BROWN FOX",
    "JUMPS OVER THE LAZY",
    "DOG NEAR THE RIVER",
    "BANK AT 42 PAST 9",
)
# The instruction of the OCR prompt.
OCR_INSTRUCTION = "Please output the text content from the image."


def local_checkpoint_dir() -> str | None:
    """Return the local snapshot of ``CHECKPOINT_ENV``, or None when it is unset."""
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path} has no config.json. Set it to a local "
            f"snapshot of {MODEL_ID} at revision {REVISION}."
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
    """Return a local directory with the configs, code, tokenizer and weights."""
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def read_config_json() -> dict:
    """Return the ``config.json`` of the pinned checkpoint as a dict."""
    with open(checkpoint_file("config.json")) as f:
        return json.load(f)


def checkpoint_tensor_dtypes() -> dict[str, str]:
    """Return the name and dtype of every tensor of the pinned checkpoint.

    The local snapshot gives them from the safetensors header. Without it, the
    HuggingFace Hub gives them from the header of the remote file, without a
    download of the weights.
    """
    local = local_checkpoint_dir()
    if local is not None:
        from safetensors import safe_open

        with safe_open(os.path.join(local, "model.safetensors"), framework="pt") as f:
            return {k: f.get_slice(k).get_dtype() for k in f.keys()}
    from huggingface_hub import get_safetensors_metadata

    meta = get_safetensors_metadata(MODEL_ID, revision=REVISION)
    out = {}
    for file_meta in meta.files_metadata.values():
        for name, info in file_meta.tensors.items():
            out[name] = info.dtype
    return out


# ============================================================================
# HF reference
# ============================================================================


def hf_config(checkpoint_dir: str):
    """Return the checkpoint's config with the eager vision attention."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(checkpoint_dir, trust_remote_code=True)
    config.vision_config.attn_implementation = "eager"
    return config


def vision_rope_inv_freq(head_dim: int, theta: float = 10000.0) -> torch.Tensor:
    """Return the FP32 vision RoPE frequencies of the checkpoint's vision tower.

    The tower builds ``VisionRotaryEmbedding(head_dim // 2)``.
    """
    dim = head_dim // 2
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the checkpoint's HF model on CPU in ``dtype``.

    The vision attention is eager, and the vision RoPE frequencies are set
    again (see the module docstring).
    """
    from transformers import AutoModelForCausalLM

    config = hf_config(checkpoint_dir)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_dir,
        config=config,
        trust_remote_code=True,
        dtype=dtype,
        attn_implementation="eager",
    ).eval()
    vision = config.vision_config
    rope = model.vision_tower.rotary_pos_emb
    expected = vision_rope_inv_freq(vision.embed_dim // vision.num_attention_heads)
    assert rope.inv_freq.shape == expected.shape, (
        f"The HF vision inv_freq has shape {tuple(rope.inv_freq.shape)}, not "
        f"{tuple(expected.shape)}. Check the vision_config of the checkpoint."
    )
    rope.inv_freq = expected
    attn = model.vision_tower.blocks[0].attn
    assert type(attn).__name__ == "VisionAttention", type(attn).__name__
    return model


def load_processor(checkpoint_dir: str):
    """Return the checkpoint's processor, capped at ``MAX_PIXELS``."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(
        checkpoint_dir, trust_remote_code=True, max_pixels=MAX_PIXELS
    )


def chat_inputs(processor, text: str, image=None) -> dict:
    """Apply the chat template and run the processor for one prompt.

    Returns:
        The processor output (``input_ids`` and, for an image,
        ``pixel_values`` and ``image_grid_thw``).
    """
    content = [{"type": "image"}] if image is not None else []
    content.append({"type": "text", "text": text})
    messages = [{"role": "user", "content": content}]
    chat = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    kwargs = {"text": [chat], "return_tensors": "pt"}
    if image is not None:
        kwargs["images"] = [image]
    return dict(processor(**kwargs))


def text_inputs(tokenizer, text: str) -> dict:
    """Tokenize a raw text prompt (no chat template), as a completion request does."""
    ids = tokenizer(text, return_tensors="pt")["input_ids"]
    return {"input_ids": ids}


def collapse_image_runs(ids: list[int]) -> list[int]:
    """Collapse each run of image tokens to one image token.

    vLLM expands one image token to the placeholder run of the image.

    Example:
        >>> collapse_image_runs([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2])
        [1, 151655, 2]
    """
    out: list[int] = []
    for t in ids:
        if t == IMAGE_TOKEN_ID and out and out[-1] == IMAGE_TOKEN_ID:
            continue
        out.append(t)
    return out


@torch.no_grad()
def hf_image_embeds(
    model, pixel_values: torch.Tensor, grid_thw: torch.Tensor
) -> torch.Tensor:
    """Return the merged image embeddings ``[image_tokens, hidden]``.

    The vision tower runs in the dtype of the model.
    """
    dtype = next(model.vision_tower.parameters()).dtype
    merged, _ = model.vision_tower(
        pixel_values.to(dtype), grid_thw, bf16=dtype == torch.bfloat16
    )
    return merged


@torch.no_grad()
def hf_input_embeds(model, inputs: dict) -> torch.Tensor:
    """Return the prompt embeddings with the image embeddings merged in.

    This is the checkpoint's ``prepare_inputs_embeds``: the image embeddings
    replace the embeddings of the ``<|image_pad|>`` positions in order.
    """
    input_ids = inputs["input_ids"]
    embeds = model.get_input_embeddings()(input_ids)
    if "pixel_values" not in inputs:
        return embeds
    merged = hf_image_embeds(model, inputs["pixel_values"], inputs["image_grid_thw"])
    mask = input_ids == IMAGE_TOKEN_ID
    assert int(mask.sum()) == merged.shape[0], (
        f"The prompt has {int(mask.sum())} image tokens, but the vision tower "
        f"gives {merged.shape[0]} embeddings."
    )
    return embeds.masked_scatter(
        mask.unsqueeze(-1).expand_as(embeds), merged.to(embeds.dtype)
    )


@torch.no_grad()
def hf_logits(
    model, inputs: dict, output_length: int, teacher: torch.Tensor | None = None
) -> torch.Tensor:
    """Run greedy (or teacher-forced) generation without a KV cache.

    The prompt embeddings are built once. Each step runs the full sequence
    again with the embeddings of the tokens so far.

    Args:
        model: The HF model.
        inputs: The processor output for one prompt.
        output_length: The number of generated tokens.
        teacher: ``[output_length]`` tokens to feed. None feeds the argmax.

    Returns:
        ``[output_length, 1, vocab]`` float32 logits.
    """
    ids = inputs["input_ids"].clone()
    embeds = hf_input_embeds(model, inputs)
    embed_tokens = model.get_input_embeddings()
    steps = []
    for step in range(output_length):
        out = model(input_ids=ids, inputs_embeds=embeds, use_cache=False)
        logits = out.logits[:, -1, :].float()
        steps.append(logits)
        nxt = (
            teacher[step].reshape(1, 1)
            if teacher is not None
            else logits.argmax(dim=-1, keepdim=True)
        )
        ids = torch.cat([ids, nxt], dim=1)
        embeds = torch.cat([embeds, embed_tokens(nxt)], dim=1)
    return torch.stack(steps, dim=0)


def make_ocr_image():
    """Draw the test page: four lines of black text on a white square.

    Pillow draws the text with its built-in font, so the pixels can differ
    between Pillow versions. ``image_digest`` keys the goldens to the pixels.
    """
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (IMAGE_SIDE, IMAGE_SIDE), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=32)
    for i, line in enumerate(OCR_TEXT_LINES):
        draw.text((24, 80 + 80 * i), line, fill="black", font=font)
    return image


def image_digest(image) -> str:
    """Return the SHA-256 of the image size, mode and pixels."""
    h = hashlib.sha256()
    h.update(f"{image.size}{image.mode}".encode())
    h.update(image.tobytes())
    return h.hexdigest()


# ============================================================================
# Tiny random checkpoint for CPU tests
# ============================================================================

# The head geometry of MonkeyOCRv2-B (text: head_dim 128 with 2 Q heads for
# each KV head; vision: head_dim 64, the 2 x 2 merger), with 2 layers on each
# side and smaller widths. At TP 2 each rank holds 2 Q heads and 1 KV head, as
# at TP 8 for the real model. The vocabulary is the real one, so the
# checkpoint works with the real tokenizer and processor.
TINY_TEXT = {
    "head_dim": 128,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "max_window_layers": 2,
    "layer_types": ["full_attention"] * 2,
}
TINY_VISION = {
    "embed_dim": 256,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
}


def tiny_config_json() -> dict:
    """Return the ``config.json`` dict of the tiny checkpoint."""
    config = read_config_json()
    config.update(TINY_TEXT)
    config["vision_config"] = {**config["vision_config"], **TINY_VISION}
    return config


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random MonkeyOCRv2 checkpoint (BF16) with the processor files.

    The checkpoint's own model class draws the weights. The norm weights get
    random values near 1, so that every norm changes its input. The LM head is
    stored next to the embedding with the same values, as in the real
    checkpoint.
    """
    import shutil

    from safetensors.torch import save_file
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(tiny_config_json(), f, indent=2)
    for name in PROCESSOR_FILES + REMOTE_CODE_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(path, name))

    model_cls = get_class_from_dynamic_module(
        "modeling_monkeyocrv2.MonkeyOCRv2ForCausalLM", path
    )
    torch.manual_seed(seed)
    model = model_cls(hf_config(path)).eval()
    state = {}
    for name, tensor in model.state_dict().items():
        if "inv_freq" in name:
            continue
        if "norm" in name or "ln_q" in name:
            if name.endswith("bias"):
                tensor = 0.1 * torch.randn_like(tensor)
            else:
                tensor = 1.0 + 0.1 * torch.randn_like(tensor)
        elif "embed_tokens" in name:
            tensor = 0.5 * torch.randn_like(tensor)
        else:
            tensor = 0.05 * torch.randn_like(tensor)
        state[name] = tensor.to(torch.bfloat16).contiguous()
    state["lm_head.weight"] = state["model.embed_tokens.weight"].clone()
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    return path


def read_tiny_state(path: str) -> dict[str, torch.Tensor]:
    """Return the tensors of a checkpoint saved by ``save_tiny_checkpoint``."""
    from safetensors.torch import load_file

    return load_file(os.path.join(path, "model.safetensors"))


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
