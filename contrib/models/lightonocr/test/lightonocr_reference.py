# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the LightOnOCR tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference: ``transformers.models.lighton_ocr``. The
  checkpoint's ``config.json`` has ``model_type`` "mistral3", so ``AutoConfig``
  and ``AutoModel`` resolve to the Mistral3 classes, which use other weight
  names. The helpers build the LightOnOCR config and classes directly.
- The test image: a document page drawn in code, so that the folder needs no
  binary asset, and the prompt that asks the model to read it.
- A tiny random checkpoint with the LightOnOCR key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import hashlib
import json
import os

import torch

MODEL_ID = "lightonai/LightOnOCR-1B-1025"
# The HF revision that the tests and the README pin.
REVISION = "7e3e7b0cb83e237e7d237af5a583a002ea632547"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "LIGHTONOCR_CHECKPOINT_DIR"

ARCHITECTURE = "LightOnOCRForConditionalGeneration"
HF_TEXT_PREFIX = "model.language_model"
HF_VISION_PREFIX = "model.vision_encoder"
HF_PROJECTOR_PREFIX = "model.vision_projection"
HF_LM_HEAD_KEY = "lm_head.weight"

# The files that the reference and the tests read: the configs, the chat
# template, the tokenizer and the weights.
CHECKPOINT_PATTERNS = ["*.json", "*.jinja", "*.safetensors", "merges.txt", "vocab.json"]
# The tokenizer and processor files, which the tiny checkpoint reuses.
PROCESSOR_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)

# The image placeholder of the Qwen3 tokenizer.
IMAGE_TOKEN = "<|image_pad|>"
IMAGE_TOKEN_ID = 151655
# patch_size (14) * spatial_merge_size (2): one merged token covers 28 x 28
# pixels, and the processor keeps sides that are multiples of 28.
EFFECTIVE_PATCH = 28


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
    """Return a local directory with the configs, tokenizer and weights of REVISION."""
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=CHECKPOINT_PATTERNS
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


def read_config_json() -> dict:
    """Return the ``config.json`` of the pinned checkpoint as a dict."""
    with open(checkpoint_file("config.json")) as f:
        return json.load(f)


def safetensors_keys(checkpoint_dir: str) -> set[str]:
    """Return the tensor names of a checkpoint directory (header read only)."""
    from safetensors import safe_open

    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    keys = set()
    for name in files:
        with safe_open(os.path.join(checkpoint_dir, name), framework="pt") as f:
            keys.update(f.keys())
    return keys


def read_tensors(checkpoint_dir: str, names: list[str], dtype: torch.dtype) -> dict:
    """Read the named tensors of a single-file checkpoint on CPU."""
    from safetensors import safe_open

    out = {}
    path = os.path.join(checkpoint_dir, "model.safetensors")
    with safe_open(path, framework="pt") as f:
        for name in names:
            out[name] = f.get_tensor(name).to(dtype)
    return out


# ============================================================================
# HF reference
# ============================================================================


def hf_config(config_source):
    """Return the HF ``LightOnOcrConfig`` of a checkpoint directory or a dict."""
    from transformers.models.lighton_ocr import LightOnOcrConfig

    if isinstance(config_source, dict):
        raw = config_source
    else:
        with open(os.path.join(config_source, "config.json")) as f:
            raw = json.load(f)
    return LightOnOcrConfig(
        vision_config=raw["vision_config"],
        text_config=raw["text_config"],
        spatial_merge_size=raw["spatial_merge_size"],
        image_token_id=raw.get("image_token_id", raw.get("image_token_index")),
        tie_word_embeddings=raw["text_config"].get("tie_word_embeddings", True),
    )


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the HF LightOnOCR model of a checkpoint directory on CPU, in eval mode."""
    from transformers.models.lighton_ocr import LightOnOcrForConditionalGeneration

    model = LightOnOcrForConditionalGeneration.from_pretrained(
        checkpoint_dir,
        config=hf_config(checkpoint_dir),
        dtype=dtype,
        attn_implementation="sdpa",
    )
    return model.eval()


def load_processor(checkpoint_dir: str):
    """Return the HF ``LightOnOcrProcessor`` of a checkpoint directory."""
    from transformers.models.lighton_ocr import LightOnOcrProcessor

    return LightOnOcrProcessor.from_pretrained(checkpoint_dir)


def preprocess_image(processor, image) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the HF image processor on one image.

    Returns:
        ``(pixel_values [1, C, H, W] float32, image_sizes [1, 2])``.
    """
    out = processor.image_processor(images=[image], return_tensors="pt")
    pixel_values = out["pixel_values"]
    if isinstance(pixel_values, (list, tuple)):
        pixel_values = torch.stack(list(pixel_values))
    image_sizes = torch.as_tensor(out["image_sizes"])
    h, w = (int(v) for v in image_sizes[0])
    if h % EFFECTIVE_PATCH or w % EFFECTIVE_PATCH:
        raise AssertionError(
            f"The processor gave the image size {(h, w)}, which is not a "
            f"multiple of {EFFECTIVE_PATCH}. Change the test image size."
        )
    return pixel_values[:, :, :h, :w].to(torch.float32), image_sizes


def image_prompt_ids(processor, image, instruction: str) -> list[int]:
    """Return the chat prompt ids of one image and an instruction.

    The ids hold one image token for each merged image token, as the HF
    model takes them. The chat template of the checkpoint inserts one
    ``<|image_pad|>``, and the processor expands it.
    """
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": instruction}],
        }
    ]
    text = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    out = processor(text=[text], images=[image], return_tensors="pt")
    return out["input_ids"][0].tolist()


def collapse_image_runs(ids: list[int]) -> list[int]:
    """Collapse each run of image tokens to one image token.

    vLLM expands one image token to the placeholder run of the image.
    LightOnOCR has no image break or end tokens.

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


# ============================================================================
# Test image
# ============================================================================

# A portrait page of 1176 x 1540 pixels (width x height). Both sides are
# multiples of 28, and the long side is the processor's longest edge (1540), so
# the processor keeps the size: 84 x 110 = 9240 patches, 2310 merged tokens.
# The 110 patch rows are the largest that a 1540-pixel image has.
PAGE_WIDTH = 1176
PAGE_HEIGHT = 1540
PAGE_TITLE = "Annual Report of the Riverside Library"
PAGE_PARAGRAPHS = (
    "The library lent 48,210 books this year, which is 6 percent more than "
    "last year. Most of the growth came from the children's section, where "
    "the reading club met every Saturday morning.",
    "In March the roof above the north reading room was repaired. The room "
    "was closed for three weeks, and the reference desk moved to the ground "
    "floor during the work.",
    "Volunteers recorded 2,140 hours of service. They sorted donations, ran "
    "the book sale in June, and helped 312 visitors with the public "
    "computers.",
    "The budget for next year adds two evening openings each week and a new "
    "collection of large-print books for older readers.",
)


def _wrap(draw, text: str, font, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if draw.textlength(candidate, font=font) <= width:
            line = candidate
        else:
            lines.append(line)
            line = word
    lines.append(line)
    return lines


def make_page_image():
    """Draw the test page: a title and four paragraphs of black text on white.

    Pillow draws the text with its built-in font, so the pixels can differ
    between Pillow versions. ``image_digest`` keys the goldens to the pixels.
    """
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.load_default(size=44)
    body_font = ImageFont.load_default(size=30)
    margin = 84
    y = 112
    draw.text((margin, y), PAGE_TITLE, fill="black", font=title_font)
    y += 112
    for paragraph in PAGE_PARAGRAPHS:
        for line in _wrap(draw, paragraph, body_font, PAGE_WIDTH - 2 * margin):
            draw.text((margin, y), line, fill="black", font=body_font)
            y += 44
        y += 40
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

# The head geometry of LightOnOCR-1B-1025 (text: 16 Q heads, 8 KV heads,
# head_dim 128; vision: 16 heads, head_dim 64), with 2 layers on each side and
# smaller hidden and intermediate sizes. The vocabulary is the real one, so the
# checkpoint works with the real tokenizer and processor.
TINY_TEXT_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 512,
    "intermediate_size": 1024,
    "max_position_embeddings": 8192,
    "model_type": "qwen3",
    "num_attention_heads": 16,
    "num_hidden_layers": 2,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000,
    "tie_word_embeddings": True,
    "vocab_size": 151936,
}
TINY_VISION_CONFIG = {
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "image_size": 1540,
    "intermediate_size": 1024,
    "model_type": "pixtral",
    "num_attention_heads": 16,
    "num_channels": 3,
    "num_hidden_layers": 2,
    "patch_size": 14,
    "rope_theta": 10000,
}


def tiny_config_json() -> dict:
    """Return the ``config.json`` dict of the tiny checkpoint."""
    return {
        "architectures": [ARCHITECTURE],
        "dtype": "bfloat16",
        "image_token_id": IMAGE_TOKEN_ID,
        "model_type": "mistral3",
        "multimodal_projector_bias": False,
        "projector_hidden_act": "gelu",
        "spatial_merge_size": 2,
        "text_config": dict(TINY_TEXT_CONFIG),
        "vision_config": dict(TINY_VISION_CONFIG),
        "vision_feature_layer": -1,
    }


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random LightOnOCR checkpoint (BF16) with the processor files.

    The HF model draws the weights. The norm weights get random values near 1,
    so that every norm changes its input. The tokenizer and processor files
    come from the pinned checkpoint.
    """
    import shutil

    from safetensors.torch import save_file
    from transformers.models.lighton_ocr import LightOnOcrForConditionalGeneration

    config = tiny_config_json()
    torch.manual_seed(seed)
    model = LightOnOcrForConditionalGeneration(hf_config(config)).eval()
    state = {}
    for name, tensor in model.state_dict().items():
        if name.endswith("norm.weight") or "layernorm" in name or "ln_pre" in name:
            tensor = 1.0 + 0.1 * torch.randn_like(tensor)
        else:
            tensor = 0.05 * torch.randn_like(tensor)
        state[name] = tensor.to(torch.bfloat16).contiguous()
    # The checkpoint ties lm_head to the embedding and stores both tensors.
    state[HF_LM_HEAD_KEY] = state[f"{HF_TEXT_PREFIX}.embed_tokens.weight"].clone()
    os.makedirs(path, exist_ok=True)
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for name in PROCESSOR_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(path, name))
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
