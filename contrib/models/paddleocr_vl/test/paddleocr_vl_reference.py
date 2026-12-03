# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the PaddleOCR-VL tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference: the transformers ``PaddleOCRVLForConditionalGeneration``.
  Two settings of the transformers classes differ from the checkpoint, so the
  loader sets them back:

  1. The transformers config ties the LM head to the embedding for this
     checkpoint (its text config defaults to a tied head, and the outer config
     takes that value). The checkpoint has a separate ``lm_head.weight``. The
     loader unties the head, as in the checkpoint's own code.
  2. The transformers vision embeddings resize the learned position grid with
     ``align_corners=True``. The checkpoint's own code uses
     ``align_corners=False`` (half-pixel). The loader sets the latter.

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

MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.6"
# The HF revision that the tests and the README pin.
REVISION = "132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "PADDLEOCR_VL_CHECKPOINT_DIR"

ARCHITECTURE = "PaddleOCRVLForConditionalGeneration"
HF_LM_HEAD_KEY = "lm_head.weight"

# The files that the tests read: the configs, the chat template, the tokenizer,
# the processor and the weights. The checkpoint's Python files are not needed:
# the transformers classes are the reference.
CHECKPOINT_PATTERNS = ["*.json", "*.jinja", "*.model", "*.safetensors"]
# The tokenizer and processor files, which the tiny checkpoint reuses.
PROCESSOR_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
)

IMAGE_TOKEN_ID = 100295
VISION_START_ID = 101305
VISION_END_ID = 101306
# patch_size (14) * spatial_merge_size (2): one image token covers 28 x 28
# pixels.
EFFECTIVE_PATCH = 28

# The OCR test image: 448 x 448 pixels, a multiple of 28 that the processor
# keeps, so the vision encoder runs 32 x 32 = 1024 patches and the prompt has
# 256 image tokens. MAX_PIXELS caps the processor at this size.
IMAGE_SIDE = 448
MAX_PIXELS = IMAGE_SIDE * IMAGE_SIDE
IMAGE_TOKENS = (IMAGE_SIDE // EFFECTIVE_PATCH) ** 2
OCR_TEXT_LINES = ("NEURON 2026", "PADDLE OCR")
# The task prompt of PaddleOCR-VL for text recognition.
OCR_INSTRUCTION = "OCR:"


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


def hf_config(config_dir: str):
    """Return the transformers config of a checkpoint with the LM head untied."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(config_dir)
    config.tie_word_embeddings = False
    config.text_config.tie_word_embeddings = False
    return config


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the transformers PaddleOCR-VL model on CPU, with the checkpoint semantics.

    The LM head is untied, and the position grid uses the half-pixel
    resampling of the checkpoint's own code (see the module docstring).
    """
    from transformers import PaddleOCRVLForConditionalGeneration

    model = PaddleOCRVLForConditionalGeneration.from_pretrained(
        checkpoint_dir,
        config=hf_config(checkpoint_dir),
        dtype=dtype,
        attn_implementation="eager",
    ).eval()
    model.model.visual.vision_model.embeddings.interpolation_align_corners = False
    head = model.lm_head.weight
    embed = model.model.language_model.embed_tokens.weight
    assert head.data_ptr() != embed.data_ptr(), "The HF lm_head is tied."
    return model


def load_processor(checkpoint_dir: str):
    """Return the transformers processor, capped at ``MAX_PIXELS``."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(checkpoint_dir, max_pixels=MAX_PIXELS)


def chat_inputs(processor, text: str, image=None) -> dict:
    """Apply the chat template and run the processor for one prompt.

    Returns:
        The processor output (``input_ids`` and, for an image,
        ``pixel_values``, ``image_grid_thw`` and ``mm_token_type_ids``).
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
        [1, 100295, 2]
    """
    out: list[int] = []
    for t in ids:
        if t == IMAGE_TOKEN_ID and out and out[-1] == IMAGE_TOKEN_ID:
            continue
        out.append(t)
    return out


def hf_logits(
    model, inputs: dict, output_length: int, teacher: torch.Tensor | None = None
) -> torch.Tensor:
    """Run greedy (or teacher-forced) generation without a KV cache.

    Each step runs the full sequence again, so the M-RoPE positions of the
    image always come from the processor output.

    Args:
        model: The HF model.
        inputs: The processor output for one prompt.
        output_length: The number of generated tokens.
        teacher: ``[output_length]`` tokens to feed. None feeds the argmax.

    Returns:
        ``[output_length, 1, vocab]`` float32 logits.
    """
    current = inputs["input_ids"].clone()
    mm_kwargs = {}
    if "pixel_values" in inputs:
        mm_kwargs = {
            "pixel_values": inputs["pixel_values"].to(model.dtype),
            "image_grid_thw": inputs["image_grid_thw"],
        }
    type_ids = inputs.get("mm_token_type_ids")
    steps = []
    with torch.inference_mode():
        for step in range(output_length):
            kwargs = dict(mm_kwargs)
            if type_ids is not None and mm_kwargs:
                kwargs["mm_token_type_ids"] = type_ids
            out = model(current, use_cache=False, return_dict=True, **kwargs)
            logits = out.logits[:, -1, :].float()
            steps.append(logits)
            nxt = (
                teacher[step].reshape(1, 1)
                if teacher is not None
                else logits.argmax(dim=-1, keepdim=True)
            )
            current = torch.cat([current, nxt], dim=1)
            if type_ids is not None:
                type_ids = torch.cat([type_ids, torch.zeros_like(type_ids[:, :1])], 1)
    return torch.stack(steps, dim=0)


def make_ocr_image():
    """Draw the test page: two lines of black text on a white square.

    Pillow draws the text with its built-in font, so the pixels can differ
    between Pillow versions. ``image_digest`` keys the goldens to the pixels.
    """
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (IMAGE_SIDE, IMAGE_SIDE), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=48)
    for i, line in enumerate(OCR_TEXT_LINES):
        draw.text((24, 120 + 110 * i), line, fill="black", font=font)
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

# The head geometry of PaddleOCR-VL-1.6 (text: 16 Q heads, 2 KV heads,
# head_dim 128; vision: 16 heads, head_dim 72, the 27 x 27 position grid), with
# 2 layers on each side and smaller widths. The vocabulary is the real one, so
# the checkpoint works with the real tokenizer and processor.
TINY_TEXT = {
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 256,
    "intermediate_size": 512,
    "max_position_embeddings": 131072,
    "num_attention_heads": 16,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {"mrope_section": [16, 24, 24], "rope_type": "default"},
    "rope_theta": 500000,
    "use_bias": False,
    "vocab_size": 103424,
}
TINY_VISION = {
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "image_size": 384,
    "intermediate_size": 512,
    "layer_norm_eps": 1e-06,
    "num_attention_heads": 16,
    "num_channels": 3,
    "num_hidden_layers": 2,
    "patch_size": 14,
    "spatial_merge_size": 2,
}


def tiny_config_json() -> dict:
    """Return the flat ``config.json`` dict of the tiny checkpoint."""
    real = read_config_json()
    config = {k: v for k, v in real.items() if k != "auto_map"}
    config.update(TINY_TEXT)
    vision = {k: v for k, v in real["vision_config"].items() if k != "auto_map"}
    vision.update(TINY_VISION)
    config["vision_config"] = vision
    return config


def _hub_key(native_key: str) -> str:
    """Map a transformers state-dict key to the checkpoint key layout."""
    for native, hub in (
        ("model.projector.", "mlp_AR."),
        ("model.visual.", "visual."),
        ("model.language_model.", "model."),
    ):
        if native_key.startswith(native):
            return hub + native_key[len(native) :]
    return native_key


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random PaddleOCR-VL checkpoint (BF16) with the processor files.

    The transformers model draws the weights. The norm weights get random
    values near 1, so that every norm changes its input. The keys follow the
    checkpoint layout (``model.*``, ``visual.vision_model.*``, ``mlp_AR.*``,
    ``lm_head.weight``), which transformers maps back when it loads.
    """
    import shutil

    from safetensors.torch import save_file
    from transformers import PaddleOCRVLForConditionalGeneration

    os.makedirs(path, exist_ok=True)
    config = tiny_config_json()
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for name in PROCESSOR_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(path, name))

    torch.manual_seed(seed)
    model = PaddleOCRVLForConditionalGeneration(hf_config(path)).eval()
    state = {}
    for name, tensor in model.state_dict().items():
        if "norm" in name and name.endswith("weight"):
            tensor = 1.0 + 0.1 * torch.randn_like(tensor)
        elif "position_embedding" in name or "embed_tokens" in name:
            tensor = 0.5 * torch.randn_like(tensor)
        else:
            tensor = 0.05 * torch.randn_like(tensor)
        state[_hub_key(name)] = tensor.to(torch.bfloat16).contiguous()
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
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
