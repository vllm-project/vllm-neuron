# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the dots.ocr tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference. The checkpoint ships remote code only
  (``configuration_dots.py``, ``modeling_dots_ocr.py``,
  ``modeling_dots_vision.py``). The reference uses two parts that run with the
  image's transformers: the transformers ``Qwen2ForCausalLM`` class for the
  text stack, with a ``Qwen2Config`` built from the text fields of
  ``config.json``, and the remote-code ``DotsVisionTransformer`` of the
  checkpoint for the vision tower. The image embeddings replace the
  ``<|imgpad|>`` input embeddings, as ``DotsOCRForCausalLM.prepare_inputs_embeds``
  of the checkpoint does.
- The test image: a document page drawn in code, so that the folder needs no
  binary asset, and the prompt that asks the model to read it.
- A tiny random checkpoint with the dots.ocr key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os

import torch

MODEL_ID = "dots-studio/dots.ocr"
# The HF revision that the tests and the README pin.
REVISION = "c0111ce6bc07803dbc267932ffef0ae3a51dc951"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "DOTS_OCR_CHECKPOINT_DIR"

ARCHITECTURE = "DotsOCRForCausalLM"
VISION_PREFIX = "vision_tower."

# The files that the reference and the tests read: the configs, the remote
# code, the chat template, the tokenizer and the weights.
CHECKPOINT_PATTERNS = ["*.json", "*.py", "*.safetensors", "merges.txt", "vocab.json"]
# The tokenizer and processor files, which the tiny checkpoint reuses.
PROCESSOR_FILES = (
    "chat_template.json",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
# The remote code that the tiny checkpoint reuses: the config classes (vLLM
# parses config.json with them under trust_remote_code) and the vision tower.
REMOTE_CODE_FILES = ("configuration_dots.py", "modeling_dots_vision.py")

# config.json keys that are not Qwen2 text fields.
NON_TEXT_KEYS = (
    "vision_config",
    "auto_map",
    "architectures",
    "model_type",
    "image_token_id",
    "video_token_id",
)

# The image tokens of the dots.ocr tokenizer. The chat template writes one
# <|imgpad|> between <|img|> and <|endofimg|>. The processor expands it to one
# token for each merged patch.
IMAGE_TOKEN_ID = 151665
IMAGE_START_ID = 151666
IMAGE_END_ID = 151667

PATCH_SIZE = 14
SPATIAL_MERGE = 2
# patch_size * spatial_merge_size: one merged token covers 28 x 28 pixels, and
# the processor keeps sides that are multiples of 28.
EFFECTIVE_PATCH = PATCH_SIZE * SPATIAL_MERGE

# The test page: 448 x 448 pixels, a multiple of 28, so the processor does not
# resize it. It gives a 32 x 32 patch grid: 1024 patches and 256 image tokens.
IMAGE_SIZE = 448
IMAGE_LINES = (
    "INVOICE 2047",
    "Date: 2026-10-19",
    "Item     Qty   Price",
    "Paper     12    3.40",
    "Ink        2   18.00",
    "Total          76.80",
)
OCR_QUESTION = "Extract the text content from this image."


# =============================================================================
# Checkpoint
# =============================================================================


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


def load_config_dict(checkpoint_dir: str | None = None) -> dict:
    """Return ``config.json`` as a dict, of a directory or of the pinned checkpoint."""
    path = (
        os.path.join(checkpoint_dir, "config.json")
        if checkpoint_dir
        else checkpoint_file("config.json")
    )
    with open(path) as f:
        return json.load(f)


def text_config(checkpoint_dir: str, attn_implementation: str = "eager"):
    """Build the transformers ``Qwen2Config`` of the text stack."""
    from transformers import Qwen2Config

    fields = {
        k: v
        for k, v in load_config_dict(checkpoint_dir).items()
        if k not in NON_TEXT_KEYS
    }
    cfg = Qwen2Config(**fields)
    cfg._attn_implementation = attn_implementation
    return cfg


def weight_map(checkpoint_dir: str) -> dict:
    """Return the key-to-file map of the safetensors files."""
    from safetensors import safe_open

    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    with safe_open(os.path.join(checkpoint_dir, "model.safetensors"), "pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


def read_tensors(
    checkpoint_dir: str, prefix: str = "", dtype: torch.dtype | None = None
) -> dict:
    """Read the tensors whose key starts with ``prefix``. The keys keep no prefix."""
    from safetensors import safe_open

    files = sorted(
        {f for k, f in weight_map(checkpoint_dir).items() if k.startswith(prefix)}
    )
    out = {}
    for name in files:
        with safe_open(os.path.join(checkpoint_dir, name), "pt") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    tensor = f.get_tensor(key)
                    out[key[len(prefix) :]] = (
                        tensor if dtype is None else tensor.to(dtype)
                    )
    return out


# =============================================================================
# HuggingFace reference
# =============================================================================


def load_reference_text_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the transformers ``Qwen2ForCausalLM`` text stack of the checkpoint.

    The ``vision_tower.*`` keys of the checkpoint are not part of this class.
    Every text parameter must load from the checkpoint.
    """
    from transformers import Qwen2ForCausalLM

    cfg = text_config(checkpoint_dir, "eager")
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)
    state = {}
    for prefix in ("model.", "lm_head."):
        state.update(
            {
                prefix + k: v
                for k, v in read_tensors(checkpoint_dir, prefix, dtype).items()
            }
        )
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    assert not unexpected, f"Unexpected text keys: {unexpected[:4]}"
    assert not missing, f"Text parameters without a checkpoint tensor: {missing[:4]}"
    # The rotary inv_freq buffer is not in the checkpoint. Rebuild it in FP32.
    model.model.rotary_emb.__init__(cfg)
    return model.to(dtype).eval()


def load_reference_vision_tower(checkpoint_dir: str, dtype: torch.dtype):
    """Load the remote-code ``DotsVisionTransformer`` of the checkpoint.

    The tower uses eager attention: ``config.json`` asks for flash attention 2,
    which the CPU reference does not use. The load is strict: each vision key
    of the checkpoint must match one parameter. The rotary ``inv_freq`` buffer
    stays in FP32, as in a HuggingFace load of the BF16 model.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    tower_cls = get_class_from_dynamic_module(
        "modeling_dots_vision.DotsVisionTransformer", checkpoint_dir
    )
    config_cls = get_class_from_dynamic_module(
        "configuration_dots.DotsVisionConfig", checkpoint_dir
    )
    vision_cfg = dict(load_config_dict(checkpoint_dir)["vision_config"])
    vision_cfg["attn_implementation"] = "eager"
    model = tower_cls(config_cls(**vision_cfg))
    model.load_state_dict(read_tensors(checkpoint_dir, VISION_PREFIX), strict=True)
    inv_freq = model.rotary_pos_emb.inv_freq.detach().clone().float()
    model = model.to(dtype).eval()
    model.rotary_pos_emb.inv_freq = inv_freq
    return model


def reference_image_embeds(checkpoint_dir, dtype, pixel_values, grid_thw):
    """Return the merged image embeddings ``[num_image_tokens, hidden]``."""
    vision = load_reference_vision_tower(checkpoint_dir, dtype)
    with torch.no_grad():
        embeds = vision(pixel_values.to(dtype), grid_thw, bf16=False)
    del vision
    gc.collect()
    return embeds


def reference_logits(model, ids: list[int], image_embeds=None) -> torch.Tensor:
    """Return the FP32 logits ``[len(ids), vocab]`` of one forward, no KV cache."""
    with torch.no_grad():
        ids_t = torch.tensor([ids], dtype=torch.long)
        embeds = model.get_input_embeddings()(ids_t)
        if image_embeds is not None:
            mask = (ids_t == IMAGE_TOKEN_ID).unsqueeze(-1).expand_as(embeds)
            embeds = embeds.masked_scatter(mask, image_embeds.to(embeds.dtype))
        return model(inputs_embeds=embeds, use_cache=False).logits[0].float()


def compute_goldens(
    checkpoint_dir: str,
    target_dtype: torch.dtype,
    output_length: int,
    items: list[dict],
) -> dict:
    """Compute the three-way reference logits of the prompts.

    The FP32 pass decodes greedily. The target-dtype pass is teacher-forced
    along the FP32 greedy tokens. Each item has ``ids`` (the expanded prompt
    ids) and, for an image prompt, ``pixel_values`` and ``grid_thw``.

    Returns:
        The format of ``generate_three_way_reference_logits``: ``input_ids``
        ``[[ids]]`` per prompt, and ``fp32_logits`` and ``dtype_logits``
        ``[output_length, 1, vocab]`` per prompt.
    """

    def embeds_for(dtype):
        return [
            reference_image_embeds(
                checkpoint_dir, dtype, item["pixel_values"], item["grid_thw"]
            )
            if "pixel_values" in item
            else None
            for item in items
        ]

    image_embeds = embeds_for(torch.float32)
    model = load_reference_text_model(checkpoint_dir, torch.float32)
    fp32_logits, teachers = [], []
    for item, embeds in zip(items, image_embeds):
        ids = list(item["ids"])
        rows = []
        for _ in range(output_length):
            row = reference_logits(model, ids, embeds)[-1]
            rows.append(row)
            ids.append(int(row.argmax()))
        fp32_logits.append(torch.stack(rows, dim=0).unsqueeze(1))
        teachers.append(ids[len(item["ids"]) :])
    del model, image_embeds
    gc.collect()

    image_embeds = embeds_for(target_dtype)
    model = load_reference_text_model(checkpoint_dir, target_dtype)
    dtype_logits = []
    for item, embeds, teacher in zip(items, image_embeds, teachers):
        prompt = list(item["ids"])
        logits = reference_logits(model, prompt + teacher[:-1], embeds)
        dtype_logits.append(logits[len(prompt) - 1 :].unsqueeze(1))
    del model, image_embeds
    gc.collect()

    return {
        "input_ids": [[list(item["ids"])] for item in items],
        "fp32_logits": fp32_logits,
        "dtype_logits": dtype_logits,
    }


# =============================================================================
# Image input
# =============================================================================


def make_page_image(size: int = IMAGE_SIZE):
    """Return a deterministic RGB document page with printed text."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle([16, 16, size - 17, size - 17], outline=(0, 0, 0), width=3)
    y = 48
    for line in IMAGE_LINES:
        draw.text((40, y), line, fill=(0, 0, 0))
        y += (size - 96) // len(IMAGE_LINES)
    return image


def image_digest(image) -> str:
    """Return the SHA-256 of the raw RGB pixels, for a golden cache key."""
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def image_tokens(image) -> int:
    """Return the merged image tokens of an image whose sides are multiples of 28."""
    width, height = image.size
    assert width % EFFECTIVE_PATCH == 0 and height % EFFECTIVE_PATCH == 0
    return (width // EFFECTIVE_PATCH) * (height // EFFECTIVE_PATCH)


def load_chat_template(checkpoint_dir: str) -> str:
    """Return the template of ``chat_template.json``.

    The template in ``tokenizer_config.json`` has no image part. The dots.ocr
    processor uses the template of ``chat_template.json``.
    """
    with open(os.path.join(checkpoint_dir, "chat_template.json")) as f:
        return json.load(f)["chat_template"]


def image_prompt_ids(
    checkpoint_dir: str, tokenizer, num_image_tokens: int, question: str = OCR_QUESTION
) -> list[int]:
    """Return the expanded token ids of one image + text user turn.

    Render the chat template of ``chat_template.json``, then replace the one
    ``<|imgpad|>`` token with ``num_image_tokens`` copies, as the processor
    does.
    """
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }
    ]
    text = tokenizer.apply_chat_template(
        messages,
        chat_template=load_chat_template(checkpoint_dir),
        add_generation_prompt=True,
        tokenize=False,
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert ids.count(IMAGE_TOKEN_ID) == 1, "Expected one <|imgpad|> token."
    pos = ids.index(IMAGE_TOKEN_ID)
    assert ids[pos - 1] == IMAGE_START_ID and ids[pos + 1] == IMAGE_END_ID
    return ids[:pos] + [IMAGE_TOKEN_ID] * num_image_tokens + ids[pos + 1 :]


def collapse_image_runs(ids: list[int]) -> list[int]:
    """Collapse each run of ``<|imgpad|>`` tokens to one token, as in the chat template."""
    out = []
    for token in ids:
        if token == IMAGE_TOKEN_ID and out and out[-1] == IMAGE_TOKEN_ID:
            continue
        out.append(token)
    return out


def reference_pixel_values(checkpoint_dir: str, image, max_pixels: int):
    """Return the HF ``pixel_values`` and ``image_grid_thw`` of ``image``.

    The image processor is the ``Qwen2VLImageProcessor`` of
    ``preprocessor_config.json``, with the ``max_pixels`` that the engine gets.
    """
    from transformers import Qwen2VLImageProcessor

    processor = Qwen2VLImageProcessor.from_pretrained(checkpoint_dir)
    out = processor(images=[image], max_pixels=max_pixels, return_tensors="pt")
    return out["pixel_values"], out["image_grid_thw"]


# =============================================================================
# Tiny checkpoint for the CPU tests
# =============================================================================

#: Text stack of the tiny checkpoint: 4 Q heads and 2 KV heads of 128 (the
#: head size of the real model, which the decode kernel needs), so TP 2 gives
#: each rank 2 Q heads and 1 KV head.
TINY_TEXT_CONFIG = {
    "hidden_size": 512,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 4096,
    "max_window_layers": 2,
    "sliding_window": 4096,
}
#: Vision tower of the tiny checkpoint: 2 heads of 128 (1 per rank at TP 2).
#: The merger output is the text hidden size.
TINY_VISION_CONFIG = {
    "embed_dim": 256,
    "hidden_size": 512,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
}


def tiny_config_json() -> dict:
    """Return the ``config.json`` of the tiny checkpoint."""
    config = load_config_dict()
    config.update(TINY_TEXT_CONFIG)
    config["vision_config"] = dict(config["vision_config"], **TINY_VISION_CONFIG)
    return config


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random dots.ocr checkpoint (BF16) with the processor files.

    The transformers ``Qwen2ForCausalLM`` and the remote-code
    ``DotsVisionTransformer`` draw the weights. The norm weights get random
    values near 1, so that every norm changes its input. The tokenizer,
    processor and remote-code files come from the pinned checkpoint.
    """
    import shutil

    from safetensors.torch import save_file
    from transformers import Qwen2ForCausalLM

    os.makedirs(path, exist_ok=True)
    config = tiny_config_json()
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for name in PROCESSOR_FILES + REMOTE_CODE_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(path, name))

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    tower_cls = get_class_from_dynamic_module(
        "modeling_dots_vision.DotsVisionTransformer", path
    )
    config_cls = get_class_from_dynamic_module(
        "configuration_dots.DotsVisionConfig", path
    )

    torch.manual_seed(seed)
    text = Qwen2ForCausalLM(text_config(path))
    vision_cfg = dict(config["vision_config"], attn_implementation="eager")
    vision = tower_cls(config_cls(**vision_cfg))
    state = {}
    for prefix, module in (("", text), (VISION_PREFIX, vision)):
        for name, tensor in module.state_dict().items():
            if name.endswith("rotary_emb.inv_freq") or name.endswith("inv_freq"):
                continue
            if "norm" in name and name.endswith("weight"):
                tensor = 1.0 + 0.1 * torch.randn_like(tensor)
            elif name.endswith("bias"):
                tensor = 0.02 * torch.randn_like(tensor)
            else:
                tensor = 0.05 * torch.randn_like(tensor)
            state[prefix + name] = tensor.to(torch.bfloat16).contiguous()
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
