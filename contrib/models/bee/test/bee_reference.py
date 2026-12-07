# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Bee tests.

- The pinned checkpoint and its local resolution.
- The HF reference of the integration test: the checkpoint's own HF model and
  processor (remote code, ``trust_remote_code=True``), run on the host CPU.
- The test image: a picture drawn in code, so that the folder needs no binary
  asset.
- The CPU tests: a tiny random checkpoint with the key layout of the pinned
  checkpoint, and an independent reference built from the transformers
  ``Qwen3ForCausalLM`` and ``SiglipVisionModel`` with the projector and the
  anyres pack of the checkpoint's ``modeling_bee.py`` written out in torch.
  These tests run no remote code.
- The per-layer attention metadata that the model runner gives the model.

This module does not use the model code in ``src/``.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os

import torch
from torch import nn

MODEL_ID = "Open-Bee/Bee-8B-RL"
# The HF revision that the tests and the README pin.
REVISION = "ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "BEE_CHECKPOINT_PATH"

ARCHITECTURE = "BeeForConditionalGeneration"
IMAGE_TOKEN_ID = 151669

# The key prefixes of the checkpoint.
HF_TEXT_PREFIX = "model.language_model"
HF_LM_HEAD_KEY = "lm_head.weight"
HF_VISION_PREFIX = "model.vision_tower.vision_model"
HF_PROJECTOR_PREFIX = "model.multi_modal_projector"
HF_IMAGE_NEWLINE_KEY = "model.image_newline"


# ============================================================================
# Checkpoint
# ============================================================================


def local_checkpoint_dir() -> str | None:
    """Return ``BEE_CHECKPOINT_PATH`` if it is set, else None."""
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path} has no config.json. Point it at a snapshot "
            f"of {MODEL_ID} at revision {REVISION}."
        )
    return path


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the configs, code and weights of REVISION.

    Without ``BEE_CHECKPOINT_PATH``, this downloads REVISION (about 17 GB) from
    the HuggingFace Hub.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.py", "*.txt", "*.jinja"],
    )


def checkpoint_file(name: str) -> str:
    """Return the local path of one small file of the pinned checkpoint."""
    local = local_checkpoint_dir()
    if local is not None:
        return os.path.join(local, name)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_ID, name, revision=REVISION)


def read_config(checkpoint_dir: str) -> dict:
    """Return the ``config.json`` of a checkpoint directory as a dict."""
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


def pinned_config() -> dict:
    """Return the ``config.json`` of the pinned checkpoint as a dict."""
    with open(checkpoint_file("config.json")) as f:
        return json.load(f)


def weight_map_keys() -> set[str]:
    """Return the tensor names of the pinned checkpoint (from its index file)."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return set(json.load(f)["weight_map"])


# ============================================================================
# HF reference of the integration test (remote code)
# ============================================================================


def load_processor(checkpoint_dir: str):
    """Return the checkpoint's HF processor (``BeeProcessor``, remote code)."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(checkpoint_dir, trust_remote_code=True)


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the checkpoint's HF ``BeeForConditionalGeneration`` on CPU, in eval mode.

    The HF model builds its vision tower and its text model from the
    sub-configs, which keep the BF16 dtype of ``config.json``. The function sets
    the dtype of every sub-config, so that the FP32 reference is FP32
    everywhere.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(checkpoint_dir, trust_remote_code=True)
    for sub in (config, config.text_config, config.vision_config):
        sub.dtype = dtype
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_dir, config=config, dtype=dtype, trust_remote_code=True
    )
    wrong = sorted({str(p.dtype) for p in model.parameters() if p.dtype != dtype})
    assert not wrong, f"The HF model has parameters in {wrong}, not {dtype}."
    return model.eval()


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
        ``pixel_values`` (float32) and ``image_sizes`` (``[1, 2]``, height and
        width).
    """
    out = processor(
        text=[chat_text(processor, question)], images=[image], return_tensors="pt"
    )
    return {
        "ids": out["input_ids"][0].tolist(),
        "pixel_values": out["pixel_values"].to(torch.float32),
        "image_sizes": out["image_sizes"],
    }


def collapse_image_runs(
    ids: list[int], image_token_id: int = IMAGE_TOKEN_ID
) -> list[int]:
    """Collapse each run of image tokens to one image token.

    The HF processor expands one ``<image>`` into one contiguous run of the
    image token (the newline rows use the same id). vLLM expands the
    placeholder again.

    Example:
        >>> collapse_image_runs([1, 7, 7, 2], image_token_id=7)
        [1, 7, 2]
    """
    out: list[int] = []
    for t in ids:
        if t == image_token_id and out and out[-1] == image_token_id:
            continue
        out.append(t)
    return out


@torch.inference_mode()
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
    Each step keeps the logits of the last position only.

    Returns:
        ``[output_length, 1, vocab]`` float32 logits: row ``i`` selects
        generated token ``i``.
    """
    dtype = next(model.parameters()).dtype
    kwargs = {}
    if pixel_values is not None:
        kwargs = {"pixel_values": pixel_values.to(dtype), "image_sizes": image_sizes}
    input_ids = torch.tensor([ids], dtype=torch.long)
    past = None
    logits = []
    for step in range(output_length):
        out = model(
            input_ids=input_ids,
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
            **(kwargs if past is None else {}),
        )
        past = out.past_key_values
        step_logits = out.logits[:, -1, :].float()
        logits.append(step_logits)
        if teacher is not None:
            input_ids = torch.tensor([[teacher[step]]], dtype=torch.long)
        else:
            input_ids = step_logits.argmax(dim=-1, keepdim=True)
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


def make_image(width: int, height: int):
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
    sx, sy = width / 640, height / 480
    draw.ellipse([520 * sx, 40 * sy, 600 * sx, 120 * sy], fill=(255, 215, 0))
    draw.rectangle([150 * sx, 200 * sy, 330 * sx, 340 * sy], fill=(200, 40, 40))
    draw.polygon(
        [(130 * sx, 205 * sy), (240 * sx, 120 * sy), (350 * sx, 205 * sy)],
        fill=(110, 60, 30),
    )
    draw.rectangle([220 * sx, 270 * sy, 260 * sx, 340 * sy], fill=(80, 50, 20))
    draw.rectangle([170 * sx, 225 * sy, 205 * sx, 260 * sy], fill=(180, 220, 255))
    draw.rectangle([400 * sx, 230 * sy, 425 * sx, 330 * sy], fill=(100, 70, 40))
    draw.ellipse([360 * sx, 150 * sy, 465 * sx, 260 * sy], fill=(30, 120, 40))
    return image


def image_digest(image) -> str:
    """Return the SHA-256 of the image size, mode and pixels."""
    h = hashlib.sha256()
    h.update(f"{image.size}{image.mode}".encode())
    h.update(image.tobytes())
    return h.hexdigest()


# ============================================================================
# Independent anyres pack (the math of modeling_bee.py, written out)
# ============================================================================


def anyres_grid_shape(
    image_size: tuple[int, int], pinpoints: list[list[int]], tile_size: int
) -> tuple[int, int]:
    """Return the ``(rows, columns)`` tile grid of an image, as HF selects it."""
    from transformers.image_processing_utils import select_best_resolution

    height, width = select_best_resolution(list(image_size), pinpoints)
    return height // tile_size, width // tile_size


def unpad_image(tensor: torch.Tensor, original_size: tuple[int, int]) -> torch.Tensor:
    """Remove the padding rows or columns of a ``[C, H, W]`` feature grid."""
    original_height, original_width = original_size
    current_height, current_width = tensor.shape[1:]
    if original_width / original_height > current_width / current_height:
        new_height = int(round(original_height * (current_width / original_width), 7))
        padding = (current_height - new_height) // 2
        return tensor[:, padding : current_height - padding, :]
    new_width = int(round(original_width * (current_height / original_height), 7))
    padding = (current_width - new_width) // 2
    return tensor[:, :, padding : current_width - padding]


def pack_image_features(
    tile_features: torch.Tensor,
    image_size: tuple[int, int],
    pinpoints: list[list[int]],
    tile_size: int,
    grid_length: int,
    max_num_patches: int,
    image_newline: torch.Tensor,
) -> torch.Tensor:
    """Pack the projected tile features of one image as the HF model does.

    Args:
        tile_features: ``[tiles, grid_length**2, D]``, base tile first.
        image_size: ``(height, width)`` of the original image.
        image_newline: ``[D]``.

    Returns:
        ``[image_tokens, D]``: the base tile rows, then the unpadded (and, for
        a large grid, downscaled) grid rows with one newline row each.
    """
    base = tile_features[0]
    rest = tile_features[1:]
    rows, cols = anyres_grid_shape(image_size, pinpoints, tile_size)
    feat = rest.view(rows, cols, grid_length, grid_length, -1)
    feat = feat.permute(4, 0, 2, 1, 3).contiguous().flatten(1, 2).flatten(2, 3)
    feat = unpad_image(feat, image_size)
    channels, height, width = feat.shape
    ratio = math.sqrt(height * width / (max_num_patches * grid_length**2))
    if ratio > 1.1:
        feat = nn.functional.interpolate(
            feat[None], [int(height // ratio), int(width // ratio)], mode="bilinear"
        )[0]
    newline = image_newline[:, None, None].expand(*feat.shape[:-1], 1).to(feat.dtype)
    feat = torch.cat((feat, newline), dim=-1)
    feat = feat.flatten(1, 2).transpose(0, 1)
    return torch.cat((base, feat), dim=0)


# ============================================================================
# Tiny random checkpoint and independent reference (CPU tests)
# ============================================================================

#: The text config of the tiny checkpoint: 2 Qwen3 layers with 4 Q heads and
#: 2 KV heads of head_dim 128.
TINY_TEXT_CONFIG = {
    "model_type": "qwen3",
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "max_position_embeddings": 40960,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000,
    "rope_scaling": None,
    "hidden_act": "silu",
    "attention_bias": False,
    "use_sliding_window": False,
    "sliding_window": None,
    "vocab_size": 4096,
    "torch_dtype": "bfloat16",
}
#: The vision config of the tiny checkpoint: 2 SigLIP layers, 2 heads of
#: head_dim 64, and the 384 x 384 tiles of 14 x 14 patches of the pinned model.
TINY_VISION_CONFIG = {
    "model_type": "siglip_vision_model",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "num_channels": 3,
    "image_size": 384,
    "patch_size": 14,
    "hidden_act": "gelu_pytorch_tanh",
    "layer_norm_eps": 1e-06,
    "vision_use_head": False,
    "torch_dtype": "bfloat16",
}
#: The image token of the tiny checkpoint, inside its 4096-entry vocabulary.
TINY_IMAGE_TOKEN_ID = 4000


def tiny_config_json() -> dict:
    """Return the ``config.json`` of the tiny checkpoint.

    The top-level fields are those of the pinned checkpoint (pinpoints, anyres
    aspect ratio, feature layer and strategy), with the tiny sub-configs.
    """
    config = {
        key: value
        for key, value in pinned_config().items()
        if key not in ("text_config", "vision_config", "auto_map")
    }
    config["text_config"] = dict(TINY_TEXT_CONFIG)
    config["vision_config"] = dict(TINY_VISION_CONFIG)
    config["image_token_index"] = TINY_IMAGE_TOKEN_ID
    config["tie_word_embeddings"] = False
    return config


class ReferenceProjector(nn.Module):
    """The projector of ``modeling_bee.py``: LayerNorm, linear, GELU (erf), linear."""

    def __init__(self, vision_hidden: int, text_hidden: int):
        super().__init__()
        self.pre_norm = nn.LayerNorm(vision_hidden, eps=1e-06)
        self.linear_1 = nn.Linear(vision_hidden, text_hidden * 4, bias=True)
        self.linear_2 = nn.Linear(text_hidden * 4, text_hidden, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_1(self.pre_norm(x))
        return self.linear_2(nn.functional.gelu(x))


class ReferenceBee(nn.Module):
    """Bee from transformers parts, for the CPU tests.

    The text decoder is ``Qwen3ForCausalLM`` and the vision tower is
    ``SiglipVisionModel``. The projector, the anyres pack and the merge at the
    image token positions follow ``modeling_bee.py``. The parameter names map
    to the checkpoint keys through ``reference_key``.
    """

    def __init__(self, config: dict):
        super().__init__()
        from transformers import (
            Qwen3Config,
            Qwen3ForCausalLM,
            SiglipVisionConfig,
            SiglipVisionModel,
        )

        skip = ("torch_dtype", "model_type", "architectures")
        text = {k: v for k, v in config["text_config"].items() if k not in skip}
        vision = {k: v for k, v in config["vision_config"].items() if k not in skip}
        text_config = Qwen3Config(**text, tie_word_embeddings=False)
        text_config._attn_implementation = "eager"
        vision_config = SiglipVisionConfig(**vision)
        vision_config._attn_implementation = "eager"
        self.config = config
        self.language = Qwen3ForCausalLM(text_config)
        self.vision = SiglipVisionModel(vision_config)
        self.projector = ReferenceProjector(
            vision_config.hidden_size, text_config.hidden_size
        )
        self.image_newline = nn.Parameter(torch.zeros(text_config.hidden_size))

    def image_features(
        self, pixel_values: torch.Tensor, image_size: tuple[int, int]
    ) -> torch.Tensor:
        """Return the packed image rows ``[image_tokens, text_hidden]``."""
        dtype = next(self.parameters()).dtype
        vision = self.config["vision_config"]
        hidden = self.vision(
            pixel_values.to(dtype), output_hidden_states=True
        ).hidden_states[-1]
        projected = self.projector(hidden)
        grid = vision["image_size"] // vision["patch_size"]
        max_num_patches = int(self.config["vision_aspect_ratio"].strip("anyres_max_"))
        return pack_image_features(
            projected,
            image_size,
            self.config["image_grid_pinpoints"],
            vision["image_size"],
            grid,
            max_num_patches,
            self.image_newline,
        )

    def forward(
        self,
        ids: list[int],
        pixel_values: torch.Tensor | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Return the float32 logits of the last position of ``ids``."""
        input_ids = torch.tensor([ids], dtype=torch.long)
        embeds = self.language.get_input_embeddings()(input_ids)
        if pixel_values is not None:
            mask = input_ids[0] == self.config["image_token_index"]
            features = self.image_features(pixel_values, image_size)
            assert int(mask.sum()) == features.shape[0]
            embeds[0, mask] = features.to(embeds.dtype)
        logits = self.language(inputs_embeds=embeds).logits
        return logits[0, -1].float()


def reference_key(name: str) -> str:
    """Map a ``ReferenceBee`` parameter name to its checkpoint key.

    Example:
        >>> reference_key("language.model.norm.weight")
        'model.language_model.norm.weight'
        >>> reference_key("vision.vision_model.post_layernorm.bias")
        'model.vision_tower.vision_model.post_layernorm.bias'
    """
    for ours, theirs in (
        ("language.model.", "model.language_model."),
        ("language.lm_head.", "lm_head."),
        ("vision.", "model.vision_tower."),
        ("projector.", "model.multi_modal_projector."),
        ("image_newline", "model.image_newline"),
    ):
        if name.startswith(ours):
            rest = name[len(ours) :]
            # Some transformers versions build the SigLIP tower without the
            # "vision_model" level of the checkpoint names.
            if ours == "vision." and not rest.startswith("vision_model."):
                rest = "vision_model." + rest
            return theirs + rest
    raise KeyError(name)


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random Bee checkpoint (BF16) in the key layout of the pinned one.

    The norm weights get random values near 1, so that every norm changes its
    input.
    """
    from safetensors.torch import save_file

    config = tiny_config_json()
    torch.manual_seed(seed)
    model = ReferenceBee(config)
    state = {}
    for name, tensor in model.state_dict().items():
        if "norm" in name and name.endswith("weight"):
            tensor = 1.0 + 0.1 * torch.randn_like(tensor)
        elif "norm" in name and name.endswith("bias"):
            tensor = 0.1 * torch.randn_like(tensor)
        else:
            tensor = 0.05 * torch.randn_like(tensor)
        state[reference_key(name)] = tensor.to(torch.bfloat16).contiguous()
    os.makedirs(path, exist_ok=True)
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return path


def load_reference(checkpoint_dir: str, dtype: torch.dtype) -> ReferenceBee:
    """Build ``ReferenceBee`` with the tensors of a tiny checkpoint, in ``dtype``."""
    from safetensors.torch import load_file

    model = ReferenceBee(read_config(checkpoint_dir))
    tensors = load_file(os.path.join(checkpoint_dir, "model.safetensors"))
    state = {name: tensors[reference_key(name)] for name in model.state_dict()}
    model.load_state_dict(state)
    return model.to(dtype).eval()


def read_tensors(checkpoint_dir: str) -> dict:
    """Read every tensor of a single-file checkpoint on CPU, as stored."""
    from safetensors.torch import load_file

    return load_file(os.path.join(checkpoint_dir, "model.safetensors"))


# ============================================================================
# Attention metadata
# ============================================================================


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
