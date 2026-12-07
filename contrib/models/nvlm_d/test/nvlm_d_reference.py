# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared test helpers for the NVLM-D contrib folder.

* The checkpoint: the Hub id, the pinned revision, the checkpoint directory
  and the ``config.json`` fields at that revision.
* The CPU references. The checkpoint's own model code is remote code that the
  tests do not run. The text reference is the transformers
  ``Qwen2ForCausalLM`` with the ``language_model.*`` tensors of the checkpoint
  (the decoder class that the checkpoint builds from ``llm_config``). The
  vision reference is a plain torch transcription of the checkpoint's
  InternViT-6B (``modeling_intern_vit.py``: the 7 zero heads and the QK norm
  over the first 3200 dims), the v2 pixel shuffle and the ``mlp1`` projector
  (``modeling_nvlm_d.py``). It uses no code of ``src/``.
* The image prompt: a 896x448 picture drawn in code, its pixel values and the
  prompt ids before and after the image expansion.
* A tiny random checkpoint with the NVLM-D key names, and the attention
  metadata that the model runner gives, for the CPU unit tests.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from typing import Any, Iterable

import torch
import torch.nn.functional as F

MODEL_ID = "nvidia/NVLM-D-72B"
#: The HF revision that the tests, the README and the serve command pin.
REVISION = "11e9e0f8d265d65ddaa8f9445b6f55fdec9d686f"
#: A local snapshot of REVISION. Without it, the tests download REVISION.
CHECKPOINT_ENV = "NVLM_D_CHECKPOINT_PATH"
ARCHITECTURE = "NVLM_D"

TEXT_PREFIX = "language_model."
VISION_PREFIX = "vision_model."
PROJECTOR_PREFIX = "mlp1."

IMAGE_PLACEHOLDER = "<image>"
IMAGE_START = "<Image>"
IMAGE_END = "</Image>"
IMAGE_PAD = "<|vision_pad|>"
IMAGE_PAD_TOKEN_ID = 151654
IMAGE_SIZE = 448
#: Projected image rows of one 448x448 tile (32 x 32 patches, pixel shuffle
#: ratio 0.5).
TOKENS_PER_TILE = 256

#: The ``config.json`` fields that the implementation reads, at REVISION.
PINNED_CONFIG: dict[str, Any] = {
    "architectures": ["NVLM_D"],
    "downsample_ratio": 0.5,
    "dynamic_image_size": True,
    "force_image_size": 448,
    "max_dynamic_patch": 6,
    "min_dynamic_patch": 1,
    "model_type": "NVLM_D",
    "ps_version": "v2",
    "select_layer": -1,
    "template": "chatml",
    "torch_dtype": "bfloat16",
    "use_thumbnail": True,
    "llm_config": {
        "architectures": ["Qwen2ForCausalLM"],
        "attention_bias": True,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "hidden_act": "silu",
        "hidden_size": 8192,
        "intermediate_size": 29568,
        "max_position_embeddings": 32768,
        "mlp_bias": False,
        "model_type": "llama",
        "num_attention_heads": 64,
        "num_hidden_layers": 80,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": {"factor": 3.0, "type": "dynamic"},
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 152064,
    },
    "vision_config": {
        "architectures": ["InternVisionModel"],
        "hidden_act": "gelu",
        "hidden_size": 3200,
        "image_size": 448,
        "intermediate_size": 12800,
        "layer_norm_eps": 1e-06,
        "model_type": "intern_vit_6b",
        "norm_type": "rms_norm",
        "num_attention_heads": 25,
        "num_channels": 3,
        "num_hidden_layers": 45,
        "patch_size": 14,
        "qk_normalization": True,
        "qkv_bias": False,
        "torch_dtype": "bfloat16",
    },
}

#: The checkpoint's InternViT code pads the 25 heads with this many zero heads
#: (a constant there, not a config field).
NUM_DUMMY_HEADS = 7


def pinned_config() -> dict[str, Any]:
    """Return a deep copy of PINNED_CONFIG, so a test can change it."""
    return copy.deepcopy(PINNED_CONFIG)


# ---------------------------------------------------------------------------
# Checkpoint access
# ---------------------------------------------------------------------------


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the checkpoint at REVISION.

    ``NVLM_D_CHECKPOINT_PATH`` wins. Without it, download REVISION from the
    HuggingFace Hub (about 177 GB) into the local Hub cache.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path} has no config.json. Point it at a "
                f"snapshot of {MODEL_ID} at revision {REVISION}."
            )
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


def read_config(checkpoint_dir: str) -> dict[str, Any]:
    """Return the ``config.json`` of a checkpoint directory."""
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


def weight_map(checkpoint_dir: str) -> dict[str, str]:
    """Return ``tensor name -> safetensors file`` of a checkpoint directory."""
    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    from safetensors import safe_open

    with safe_open(
        os.path.join(checkpoint_dir, "model.safetensors"), framework="pt"
    ) as f:
        return {key: "model.safetensors" for key in f.keys()}


def load_tensors(
    checkpoint_dir: str, keys: Iterable[str], dtype: torch.dtype | None = None
) -> dict[str, torch.Tensor]:
    """Read the named tensors from the shards. Optionally cast them."""
    from safetensors import safe_open

    files = weight_map(checkpoint_dir)
    by_file: dict[str, list[str]] = {}
    for key in keys:
        by_file.setdefault(files[key], []).append(key)
    out: dict[str, torch.Tensor] = {}
    for file_name, names in sorted(by_file.items()):
        with safe_open(
            os.path.join(checkpoint_dir, file_name), framework="pt", device="cpu"
        ) as f:
            for name in names:
                tensor = f.get_tensor(name)
                out[name] = tensor.to(dtype) if dtype is not None else tensor
    return out


def load_prefixed(
    checkpoint_dir: str, prefix: str, dtype: torch.dtype | None = None
) -> dict[str, torch.Tensor]:
    """Read all tensors whose name starts with ``prefix``, without the prefix."""
    keys = [k for k in weight_map(checkpoint_dir) if k.startswith(prefix)]
    return {
        k[len(prefix) :]: v
        for k, v in load_tensors(checkpoint_dir, keys, dtype).items()
    }


# ---------------------------------------------------------------------------
# Text reference (transformers Qwen2)
# ---------------------------------------------------------------------------


def qwen2_config(llm_config: dict[str, Any]):
    """Build the transformers ``Qwen2Config`` of the text decoder.

    The checkpoint sets dynamic NTK RoPE scaling, which keeps the default RoPE
    for a sequence of at most ``max_position_embeddings`` tokens. The tests
    stay far below that length, so the reference uses the default RoPE with
    ``rope_theta`` (``test_config.py`` checks that the two give the same
    tables).
    """
    from transformers import Qwen2Config

    rope_theta = llm_config.get("rope_theta")
    if rope_theta is None:
        rope_theta = (llm_config.get("rope_parameters") or {})["rope_theta"]
    config = Qwen2Config(
        vocab_size=llm_config["vocab_size"],
        hidden_size=llm_config["hidden_size"],
        intermediate_size=llm_config["intermediate_size"],
        num_hidden_layers=llm_config["num_hidden_layers"],
        num_attention_heads=llm_config["num_attention_heads"],
        num_key_value_heads=llm_config["num_key_value_heads"],
        hidden_act=llm_config.get("hidden_act", "silu"),
        max_position_embeddings=llm_config["max_position_embeddings"],
        rms_norm_eps=llm_config["rms_norm_eps"],
        tie_word_embeddings=llm_config.get("tie_word_embeddings", False),
        rope_parameters={"rope_type": "default", "rope_theta": rope_theta},
        use_sliding_window=False,
    )
    config._attn_implementation = "sdpa"
    return config


def build_text_model(
    checkpoint_dir: str, llm_config: dict[str, Any], dtype: torch.dtype
):
    """Build the transformers ``Qwen2ForCausalLM`` with the checkpoint weights."""
    from transformers import Qwen2ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    config = qwen2_config(llm_config)
    with torch.device("meta"):
        model = Qwen2ForCausalLM(config)
    state = load_prefixed(checkpoint_dir, TEXT_PREFIX, dtype)
    model.load_state_dict(state, strict=True, assign=True)
    # The rotary buffers are not in the checkpoint. Build them on the CPU.
    model.model.rotary_emb = Qwen2RotaryEmbedding(config=config)
    return model.eval()


@torch.no_grad()
def text_logits(
    model,
    input_ids: list[int],
    output_length: int,
    image_embeds: torch.Tensor | None = None,
    image_token_id: int | None = None,
    teacher: list[int] | None = None,
) -> torch.Tensor:
    """Prefill the prompt and decode ``output_length`` steps with the KV cache.

    The image rows replace the embeddings at the ``image_token_id`` positions,
    as the checkpoint's ``NVLM_D_Model`` does.

    Args:
        model: The transformers ``Qwen2ForCausalLM``.
        input_ids: The prompt ids, with the image already expanded.
        output_length: The number of generated tokens.
        image_embeds: ``[num_image_rows, hidden]``, the projected image rows.
        image_token_id: The ``<|vision_pad|>`` id.
        teacher: The tokens to feed at each step. None feeds the argmax.

    Returns:
        FP32 logits ``[output_length, 1, vocab]``.
    """
    from transformers import DynamicCache

    ids = torch.tensor([input_ids], dtype=torch.long)
    embeds = model.model.embed_tokens(ids)
    if image_embeds is not None:
        mask = ids[0] == image_token_id
        if int(mask.sum()) != image_embeds.shape[0]:
            raise ValueError(
                f"The prompt has {int(mask.sum())} image tokens, but the encoder "
                f"gives {image_embeds.shape[0]} rows."
            )
        embeds[0, mask] = image_embeds.to(embeds.dtype)

    out = model(inputs_embeds=embeds, past_key_values=DynamicCache(), use_cache=True)
    steps = [out.logits[:, -1, :].float()]
    for step in range(output_length - 1):
        if teacher is not None:
            token = int(teacher[step])
        else:
            token = int(steps[-1].argmax(-1))
        out = model(
            input_ids=torch.tensor([[token]], dtype=torch.long),
            past_key_values=out.past_key_values,
            use_cache=True,
        )
        steps.append(out.logits[:, -1, :].float())
    return torch.stack(steps, dim=0)


# ---------------------------------------------------------------------------
# Vision reference (plain torch transcription of the checkpoint's code)
# ---------------------------------------------------------------------------


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, var: torch.Tensor | None = None
) -> torch.Tensor:
    """``InternRMSNorm``: normalize in FP32, cast back, multiply by the weight.

    ``var`` is an external variance (the QK norm over the real dims).
    """
    dtype = x.dtype
    x32 = x.float()
    if var is None:
        var = x32.pow(2).mean(-1, keepdim=True)
    x32 = x32 * torch.rsqrt(var + eps)
    return x32.to(dtype) * weight


def vision_attention(
    x: torch.Tensor,
    w: dict[str, torch.Tensor],
    num_heads: int,
    num_dummy_heads: int,
    eps: float,
) -> torch.Tensor:
    """``InternAttention._naive_attn`` with the zero heads and the QK norm.

    The QKV weight holds ``num_heads + num_dummy_heads`` heads. The QK norm
    divides the sum of squares of the first ``hidden`` dims by ``hidden`` and
    normalizes all padded dims with it.
    """
    b, n, c = x.shape
    hd = c // num_heads
    heads = num_heads + num_dummy_heads
    qkv = (x @ w["attn.qkv.weight"].T).reshape(b, n, 3, heads, hd)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # [b, heads, n, hd] each
    q_flat = q.transpose(1, 2).flatten(-2, -1)
    k_flat = k.transpose(1, 2).flatten(-2, -1)
    q_var = q_flat[:, :, :c].float().pow(2).sum(-1, keepdim=True) / c
    k_var = k_flat[:, :, :c].float().pow(2).sum(-1, keepdim=True) / c
    q = rms_norm(q_flat, w["attn.q_norm.weight"], eps, q_var)
    k = rms_norm(k_flat, w["attn.k_norm.weight"], eps, k_var)
    q = q.view(b, n, heads, hd).transpose(1, 2)
    k = k.view(b, n, heads, hd).transpose(1, 2)
    attn = torch.softmax((q * hd**-0.5) @ k.transpose(-2, -1), dim=-1)
    out = (attn @ v).transpose(1, 2).reshape(b, n, -1)
    return out @ w["attn.proj.weight"].T + w["attn.proj.bias"]


def vision_mlp(x: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
    """fc1, exact GELU, fc2, each with a bias."""
    h = F.gelu(x @ w["mlp.fc1.weight"].T + w["mlp.fc1.bias"])
    return h @ w["mlp.fc2.weight"].T + w["mlp.fc2.bias"]


def vision_layer(
    x: torch.Tensor,
    w: dict[str, torch.Tensor],
    num_heads: int,
    num_dummy_heads: int,
    eps: float,
) -> torch.Tensor:
    """Pre-norm encoder layer with layer scale (no drop path at inference)."""
    attn = vision_attention(
        rms_norm(x, w["norm1.weight"], eps), w, num_heads, num_dummy_heads, eps
    )
    x = x + attn * w["ls1"]
    return x + vision_mlp(rms_norm(x, w["norm2.weight"], eps), w) * w["ls2"]


def pixel_shuffle_v2(x: torch.Tensor, scale: float) -> torch.Tensor:
    """``NVLM_D_Model.pixel_shuffle`` with ``ps_version`` v2."""
    n, w, h, c = x.shape
    x = x.view(n, w, int(h * scale), int(c / scale))
    x = x.permute(0, 2, 1, 3).contiguous()
    x = x.view(n, int(h * scale), int(w * scale), int(c / (scale * scale)))
    return x.permute(0, 2, 1, 3).contiguous()


def _layer_weights(state: dict[str, torch.Tensor], layer: int) -> dict:
    prefix = f"encoder.layers.{layer}."
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


@torch.no_grad()
def vision_features(
    vision_state: dict[str, torch.Tensor],
    projector_state: dict[str, torch.Tensor],
    pixel_values: torch.Tensor,
    vision_config: dict[str, Any],
    downsample_ratio: float,
) -> torch.Tensor:
    """Run InternViT, drop the CLS row, pixel-shuffle and run ``mlp1``.

    This is ``NVLM_D_Model.extract_feature`` with ``select_layer`` -1, in the
    dtype of the state. At the tile size the patch grid equals the grid of the
    stored position embedding, so the position embedding needs no
    interpolation.

    Args:
        vision_state: The ``vision_model.*`` tensors without the prefix.
        projector_state: The ``mlp1.*`` tensors without the prefix.
        pixel_values: ``[tiles, 3, size, size]``.
        vision_config: The ``vision_config`` fields of ``config.json``.
        downsample_ratio: The top-level ``downsample_ratio``.

    Returns:
        ``[tiles, rows_per_tile, llm_hidden]``.
    """
    dtype = vision_state["embeddings.patch_embedding.weight"].dtype
    eps = vision_config["layer_norm_eps"]
    num_heads = vision_config["num_attention_heads"]
    num_dummy = vision_config.get("num_dummy_heads", NUM_DUMMY_HEADS)

    x = F.conv2d(
        pixel_values.to(dtype),
        vision_state["embeddings.patch_embedding.weight"],
        vision_state["embeddings.patch_embedding.bias"],
        stride=vision_config["patch_size"],
    )
    b = x.shape[0]
    x = x.flatten(2).transpose(1, 2)
    cls = vision_state["embeddings.class_embedding"].expand(b, 1, -1).to(dtype)
    x = torch.cat([cls, x], dim=1) + vision_state["embeddings.position_embedding"]

    for layer in range(vision_config["num_hidden_layers"]):
        x = vision_layer(
            x, _layer_weights(vision_state, layer), num_heads, num_dummy, eps
        )

    x = x[:, 1:, :]
    grid = int(math.isqrt(x.shape[1]))
    x = x.reshape(b, grid, grid, -1)
    x = pixel_shuffle_v2(x, downsample_ratio)
    x = x.reshape(b, -1, x.shape[-1])

    # mlp1: LayerNorm (eps 1e-5), Linear, GELU, Linear, no Linear bias.
    p = projector_state
    x = F.layer_norm(x, (x.shape[-1],), p["0.weight"], p["0.bias"], eps=1e-5)
    x = F.gelu(x @ p["1.weight"].T)
    return x @ p["3.weight"].T


def image_features(
    checkpoint_dir: str,
    config: dict[str, Any],
    pixel_values: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Load the vision tower in ``dtype`` and return ``[rows, llm_hidden]``."""
    vision_state = load_prefixed(checkpoint_dir, VISION_PREFIX, dtype)
    projector_state = load_prefixed(checkpoint_dir, PROJECTOR_PREFIX, dtype)
    feats = vision_features(
        vision_state,
        projector_state,
        pixel_values,
        config["vision_config"],
        config["downsample_ratio"],
    )
    return feats.reshape(-1, feats.shape[-1])


# ---------------------------------------------------------------------------
# Image prompt
# ---------------------------------------------------------------------------


def make_image():
    """Draw the 896x448 test picture: colored shapes on a light ground.

    The 2:1 picture makes 2 tiles and the thumbnail tile with the checkpoint
    settings (``max_dynamic_patch`` 6, ``use_thumbnail``), so the prompt holds
    the tile tags ``<tile_1>``, ``<tile_2>`` and ``<tile_global_thumbnail>``.
    """
    from PIL import Image, ImageDraw

    width, height = 2 * IMAGE_SIZE, IMAGE_SIZE
    image = Image.new("RGB", (width, height), (235, 238, 242))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 330, width, height), fill=(96, 160, 72))
    draw.ellipse((40, 60, 200, 220), fill=(220, 40, 40))
    draw.rectangle((250, 80, 400, 230), fill=(40, 80, 210))
    draw.polygon([(520, 320), (640, 230), (760, 320)], fill=(250, 200, 30))
    draw.ellipse((700, 40, 840, 180), fill=(250, 150, 20))
    return image


def image_digest(image) -> str:
    """Return the SHA-256 of the RGB pixels, for the golden cache key."""
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def pixel_values(image, config: dict[str, Any]) -> torch.Tensor:
    """Return the ``[tiles, 3, 448, 448]`` FP32 pixels of ``image``.

    This is the transform of vLLM's InternVL-family processor (the processor
    of this architecture) with the checkpoint settings: the dynamic tiling,
    the thumbnail tile, a BICUBIC resize and the ImageNet normalization.
    """
    from vllm.transformers_utils.processors.internvl import (
        image_to_pixel_values_internvl,
    )

    return image_to_pixel_values_internvl(
        image,
        input_size=IMAGE_SIZE,
        min_num=config["min_dynamic_patch"],
        max_num=config["max_dynamic_patch"],
        use_thumbnail=config["use_thumbnail"],
    )


def image_replacement_text(num_tiles: int, use_thumbnail: bool = True) -> str:
    """Return the text that vLLM's NVLM-D processor puts in place of ``<image>``.

    Each tile gets its tag and 256 ``<|vision_pad|>`` tokens. The last tile is
    the thumbnail when ``use_thumbnail`` is set.
    """
    tags = [f"<tile_{i}>" for i in range(1, num_tiles)]
    if use_thumbnail:
        tags.append("<tile_global_thumbnail>")
    body = "".join(tag + IMAGE_PAD * TOKENS_PER_TILE for tag in tags)
    return IMAGE_START + body + IMAGE_END


def image_prompt_ids(
    tokenizer, text: str, num_tiles: int, use_thumbnail: bool = True
) -> tuple[list[int], list[int]]:
    """Return the ids of an image prompt before and after the image expansion.

    ``text`` holds one ``<image>\\n`` placeholder. Each part of the text is
    encoded on its own, so the placeholder keeps its own token ids. vLLM's
    processor replaces the ids of ``<image>\\n`` with the ids of the
    replacement text and of a newline, which it also encodes on their own.

    Returns:
        ``(collapsed, expanded)``: the ids to send to vLLM, and the ids that
        the reference runs and that vLLM must produce.
    """
    placeholder = IMAGE_PLACEHOLDER + "\n"
    prefix, suffix = text.split(placeholder)

    def encode(part: str) -> list[int]:
        return tokenizer.encode(part, add_special_tokens=False) if part else []

    replacement = encode(image_replacement_text(num_tiles, use_thumbnail))
    collapsed = encode(prefix) + encode(placeholder) + encode(suffix)
    expanded = encode(prefix) + replacement + encode("\n") + encode(suffix)
    return collapsed, expanded


# ---------------------------------------------------------------------------
# Tiny random checkpoint for the CPU unit tests
# ---------------------------------------------------------------------------

#: 4 Q heads and 2 KV heads of size 64: TP 4 gives each rank 1 Q head and 1
#: KV head, and each KV head is on 2 ranks, the per-rank geometry of the real
#: model at TP 64. The llm_config keeps the layout of the checkpoint
#: (``model_type`` llama, ``attention_bias``, dynamic RoPE scaling).
TINY_TEXT_CONFIG: dict[str, Any] = {
    "architectures": ["Qwen2ForCausalLM"],
    "attention_bias": True,
    "hidden_act": "silu",
    "hidden_size": 256,
    "intermediate_size": 512,
    "max_position_embeddings": 4096,
    "mlp_bias": False,
    "model_type": "llama",
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_scaling": {"factor": 3.0, "type": "dynamic"},
    "rope_theta": 1000000.0,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 2048,
}

#: 5 heads and 1 zero head pad to 6 heads (3 on each of 2 encoder TP ranks),
#: as the 25 heads and 7 zero heads of the real tower give 4 heads on each of
#: 8 ranks. A 56x56 tile has 16 patches (17 rows with the CLS row) and 4 image
#: rows after the pixel shuffle.
TINY_VISION_CONFIG: dict[str, Any] = {
    "hidden_act": "gelu",
    "hidden_size": 80,
    "image_size": 56,
    "intermediate_size": 160,
    "layer_norm_eps": 1e-06,
    "norm_type": "rms_norm",
    "num_attention_heads": 5,
    "num_channels": 3,
    "num_dummy_heads": 1,
    "num_hidden_layers": 2,
    "patch_size": 14,
    "qk_normalization": True,
    "qkv_bias": False,
    "torch_dtype": "bfloat16",
}

TINY_TOKENS_PER_TILE = 4


def tiny_config_json() -> dict[str, Any]:
    """Return the ``config.json`` of the tiny checkpoint."""
    config = pinned_config()
    config["force_image_size"] = TINY_VISION_CONFIG["image_size"]
    config["llm_config"] = dict(TINY_TEXT_CONFIG)
    config["vision_config"] = dict(TINY_VISION_CONFIG)
    return config


def tiny_state(seed: int = 42) -> dict[str, torch.Tensor]:
    """Return random BF16 weights with the checkpoint key names.

    The zero head of the vision tower has zero QKV rows, zero QK norm weights
    and zero output projection columns.
    """
    gen = torch.Generator().manual_seed(seed)
    t, v = TINY_TEXT_CONFIG, TINY_VISION_CONFIG
    h, inter, vocab = t["hidden_size"], t["intermediate_size"], t["vocab_size"]
    head_dim = h // t["num_attention_heads"]
    q_size, kv_size = h, t["num_key_value_heads"] * head_dim
    vh, vinter = v["hidden_size"], v["intermediate_size"]
    vhd = vh // v["num_attention_heads"]
    padded = (v["num_attention_heads"] + v["num_dummy_heads"]) * vhd
    grid = v["image_size"] // v["patch_size"]
    shuffled = vh * 4

    def rnd(*shape, scale=0.05, offset=0.0):
        return torch.randn(*shape, generator=gen) * scale + offset

    text = "language_model.model"
    state = {
        f"{text}.embed_tokens.weight": rnd(vocab, h, scale=0.5),
        f"{text}.norm.weight": rnd(h, scale=0.1, offset=1.0),
        "language_model.lm_head.weight": rnd(vocab, h, scale=0.05),
    }
    for layer in range(t["num_hidden_layers"]):
        p = f"{text}.layers.{layer}"
        state.update(
            {
                f"{p}.input_layernorm.weight": rnd(h, scale=0.1, offset=1.0),
                f"{p}.post_attention_layernorm.weight": rnd(h, scale=0.1, offset=1.0),
                f"{p}.self_attn.q_proj.weight": rnd(q_size, h),
                f"{p}.self_attn.q_proj.bias": rnd(q_size, scale=0.1),
                f"{p}.self_attn.k_proj.weight": rnd(kv_size, h),
                f"{p}.self_attn.k_proj.bias": rnd(kv_size, scale=0.1),
                f"{p}.self_attn.v_proj.weight": rnd(kv_size, h),
                f"{p}.self_attn.v_proj.bias": rnd(kv_size, scale=0.1),
                f"{p}.self_attn.o_proj.weight": rnd(h, q_size),
                f"{p}.mlp.gate_proj.weight": rnd(inter, h),
                f"{p}.mlp.up_proj.weight": rnd(inter, h),
                f"{p}.mlp.down_proj.weight": rnd(h, inter),
            }
        )

    vision = "vision_model"
    state.update(
        {
            f"{vision}.embeddings.class_embedding": rnd(1, 1, vh, scale=0.5),
            f"{vision}.embeddings.patch_embedding.weight": rnd(
                vh, v["num_channels"], v["patch_size"], v["patch_size"], scale=0.02
            ),
            f"{vision}.embeddings.patch_embedding.bias": rnd(vh, scale=0.1),
            f"{vision}.embeddings.position_embedding": rnd(
                1, grid * grid + 1, vh, scale=0.5
            ),
        }
    )
    real = v["num_attention_heads"] * vhd
    for layer in range(v["num_hidden_layers"]):
        p = f"{vision}.encoder.layers.{layer}"
        qkv = rnd(3 * padded, vh, scale=0.1)
        for block in range(3):
            qkv[block * padded + real : (block + 1) * padded] = 0
        q_norm = rnd(padded, scale=0.1, offset=1.0)
        k_norm = rnd(padded, scale=0.1, offset=1.0)
        q_norm[real:] = 0
        k_norm[real:] = 0
        proj = rnd(vh, padded, scale=0.1)
        proj[:, real:] = 0
        state.update(
            {
                f"{p}.norm1.weight": rnd(vh, scale=0.1, offset=1.0),
                f"{p}.norm2.weight": rnd(vh, scale=0.1, offset=1.0),
                f"{p}.attn.qkv.weight": qkv,
                f"{p}.attn.q_norm.weight": q_norm,
                f"{p}.attn.k_norm.weight": k_norm,
                f"{p}.attn.proj.weight": proj,
                f"{p}.attn.proj.bias": rnd(vh, scale=0.1),
                f"{p}.mlp.fc1.weight": rnd(vinter, vh, scale=0.1),
                f"{p}.mlp.fc1.bias": rnd(vinter, scale=0.1),
                f"{p}.mlp.fc2.weight": rnd(vh, vinter, scale=0.1),
                f"{p}.mlp.fc2.bias": rnd(vh, scale=0.1),
                f"{p}.ls1": rnd(vh, scale=0.1, offset=0.5),
                f"{p}.ls2": rnd(vh, scale=0.1, offset=0.5),
            }
        )
    state.update(
        {
            "mlp1.0.weight": rnd(shuffled, scale=0.1, offset=1.0),
            "mlp1.0.bias": rnd(shuffled, scale=0.1),
            "mlp1.1.weight": rnd(inter, shuffled, scale=0.05),
            "mlp1.3.weight": rnd(h, inter, scale=0.05),
        }
    )
    return {k: x.to(torch.bfloat16).contiguous() for k, x in state.items()}


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Write the tiny checkpoint (config.json and one safetensors file)."""
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(tiny_config_json(), f, indent=2)
    save_file(tiny_state(seed), os.path.join(path, "model.safetensors"))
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
        block_table: ``[B, max_blocks_per_seq]`` int32 block table, -1 pads.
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
