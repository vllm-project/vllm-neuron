# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared test helpers for the H2OVL-Mississippi contrib folder.

* The checkpoint: the Hub id, the pinned revision, the checkpoint directory
  and the ``config.json`` fields at that revision.
* The CPU references. The checkpoint's own model code is remote code that the
  tests do not run. The text reference is the transformers
  ``MistralForCausalLM`` with the ``language_model.*`` tensors of the
  checkpoint (the decoder class that the checkpoint builds from
  ``llm_config``). The vision reference is a plain torch transcription of the
  checkpoint's InternViT encoder, the pixel shuffle and the ``mlp1``
  projector. It uses no code of ``src/``.
* The image prompt: a 448x448 picture drawn in code, its pixel values and the
  prompt ids before and after the image expansion.
* A tiny random checkpoint with the H2OVL key names, and the attention metadata
  that the model runner gives, for the CPU unit tests.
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

MODEL_ID = "h2oai/h2ovl-mississippi-2b"
#: The HF revision that the tests, the README and the serve command pin.
REVISION = "50fe0c0661b595aaf709a8a6b92fc5c207a681e4"
#: A local snapshot of REVISION. Without it, the tests download REVISION.
CHECKPOINT_ENV = "H2OVL_CHAT_CHECKPOINT_PATH"
ARCHITECTURE = "H2OVLChatModel"

TEXT_PREFIX = "language_model."
VISION_PREFIX = "vision_model."
PROJECTOR_PREFIX = "mlp1."

IMAGE_PLACEHOLDER = "<image>"
IMG_START = "<img>"
IMG_END = "</img>"
IMG_CONTEXT = "<IMG_CONTEXT>"
IMAGE_SIZE = 448
#: Image tokens of one 448x448 tile (32 x 32 patches, pixel shuffle ratio 0.5).
TOKENS_PER_TILE = 256

#: The ``config.json`` fields that the implementation reads, at REVISION.
PINNED_CONFIG: dict[str, Any] = {
    "architectures": ["H2OVLChatModel"],
    "downsample_ratio": 0.5,
    "dynamic_image_size": True,
    "force_image_size": 448,
    "max_dynamic_patch": 6,
    "min_dynamic_patch": 1,
    "model_type": "h2ovl_chat",
    "pad2square": False,
    "ps_version": "v2",
    "select_layer": -1,
    "template": "h2ogpt2",
    "torch_dtype": "bfloat16",
    "use_backbone_lora": 0,
    "use_llm_lora": 0,
    "use_thumbnail": True,
    "use_msac": True,
    "llm_config": {
        "architectures": ["MistralForCausalLM"],
        "bos_token_id": 1,
        "eos_token_id": 2,
        "hidden_act": "silu",
        "hidden_size": 2560,
        "intermediate_size": 6912,
        "max_position_embeddings": 8192,
        "model_type": "mistral",
        "num_attention_heads": 32,
        "num_hidden_layers": 24,
        "num_key_value_heads": 8,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-05,
        "rope_theta": 10000,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 32010,
    },
    "vision_config": {
        "architectures": ["InternVisionModel"],
        "hidden_act": "gelu",
        "hidden_size": 1024,
        "image_size": 448,
        "intermediate_size": 4096,
        "layer_norm_eps": 1e-06,
        "model_type": "intern_vit_6b",
        "norm_type": "layer_norm",
        "num_attention_heads": 16,
        "num_channels": 3,
        "num_hidden_layers": 24,
        "patch_size": 14,
        "qk_normalization": False,
        "qkv_bias": True,
        "torch_dtype": "bfloat16",
    },
}


def pinned_config() -> dict[str, Any]:
    """Return a deep copy of PINNED_CONFIG, so a test can change it."""
    return copy.deepcopy(PINNED_CONFIG)


# ---------------------------------------------------------------------------
# Checkpoint access
# ---------------------------------------------------------------------------


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the checkpoint at REVISION.

    ``H2OVL_CHAT_CHECKPOINT_PATH`` wins. Without it, download REVISION from the
    HuggingFace Hub (about 4.3 GB) into the local Hub cache.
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
    for file_name, names in by_file.items():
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
# Text reference (transformers Mistral)
# ---------------------------------------------------------------------------


def mistral_config(llm_config: dict[str, Any]):
    """Build the transformers ``MistralConfig`` of the text decoder."""
    from transformers import MistralConfig

    rope_theta = llm_config.get("rope_theta")
    if rope_theta is None:
        rope_theta = (llm_config.get("rope_parameters") or {})["rope_theta"]
    hidden = llm_config["hidden_size"]
    heads = llm_config["num_attention_heads"]
    config = MistralConfig(
        vocab_size=llm_config["vocab_size"],
        hidden_size=hidden,
        intermediate_size=llm_config["intermediate_size"],
        num_hidden_layers=llm_config["num_hidden_layers"],
        num_attention_heads=heads,
        num_key_value_heads=llm_config["num_key_value_heads"],
        head_dim=llm_config.get("head_dim") or hidden // heads,
        hidden_act=llm_config.get("hidden_act", "silu"),
        max_position_embeddings=llm_config["max_position_embeddings"],
        rms_norm_eps=llm_config["rms_norm_eps"],
        tie_word_embeddings=llm_config.get("tie_word_embeddings", False),
        rope_parameters={"rope_type": "default", "rope_theta": float(rope_theta)},
        sliding_window=None,
    )
    config._attn_implementation = "sdpa"
    return config


def build_text_model(
    checkpoint_dir: str, llm_config: dict[str, Any], dtype: torch.dtype
):
    """Build the transformers ``MistralForCausalLM`` with the checkpoint weights."""
    from transformers import MistralForCausalLM
    from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding

    config = mistral_config(llm_config)
    with torch.device("meta"):
        model = MistralForCausalLM(config)
    state = load_prefixed(checkpoint_dir, TEXT_PREFIX, dtype)
    if config.tie_word_embeddings:
        state.setdefault("lm_head.weight", state["model.embed_tokens.weight"])
    model.load_state_dict(state, strict=True, assign=True)
    # The rotary buffers are not in the checkpoint. Build them on the CPU.
    model.model.rotary_emb = MistralRotaryEmbedding(config=config)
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

    Args:
        model: The transformers ``MistralForCausalLM``.
        input_ids: The prompt ids, with the image already expanded.
        output_length: The number of generated tokens.
        image_embeds: ``[num_image_tokens, hidden]``, the image tokens that
            replace the ``image_token_id`` rows.
        image_token_id: The ``<IMG_CONTEXT>`` id.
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
# Vision reference (plain torch transcription of the checkpoint's encoder)
# ---------------------------------------------------------------------------


def vision_attention(
    x: torch.Tensor, w: dict[str, torch.Tensor], num_heads: int
) -> torch.Tensor:
    """Fused QKV with bias, softmax attention over all rows, output projection."""
    b, n, c = x.shape
    hd = c // num_heads
    qkv = x @ w["attn.qkv.weight"].T + w["attn.qkv.bias"]
    q, k, v = qkv.split(c, dim=-1)
    q = q.view(b, n, num_heads, hd).transpose(1, 2)
    k = k.view(b, n, num_heads, hd).transpose(1, 2)
    v = v.view(b, n, num_heads, hd).transpose(1, 2)
    attn = torch.softmax((q * hd**-0.5) @ k.transpose(-2, -1), dim=-1)
    out = (attn @ v).transpose(1, 2).reshape(b, n, c)
    return out @ w["attn.proj.weight"].T + w["attn.proj.bias"]


def vision_mlp(x: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
    """fc1, exact GELU, fc2, each with a bias."""
    h = F.gelu(x @ w["mlp.fc1.weight"].T + w["mlp.fc1.bias"])
    return h @ w["mlp.fc2.weight"].T + w["mlp.fc2.bias"]


def vision_layer(
    x: torch.Tensor, w: dict[str, torch.Tensor], num_heads: int, eps: float
) -> torch.Tensor:
    """Pre-norm encoder layer (LayerNorm) with layer scale."""
    c = x.shape[-1]
    h = F.layer_norm(x, (c,), w["norm1.weight"], w["norm1.bias"], eps)
    x = x + vision_attention(h, w, num_heads) * w["ls1"]
    h = F.layer_norm(x, (c,), w["norm2.weight"], w["norm2.bias"], eps)
    return x + vision_mlp(h, w) * w["ls2"]


def pixel_shuffle_v2(x: torch.Tensor, scale: float) -> torch.Tensor:
    """The pixel shuffle of the checkpoint with ``ps_version`` v2."""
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
    """Run the encoder, the pixel shuffle and ``mlp1`` in the state dtype.

    At the 448x448 tile size the patch grid equals the grid of the stored
    position embedding, so the position embedding needs no interpolation.

    Args:
        vision_state: The ``vision_model.*`` tensors without the prefix.
        projector_state: The ``mlp1.*`` tensors without the prefix.
        pixel_values: ``[tiles, 3, size, size]``.
        vision_config: The ``vision_config`` fields of ``config.json``.
        downsample_ratio: The top-level ``downsample_ratio``.

    Returns:
        ``[tiles, tokens_per_tile, llm_hidden]``.
    """
    dtype = vision_state["embeddings.patch_embedding.weight"].dtype
    eps = vision_config["layer_norm_eps"]
    num_heads = vision_config["num_attention_heads"]

    x = F.conv2d(
        pixel_values.to(dtype),
        vision_state["embeddings.patch_embedding.weight"],
        vision_state["embeddings.patch_embedding.bias"],
        stride=vision_config["patch_size"],
    )
    b = x.shape[0]
    x = x.flatten(2).transpose(1, 2)
    cls = vision_state["embeddings.class_embedding"].expand(b, 1, -1)
    x = torch.cat([cls, x], dim=1) + vision_state["embeddings.position_embedding"]

    for layer in range(vision_config["num_hidden_layers"]):
        x = vision_layer(x, _layer_weights(vision_state, layer), num_heads, eps)

    x = x[:, 1:, :]
    grid = int(math.isqrt(x.shape[1]))
    x = x.reshape(b, grid, grid, -1)
    x = pixel_shuffle_v2(x, downsample_ratio)
    x = x.reshape(b, -1, x.shape[-1])

    p = projector_state
    x = F.layer_norm(x, (x.shape[-1],), p["0.weight"], p["0.bias"], eps=1e-5)
    x = F.gelu(x @ p["1.weight"].T + p["1.bias"])
    return x @ p["3.weight"].T + p["3.bias"]


def image_features(
    checkpoint_dir: str,
    config: dict[str, Any],
    pixel_values: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Load the encoder in ``dtype`` and return ``[tokens, llm_hidden]``."""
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
    """Draw the 448x448 test picture: four colored shapes on a light ground."""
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


def pixel_values(image, config: dict[str, Any]) -> torch.Tensor:
    """Return the ``[tiles, 3, 448, 448]`` FP32 tiles of ``image``.

    This is the transform of vLLM's H2OVL image processor (the processor of
    this architecture) for a prompt with one image: multi-scale adaptive
    cropping (``use_msac``) into 448x448 tiles with a thumbnail tile, a
    BICUBIC resize and the ImageNet normalization. A 448x448 picture gives 5
    tiles: the 2x2 crops of the second pass and the thumbnail.
    """
    from vllm.transformers_utils.processors.h2ovl import (
        image_to_pixel_values_h2ovl,
    )

    dynamic = config.get("dynamic_image_size", True)
    return image_to_pixel_values_h2ovl(
        image,
        input_size=config["vision_config"]["image_size"],
        min_num=config.get("min_dynamic_patch", 1) if dynamic else 1,
        max_num=config.get("max_dynamic_patch", 6) if dynamic else 1,
        use_thumbnail=config.get("use_thumbnail", True),
        use_msac=config.get("use_msac", False),
    )


def image_prompt_ids(
    tokenizer, text: str, num_tiles: int
) -> tuple[list[int], list[int]]:
    """Return the ids of an image prompt before and after the image expansion.

    ``text`` holds one ``<image>`` placeholder. Each part of the text is
    encoded on its own, so the placeholder keeps its own token ids. The part
    before the placeholder gets the special tokens of the tokenizer, as a text
    prompt does (the checkpoint's tokenizer adds no BOS token). vLLM's processor replaces those ids with the ids of the text
    ``<img>`` + ``256 * num_tiles`` x ``<IMG_CONTEXT>`` + ``</img>``, which
    it encodes without special tokens, as this function does. The checkpoint's
    chat code puts the same text in place of ``<image>``.

    Returns:
        ``(collapsed, expanded)``: the ids to send to vLLM, and the ids that
        the reference runs and that vLLM must produce.

    Raises:
        ValueError: The image text does not encode to one ``<IMG_CONTEXT>``
            id per image token.
    """
    prefix, suffix = text.split(IMAGE_PLACEHOLDER)
    pre = tokenizer(prefix)["input_ids"]
    post = tokenizer.encode(suffix, add_special_tokens=False)
    placeholder = tokenizer.encode(IMAGE_PLACEHOLDER, add_special_tokens=False)
    num_tokens = TOKENS_PER_TILE * num_tiles
    image = tokenizer.encode(
        IMG_START + IMG_CONTEXT * num_tokens + IMG_END, add_special_tokens=False
    )
    ctx = tokenizer.convert_tokens_to_ids(IMG_CONTEXT)
    if image.count(ctx) != num_tokens:
        raise ValueError(
            f"The image text encodes to {image.count(ctx)} {IMG_CONTEXT} ids, "
            f"expected {num_tokens}. Check the tokenizer of the checkpoint."
        )
    return pre + placeholder + post, pre + image + post


# ---------------------------------------------------------------------------
# Tiny random checkpoint for the CPU unit tests
# ---------------------------------------------------------------------------

#: 8 Q heads and 2 KV heads of size 80: TP 4 gives each rank 2 Q heads and 1
#: KV head that two ranks share, the per-rank geometry of the real model at
#: TP 16. The vocabulary of 2001 does not divide by 4, as 32010 does not
#: divide by 16.
TINY_TEXT_CONFIG: dict[str, Any] = {
    "architectures": ["MistralForCausalLM"],
    "bos_token_id": 1,
    "eos_token_id": 2,
    "hidden_act": "silu",
    "hidden_size": 640,
    "intermediate_size": 1024,
    "max_position_embeddings": 4096,
    "model_type": "mistral",
    "num_attention_heads": 8,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 2001,
}

#: 4 heads of size 16, 2 on each rank at encoder TP 2. A 56x56 tile has 16
#: patches (17 rows with CLS, padded to 128) and 4 image tokens after the
#: pixel shuffle.
TINY_VISION_CONFIG: dict[str, Any] = {
    "hidden_act": "gelu",
    "hidden_size": 64,
    "image_size": 56,
    "intermediate_size": 128,
    "layer_norm_eps": 1e-06,
    "norm_type": "layer_norm",
    "num_attention_heads": 4,
    "num_channels": 3,
    "num_hidden_layers": 2,
    "patch_size": 14,
    "qk_normalization": False,
    "qkv_bias": True,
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
    """Return random BF16 weights with the checkpoint key names."""
    gen = torch.Generator().manual_seed(seed)
    t, v = TINY_TEXT_CONFIG, TINY_VISION_CONFIG
    h, inter, vocab = t["hidden_size"], t["intermediate_size"], t["vocab_size"]
    head_dim = h // t["num_attention_heads"]
    q_size, kv_size = h, t["num_key_value_heads"] * head_dim
    vh, vinter = v["hidden_size"], v["intermediate_size"]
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
    for i in range(t["num_hidden_layers"]):
        p = f"{text}.layers.{i}"
        state.update(
            {
                f"{p}.self_attn.q_proj.weight": rnd(q_size, h),
                f"{p}.self_attn.k_proj.weight": rnd(kv_size, h),
                f"{p}.self_attn.v_proj.weight": rnd(kv_size, h),
                f"{p}.self_attn.o_proj.weight": rnd(h, q_size),
                f"{p}.mlp.gate_proj.weight": rnd(inter, h),
                f"{p}.mlp.up_proj.weight": rnd(inter, h),
                f"{p}.mlp.down_proj.weight": rnd(h, inter),
                f"{p}.input_layernorm.weight": rnd(h, scale=0.1, offset=1.0),
                f"{p}.post_attention_layernorm.weight": rnd(h, scale=0.1, offset=1.0),
            }
        )
    vis = "vision_model"
    state.update(
        {
            f"{vis}.embeddings.class_embedding": rnd(1, 1, vh, scale=0.5),
            f"{vis}.embeddings.position_embedding": rnd(
                1, grid * grid + 1, vh, scale=0.5
            ),
            f"{vis}.embeddings.patch_embedding.weight": rnd(
                vh, 3, v["patch_size"], v["patch_size"]
            ),
            f"{vis}.embeddings.patch_embedding.bias": rnd(vh),
        }
    )
    for i in range(v["num_hidden_layers"]):
        p = f"{vis}.encoder.layers.{i}"
        state.update(
            {
                f"{p}.attn.qkv.weight": rnd(3 * vh, vh, scale=0.15),
                f"{p}.attn.qkv.bias": rnd(3 * vh, scale=0.2),
                f"{p}.attn.proj.weight": rnd(vh, vh, scale=0.15),
                f"{p}.attn.proj.bias": rnd(vh),
                f"{p}.mlp.fc1.weight": rnd(vinter, vh, scale=0.15),
                f"{p}.mlp.fc1.bias": rnd(vinter),
                f"{p}.mlp.fc2.weight": rnd(vh, vinter, scale=0.15),
                f"{p}.mlp.fc2.bias": rnd(vh),
                f"{p}.norm1.weight": rnd(vh, scale=0.2, offset=1.0),
                f"{p}.norm1.bias": rnd(vh, scale=0.1),
                f"{p}.norm2.weight": rnd(vh, scale=0.2, offset=1.0),
                f"{p}.norm2.bias": rnd(vh, scale=0.1),
                f"{p}.ls1": rnd(vh, scale=0.5),
                f"{p}.ls2": rnd(vh, scale=0.5),
            }
        )
    state.update(
        {
            "mlp1.0.weight": rnd(shuffled, scale=0.2, offset=1.0),
            "mlp1.0.bias": rnd(shuffled),
            "mlp1.1.weight": rnd(h, shuffled, scale=0.1),
            "mlp1.1.bias": rnd(h),
            "mlp1.3.weight": rnd(h, h, scale=0.05),
            "mlp1.3.bias": rnd(h),
        }
    )
    return {k: t.to(torch.bfloat16).contiguous() for k, t in state.items()}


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
