# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Independent PyTorch reference for Nemotron-Parse, for the golden logits.

The checkpoint's HF modeling code is remote code. Its RADIO encoder is loaded
from a second repository and needs ``timm``, which the vLLM Neuron image does
not ship. This module gives a reference that needs only ``torch`` and
``transformers``:

* the image processor: RGB, centre padding with black to the processor size,
  and the CLIP mean/std normalization of ``preprocessor_config.json``;
* the RADIO ViT-H/16 encoder and the Nemotron-Parse neck in plain torch
  (patch embedding, the CPE position embedding crop, 4 CLS tokens and 4
  registers, pre-norm ViT blocks, ``conv1``/``conv2``/``sum_proj`` and the 3
  LayerNorms of the neck);
* the decoder as ``transformers.MBartForCausalLM`` with cross-attention to the
  encoder rows. The checkpoint decoder has no position embedding, so the
  learned position table of ``MBartForCausalLM`` is set to zero.

The module does not import the ``src/`` code of this folder.

``make_model_loader(image)`` gives the ``model_loader`` that
``get_cached_reference_goldens`` calls. The loaded module takes the decoder
token ids and returns causal-LM logits conditioned on the one image, so the
golden helper decodes it like a text model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

MODEL_ID = "nvidia/NVIDIA-Nemotron-Parse-v1.1"
# The HF revision that the tests and the README pin.
REVISION = "6c8e17ba8001b3e5785a4fb8129b0b2dea951d46"
# A local snapshot of REVISION. Without it, the test downloads REVISION.
CHECKPOINT_ENV = "NEMOTRON_PARSE_CHECKPOINT_DIR"
# Keeps the golden cache key of this reference and its image apart from any
# other golden of the same model id and prompts.
GOLDEN_VARIANT = "nemotron-parse-torch-reference-document-image-v1"

RADIO = "encoder.model_encoder.radio_model.model"
NECK = "encoder"
NUM_PREFIX_TOKENS = 8  # 4 CLS tokens (one for each teacher) and 4 registers
SUMMARY_TOKENS = 3  # the CLS tokens of the 3 summary teachers
NECK_COLUMN_MERGE = 4
VIT_EPS = 1e-6
NECK_EPS = 1e-6
VIT_GEOMETRY = {"vit_huge_patch16_224": (1280, 32, 16, 5120)}
ATTN_QUERY_CHUNK = 1024

_SNAPSHOT_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model"]


def resolve_checkpoint_dir() -> str:
    """Give a local snapshot of ``REVISION``.

    ``NEMOTRON_PARSE_CHECKPOINT_DIR`` wins. Otherwise the pinned revision is
    downloaded from the Hugging Face Hub (about 3.8 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isdir(path):
            raise FileNotFoundError(f"{CHECKPOINT_ENV}={path} is not a directory.")
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=_SNAPSHOT_PATTERNS
    )


def make_document_image():
    """Give a deterministic 400 x 600 document-like image (a header, ruled text, a table)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (400, 600), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 380, 80], fill=(210, 210, 210))
    draw.rectangle([20, 100, 380, 480], fill=(245, 245, 245))
    for y in range(120, 470, 18):
        draw.line([(40, y), (360, y)], fill=(170, 170, 170), width=1)
    draw.rectangle([20, 500, 380, 580], fill=(200, 220, 200))
    for x in range(80, 380, 80):
        draw.line([(x, 500), (x, 580)], fill=(100, 140, 100), width=1)
    for y in range(520, 580, 20):
        draw.line([(20, y), (380, y)], fill=(100, 140, 100), width=1)
    return img


def read_json(checkpoint_dir: str, name: str) -> dict:
    with open(Path(checkpoint_dir) / name) as f:
        return json.load(f)


def pixel_values(image, checkpoint_dir: str) -> torch.Tensor:
    """Give the ``[1, 3, H, W]`` FP32 pixels of an image that fits the processor size.

    The image is put at the centre of a black canvas of ``final_size``, scaled
    to ``[0, 1]`` and normalized with ``image_mean`` and ``image_std``. The
    reference has no resize step, so the image must not be larger than
    ``final_size``.
    """
    import numpy as np

    pre = read_json(checkpoint_dir, "preprocessor_config.json")
    height, width = (int(v) for v in pre["final_size"])
    array = np.asarray(image.convert("RGB"))
    h, w = array.shape[:2]
    if h > height or w > width:
        raise ValueError(f"The image ({h} x {w}) is larger than {height} x {width}.")
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    top, left = (height - h) // 2, (width - w) // 2
    canvas[top : top + h, left : left + w] = array
    x = torch.from_numpy(canvas).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(pre["image_mean"], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(pre["image_std"], dtype=torch.float32).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)


def _load_tensors(checkpoint_dir: str, prefixes: tuple[str, ...]) -> dict:
    from safetensors import safe_open

    out = {}
    for file in sorted(Path(checkpoint_dir).glob("*.safetensors")):
        with safe_open(str(file), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith(prefixes):
                    out[key] = f.get_tensor(key)
    return out


def _vit_geometry(encoder: dict) -> tuple[int, int, int, int]:
    keys = (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
    )
    if all(encoder.get(k) is not None for k in keys):
        return tuple(int(encoder[k]) for k in keys)
    return VIT_GEOMETRY[encoder.get("args", {}).get("model", "vit_huge_patch16_224")]


def _vit_block(x: torch.Tensor, w: dict, prefix: str, num_heads: int) -> torch.Tensor:
    """One pre-norm ViT block: ``x + attn(norm1(x))``, then ``x + mlp(norm2(x))``."""
    s, hidden = x.shape
    hd = hidden // num_heads
    h = F.layer_norm(
        x, (hidden,), w[prefix + "norm1.weight"], w[prefix + "norm1.bias"], VIT_EPS
    )
    qkv = F.linear(h, w[prefix + "attn.qkv.weight"], w[prefix + "attn.qkv.bias"])
    q, k, v = qkv.view(s, 3, num_heads, hd).permute(1, 2, 0, 3)
    # Bidirectional attention in query chunks, to bound the host memory of the
    # 13,192-token sequence of a 2048 x 1648 image.
    attn = torch.cat(
        [
            F.scaled_dot_product_attention(q[:, i : i + ATTN_QUERY_CHUNK], k, v)
            for i in range(0, s, ATTN_QUERY_CHUNK)
        ],
        dim=1,
    )
    attn = attn.transpose(0, 1).reshape(s, hidden)
    x = x + F.linear(attn, w[prefix + "attn.proj.weight"], w[prefix + "attn.proj.bias"])
    h = F.layer_norm(
        x, (hidden,), w[prefix + "norm2.weight"], w[prefix + "norm2.bias"], VIT_EPS
    )
    h = F.gelu(F.linear(h, w[prefix + "mlp.fc1.weight"], w[prefix + "mlp.fc1.bias"]))
    return x + F.linear(h, w[prefix + "mlp.fc2.weight"], w[prefix + "mlp.fc2.bias"])


@torch.inference_mode()
def encoder_rows(
    pixels: torch.Tensor, checkpoint_dir: str, dtype: torch.dtype
) -> torch.Tensor:
    """Run RADIO and the neck on ``[1, 3, H, W]`` pixels. Give ``[rows, d_model]``.

    The rows are the ``H/16 x floor(W/64)`` neck patches in row-major order,
    then the summary row.
    """
    config = read_json(checkpoint_dir, "config.json")
    encoder = config["encoder"]
    patch = int(encoder.get("patch_size", 16))
    cpe = int(encoder.get("args", {}).get("cpe_max_size", 2048)) // patch
    _, num_layers, num_heads, _ = _vit_geometry(encoder)
    w = {
        k: v.to(dtype)
        for k, v in _load_tensors(checkpoint_dir, (RADIO + ".", NECK + ".")).items()
        if not k.startswith(NECK + ".model_encoder.radio_model.")
        or k.startswith(RADIO + ".")
    }

    _, _, height, width = pixels.shape
    gh, gw = height // patch, width // patch
    x = pixels.to(dtype).reshape(3, gh, patch, gw, patch).permute(1, 3, 0, 2, 4)
    x = F.linear(
        x.reshape(gh * gw, 3 * patch * patch),
        w[RADIO + ".patch_generator.embedder.weight"],
    )
    # CPE in eval mode: resize the square grid to the longer patch side, then
    # take the top-left crop.
    pos = w[RADIO + ".patch_generator.pos_embed"]
    dim = pos.shape[-1]
    grid = pos.reshape(1, cpe, cpe, dim).permute(0, 3, 1, 2)
    side = max(gh, gw)
    if side != cpe:
        grid = F.interpolate(
            grid.float(), size=(side, side), mode="bilinear", align_corners=False
        ).to(dtype)
    pos = grid[:, :, :gh, :gw].permute(0, 2, 3, 1).reshape(gh * gw, dim)
    x = torch.cat([w[RADIO + ".patch_generator.cls_token.token"], x + pos], dim=0)
    for i in range(num_layers):
        x = _vit_block(x, w, f"{RADIO}.blocks.{i}.", num_heads)

    summary = x[:SUMMARY_TOKENS].reshape(1, -1)
    feat = x[NUM_PREFIX_TOKENS:]
    out = F.conv1d(
        feat.T.unsqueeze(0), w[NECK + ".conv1.weight"], w[NECK + ".conv1.bias"]
    )
    out = out[0].T
    neck = out.shape[-1]
    out = F.layer_norm(
        out,
        (neck,),
        w[NECK + ".layer_norm1.weight"],
        w[NECK + ".layer_norm1.bias"],
        NECK_EPS,
    )
    out = out.T.reshape(1, neck, gh, gw)
    out = F.conv2d(out, w[NECK + ".conv2.weight"], stride=(1, NECK_COLUMN_MERGE))
    out = out.flatten(2)[0].T
    out = F.layer_norm(
        out,
        (neck,),
        w[NECK + ".layer_norm2.weight"],
        w[NECK + ".layer_norm2.bias"],
        NECK_EPS,
    )
    summary = F.linear(
        summary, w[NECK + ".sum_proj.weight"], w[NECK + ".sum_proj.bias"]
    )
    summary = F.layer_norm(
        summary,
        (neck,),
        w[NECK + ".layer_norm3.weight"],
        w[NECK + ".layer_norm3.bias"],
        NECK_EPS,
    )
    return torch.cat([out, summary], dim=0)


def build_decoder(checkpoint_dir: str, dtype: torch.dtype) -> nn.Module:
    """Give ``MBartForCausalLM`` with the checkpoint decoder and ``lm_head``."""
    from transformers import MBartConfig, MBartForCausalLM

    decoder = read_json(checkpoint_dir, "config.json")["decoder"]
    tensors = _load_tensors(checkpoint_dir, ("decoder.", "lm_head."))
    # MBart offsets the position table by 2 rows.
    table_rows = tensors["decoder.embed_positions.weight"].shape[0]
    config = MBartConfig(
        vocab_size=decoder["vocab_size"],
        d_model=decoder["d_model"],
        decoder_layers=decoder["decoder_layers"],
        decoder_attention_heads=decoder["decoder_attention_heads"],
        decoder_ffn_dim=decoder["decoder_ffn_dim"],
        activation_function=decoder.get("activation_function", "gelu"),
        scale_embedding=decoder.get("scale_embedding", True),
        max_position_embeddings=table_rows - 2,
        dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
        pad_token_id=decoder.get("pad_token_id", 1),
        bos_token_id=decoder.get("bos_token_id", 0),
        eos_token_id=decoder.get("eos_token_id", 2),
        add_cross_attention=True,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    model = MBartForCausalLM(config)
    state = {
        ("lm_head.weight" if k == "lm_head.weight" else "model." + k): v
        for k, v in tensors.items()
        if k != "decoder.embed_positions.weight"
    }
    # No position embedding: a zero table adds nothing to the token embeddings.
    positions = model.model.decoder.embed_positions.weight
    state["model.decoder.embed_positions.weight"] = torch.zeros_like(positions)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Decoder load: missing {missing}, unexpected {unexpected}")
    return model.to(dtype).eval()


class NemotronParseReference(nn.Module):
    """Causal-LM view of the reference decoder, conditioned on one image."""

    def __init__(self, decoder: nn.Module, rows: torch.Tensor):
        super().__init__()
        self.decoder = decoder
        self.config = decoder.config
        self.register_buffer("rows", rows, persistent=False)

    def forward(self, input_ids, past_key_values=None, use_cache=True, **kwargs):
        rows = self.rows.unsqueeze(0).expand(input_ids.shape[0], -1, -1)
        return self.decoder(
            input_ids=input_ids,
            encoder_hidden_states=rows,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        )


def make_model_loader(image):
    """Give a ``model_loader(checkpoint_dir, dtype, config=None)`` for the goldens.

    The FP32 pass runs the encoder and the decoder in FP32. The target-dtype
    pass runs both in that dtype.
    """

    def loader(checkpoint_dir: str, dtype: torch.dtype, config=None) -> nn.Module:
        rows = encoder_rows(pixel_values(image, checkpoint_dir), checkpoint_dir, dtype)
        return NemotronParseReference(build_decoder(checkpoint_dir, dtype), rows)

    return loader
