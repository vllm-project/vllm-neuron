# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Keye-VL-1.5 tests.

- The pinned checkpoint and its local resolution.
- An independent pure-torch reference of Keye-VL-1.5. It does not import the
  code in ``src/`` or vLLM: it reads the checkpoint tensors with
  ``safetensors`` and runs the forward pass with plain torch operations. The
  checkpoint's own model code is remote code, so the tests do not import it.
  The reference follows ``modeling_keye_vl_1_5.py`` of the pinned revision:

  * Vision: the SigLIP embeddings (a strided Conv2d and the learned
    position table, resized with ``F.interpolate(mode="bilinear",
    align_corners=False)``), the encoder layers with the 2D RoPE over the
    raster (row, column) of each patch in FP32 and an FP32 softmax, and
    ``post_layernorm``.
  * Projector (``mlp_AR``): the 2 x 2 merge, LayerNorm (eps 1e-5),
    ``linear_1``, the erf GELU and ``linear_2``.
  * Text: the Qwen3 decoder with the q/k RMSNorm before the RoPE, GQA and
    SwiGLU, and the chunked 3D M-RoPE of the checkpoint's attention.

- The test picture, its pixels and the image prompt.
- A tiny random checkpoint with the Keye-VL-1.5 key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
from typing import Any

import torch
import torch.nn.functional as F

MODEL_ID = "Kwai-Keye/Keye-VL-1_5-8B"
#: The HF revision that the tests and the READMEs pin.
REVISION = "b4d413e4f42a3999af1f5ba0e281c7d51d6b93de"
#: A local snapshot of REVISION. When it is unset, the helpers download the
#: files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "KEYE_VL1_5_CHECKPOINT_PATH"
ARCHITECTURE = "KeyeVL1_5ForConditionalGeneration"

VISION_PREFIX = "visual.vision_model."
PROJECTOR_PREFIX = "mlp_AR."
TEXT_PREFIX = "model."

IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
#: The test picture has 448 x 448 pixels: 32 x 32 patches of 14 x 14, which
#: the 2 x 2 merge turns into 256 image tokens. 448 is a multiple of 28, so the
#: image processor keeps the size.
IMAGE_SIZE = 448
IMAGE_GRID = (1, 32, 32)
NUM_IMAGE_PATCHES = 1024
NUM_IMAGE_TOKENS = 256

#: The checkpoint stores these tensors, but its forward does not use them:
#: ``packing_position_embedding`` is used only when
#: ``has_learnable_position_embedding`` is false (the config sets true), and
#: ``head`` is the SigLIP pooling head, which the forward does not call.
UNUSED_KEY_PREFIXES = (
    "visual.vision_model.embeddings.packing_position_embedding.",
    "visual.vision_model.head.",
)


# ---------------------------------------------------------------------------
# Checkpoint access
# ---------------------------------------------------------------------------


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
    """Return a local directory with the whole checkpoint at REVISION (17.4 GB)."""
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["*.json", "*.py", "*.safetensors", "merges.txt", "vocab.json"],
    )


def read_config(checkpoint_dir: str | None = None) -> dict[str, Any]:
    """Return the ``config.json`` of a checkpoint directory, or of REVISION."""
    path = (
        checkpoint_file("config.json")
        if checkpoint_dir is None
        else os.path.join(checkpoint_dir, "config.json")
    )
    with open(path) as f:
        return json.load(f)


def read_weight_map() -> dict[str, str]:
    """Return the safetensors index weight map of REVISION."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


class CheckpointWeights:
    """Read named tensors from the safetensors files of a checkpoint."""

    def __init__(self, checkpoint_dir: str):
        from safetensors import safe_open

        self.checkpoint_dir = checkpoint_dir
        index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                self.weight_map = json.load(f)["weight_map"]
        else:
            with safe_open(
                os.path.join(checkpoint_dir, "model.safetensors"), framework="pt"
            ) as f:
                self.weight_map = {key: "model.safetensors" for key in f.keys()}
        self._safe_open = safe_open
        self._handles: dict[str, Any] = {}

    def get(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        name = self.weight_map[key]
        if name not in self._handles:
            self._handles[name] = self._safe_open(
                os.path.join(self.checkpoint_dir, name), framework="pt", device="cpu"
            )
        return self._handles[name].get_tensor(key).to(dtype)

    def prefix(self, prefix: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Return each tensor under ``prefix``, keyed by the rest of its name."""
        return {
            key[len(prefix) :]: self.get(key, dtype)
            for key in self.weight_map
            if key.startswith(prefix)
        }


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# ---------------------------------------------------------------------------
# Vision tower and projector
# ---------------------------------------------------------------------------


def vision_rope_cos_sin(
    grid_h: int, grid_w: int, head_dim: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the FP32 ``[h * w, head_dim]`` cos and sin of the vision RoPE.

    The positions are the raster (row, column) of each patch. Each axis takes
    ``head_dim / 4`` frequencies.
    """
    pos = torch.arange(grid_h * grid_w)
    pids = torch.stack([pos // grid_w, pos % grid_w], dim=-1)
    rot_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float) / rot_dim)
    )
    freqs = torch.outer(torch.arange(max(grid_h, grid_w), dtype=torch.float), inv_freq)
    emb = freqs[pids].flatten(1).repeat(1, 2)
    return emb.cos(), emb.sin()


def _vision_layer(w, i, x, cos, sin, num_heads, eps):
    p = f"encoder.layers.{i}."
    n, d = x.shape
    hd = d // num_heads
    h = F.layer_norm(
        x, (d,), w[p + "layer_norm1.weight"], w[p + "layer_norm1.bias"], eps
    )
    q = F.linear(h, w[p + "self_attn.q_proj.weight"], w[p + "self_attn.q_proj.bias"])
    k = F.linear(h, w[p + "self_attn.k_proj.weight"], w[p + "self_attn.k_proj.bias"])
    v = F.linear(h, w[p + "self_attn.v_proj.weight"], w[p + "self_attn.v_proj.bias"])
    q, k, v = (t.view(n, num_heads, hd) for t in (q, k, v))
    # The RoPE runs in FP32, then casts back to the activation dtype.
    c, s = cos[:, None, :], sin[:, None, :]
    q = (q.float() * c + rotate_half(q.float()) * s).to(x.dtype)
    k = (k.float() * c + rotate_half(k.float()) * s).to(x.dtype)
    q, k, v = (t.transpose(0, 1) for t in (q, k, v))  # [heads, N, hd]
    scores = torch.matmul(q, k.transpose(1, 2)) * (hd**-0.5)
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(x.dtype)
    attn = torch.matmul(probs, v).transpose(0, 1).reshape(n, d)
    x = x + F.linear(
        attn, w[p + "self_attn.out_proj.weight"], w[p + "self_attn.out_proj.bias"]
    )
    h = F.layer_norm(
        x, (d,), w[p + "layer_norm2.weight"], w[p + "layer_norm2.bias"], eps
    )
    h = F.gelu(
        F.linear(h, w[p + "mlp.fc1.weight"], w[p + "mlp.fc1.bias"]), approximate="tanh"
    )
    return x + F.linear(h, w[p + "mlp.fc2.weight"], w[p + "mlp.fc2.bias"])


def image_tokens(
    weights: CheckpointWeights,
    vision_config: dict,
    patches: torch.Tensor,
    grid: tuple[int, int, int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return the ``[t * h * w / 4, text_hidden]`` image tokens of one image.

    Args:
        weights: The checkpoint tensors.
        vision_config: The ``vision_config`` dict of the checkpoint.
        patches: ``[t * h * w, 3, P, P]`` raster-order patches.
        grid: The (t, h, w) patch grid.
        dtype: The compute dtype.
    """
    w = weights.prefix(VISION_PREFIX, dtype)
    eps = float(vision_config.get("layer_norm_eps", 1e-6))
    num_heads = int(vision_config["num_attention_heads"])
    d = int(vision_config["hidden_size"])
    t, gh, gw = grid
    cos, sin = vision_rope_cos_sin(
        gh, gw, d // num_heads, float(vision_config.get("rope_theta", 10000.0))
    )
    cos, sin = cos.repeat(t, 1), sin.repeat(t, 1)

    x = F.conv2d(
        patches.to(dtype),
        w["embeddings.patch_embedding.weight"],
        w["embeddings.patch_embedding.bias"],
        stride=patches.shape[-1],
    ).flatten(1)
    table = w["embeddings.position_embedding.weight"]
    side = math.isqrt(table.shape[0])
    pos = table.reshape(1, side, side, d).permute(0, 3, 1, 2)
    pos = F.interpolate(pos, size=(gh, gw), mode="bilinear", align_corners=False)
    x = x + pos.permute(0, 2, 3, 1).reshape(gh * gw, d).repeat(t, 1)

    for i in range(int(vision_config["num_hidden_layers"])):
        x = _vision_layer(w, i, x, cos, sin, num_heads, eps)
    x = F.layer_norm(x, (d,), w["post_layernorm.weight"], w["post_layernorm.bias"], eps)

    pw = weights.prefix(PROJECTOR_PREFIX, dtype)
    m = int(vision_config.get("spatial_merge_size", 2))
    x = x.reshape(t, gh // m, m, gw // m, m, d).permute(0, 1, 3, 2, 4, 5)
    x = x.reshape(-1, m * m * d)
    x = F.layer_norm(x, (m * m * d,), pw["pre_norm.weight"], pw["pre_norm.bias"], 1e-5)
    x = F.gelu(F.linear(x, pw["linear_1.weight"], pw["linear_1.bias"]))
    return F.linear(x, pw["linear_2.weight"], pw["linear_2.bias"])


# ---------------------------------------------------------------------------
# Text decoder
# ---------------------------------------------------------------------------


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(x.dtype)


def rope_index(
    num_tokens: int, images: list[tuple[int, tuple[int, int, int]]], merge: int = 2
) -> torch.Tensor:
    """Return the ``[3, S]`` M-RoPE positions of a prompt.

    Args:
        num_tokens: The prompt length.
        images: ``(offset, (t, h, w))`` of each image run of image tokens,
            where ``(t, h, w)`` is the patch grid.
        merge: The spatial merge size.

    Text counts up from the last position. The tokens of an image take
    (t, row, column) of the merged grid after the text before it, and the
    text after it starts at the largest image position plus one.
    """
    parts = []
    cursor = 0
    nxt = 0
    for offset, (t, h, w) in sorted(images):
        h, w = h // merge, w // merge
        text = offset - cursor
        parts.append(torch.arange(text).expand(3, -1) + nxt)
        ti = torch.arange(t).view(-1, 1).expand(-1, h * w).flatten()
        hi = torch.arange(h).view(1, -1, 1).expand(t, -1, w).flatten()
        wi = torch.arange(w).view(1, 1, -1).expand(t, h, -1).flatten()
        img = torch.stack([ti, hi, wi]) + nxt + text
        parts.append(img)
        nxt = int(img.max()) + 1
        cursor = offset + t * h * w
    parts.append(torch.arange(num_tokens - cursor).expand(3, -1) + nxt)
    return torch.cat(parts, dim=1)


class TextReference:
    """The text decoder of Keye-VL-1.5, with a KV cache."""

    def __init__(self, weights: CheckpointWeights, config: dict, dtype: torch.dtype):
        self.dtype = dtype
        self.num_layers = int(config["num_hidden_layers"])
        self.num_heads = int(config["num_attention_heads"])
        self.num_kv = int(config["num_key_value_heads"])
        hidden = int(config["hidden_size"])
        self.head_dim = int(config.get("head_dim") or hidden // self.num_heads)
        self.eps = float(config["rms_norm_eps"])
        rope = config.get("rope_scaling") or config.get("rope_parameters") or {}
        self.mrope_section = list(rope["mrope_section"])
        theta = float(config.get("rope_theta") or rope.get("rope_theta"))
        self.inv_freq = 1.0 / (
            theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.int64).float()
                / self.head_dim
            )
        )
        self.embed = weights.get(f"{TEXT_PREFIX}embed_tokens.weight", dtype)
        self.norm = weights.get(f"{TEXT_PREFIX}norm.weight", dtype)
        self.lm_head = (
            self.embed
            if config.get("tie_word_embeddings")
            else weights.get("lm_head.weight", dtype)
        )
        self.layers = [
            weights.prefix(f"{TEXT_PREFIX}layers.{i}.", dtype)
            for i in range(self.num_layers)
        ]
        self.reset()

    def reset(self) -> None:
        self.k_cache: list[torch.Tensor | None] = [None] * self.num_layers
        self.v_cache: list[torch.Tensor | None] = [None] * self.num_layers

    def _cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Doubled frequencies, then chunk i of mrope_section * 2 from axis i % 3.
        freqs = positions.float()[:, :, None] * self.inv_freq[None, None, :]
        emb = torch.cat([freqs, freqs], dim=-1)  # [3, S, head_dim]
        cos, sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)
        sections = self.mrope_section * 2
        cos = torch.cat([c[i % 3] for i, c in enumerate(cos.split(sections, -1))], -1)
        sin = torch.cat([s[i % 3] for i, s in enumerate(sin.split(sections, -1))], -1)
        return cos, sin

    def forward(self, embeds: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Run ``embeds [S, H]`` at ``positions [3, S]``; return the last logits."""
        x = embeds.to(self.dtype)
        s = x.shape[0]
        cos, sin = self._cos_sin(positions)
        cos, sin = cos[None], sin[None]
        groups = self.num_heads // self.num_kv
        past = 0 if self.k_cache[0] is None else self.k_cache[0].shape[1]
        mask = torch.triu(
            torch.full((s, past + s), float("-inf")), diagonal=past + 1
        ).to(self.dtype)
        for i, w in enumerate(self.layers):
            h = rms_norm(x, w["input_layernorm.weight"], self.eps)
            q = F.linear(h, w["self_attn.q_proj.weight"]).view(s, self.num_heads, -1)
            k = F.linear(h, w["self_attn.k_proj.weight"]).view(s, self.num_kv, -1)
            v = F.linear(h, w["self_attn.v_proj.weight"]).view(s, self.num_kv, -1)
            q = rms_norm(q, w["self_attn.q_norm.weight"], self.eps).transpose(0, 1)
            k = rms_norm(k, w["self_attn.k_norm.weight"], self.eps).transpose(0, 1)
            v = v.transpose(0, 1)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            if self.k_cache[i] is not None:
                k = torch.cat([self.k_cache[i], k], dim=1)
                v = torch.cat([self.v_cache[i], v], dim=1)
            self.k_cache[i], self.v_cache[i] = k, v
            kr = k.repeat_interleave(groups, dim=0)
            vr = v.repeat_interleave(groups, dim=0)
            scores = torch.matmul(q, kr.transpose(1, 2)) / math.sqrt(self.head_dim)
            probs = torch.softmax(scores + mask, dim=-1, dtype=torch.float32)
            attn = torch.matmul(probs.to(self.dtype), vr).transpose(0, 1).reshape(s, -1)
            x = x + F.linear(attn, w["self_attn.o_proj.weight"])
            h = rms_norm(x, w["post_attention_layernorm.weight"], self.eps)
            gate = F.silu(F.linear(h, w["mlp.gate_proj.weight"]))
            x = x + F.linear(
                gate * F.linear(h, w["mlp.up_proj.weight"]), w["mlp.down_proj.weight"]
            )
        last = rms_norm(x[-1:], self.norm, self.eps)
        return F.linear(last, self.lm_head).float()  # [1, vocab]


def text_logits(
    model: TextReference,
    input_ids: list[int],
    output_length: int,
    image_token_id: int,
    image_embeds: list[torch.Tensor] | None = None,
    image_grids: list[tuple[int, int, int]] | None = None,
    teacher: list[int] | None = None,
) -> torch.Tensor:
    """Return the ``[output_length, 1, vocab]`` logits of one prompt.

    The prompt prefills in one step, with the image tokens in place of the
    ``image_token_id`` runs (one run for each image, in order). Then each step
    decodes the greedy token, or the ``teacher`` token of that step.
    """
    ids = torch.tensor(input_ids)
    embeds = model.embed[ids].clone()
    images = []
    if image_embeds:
        runs = _token_runs(input_ids, image_token_id)
        assert len(runs) == len(image_embeds) == len(image_grids), (
            "Each image needs one run of image tokens in the prompt."
        )
        for (start, length), tokens, grid in zip(runs, image_embeds, image_grids):
            assert length == tokens.shape[0], (
                f"An image run has {length} tokens, but the image gives "
                f"{tokens.shape[0]}."
            )
            embeds[start : start + length] = tokens.to(model.dtype)
            images.append((start, grid))
    positions = rope_index(len(input_ids), images)
    next_pos = int(positions.max()) + 1

    model.reset()
    steps = []
    with torch.inference_mode():
        logits = model.forward(embeds, positions)
        for step in range(output_length):
            steps.append(logits)
            if step == output_length - 1:
                break
            token = (
                int(teacher[step]) if teacher is not None else int(logits.argmax(-1))
            )
            pos = torch.full((3, 1), next_pos + step)
            logits = model.forward(model.embed[torch.tensor([token])], pos)
    return torch.stack(steps, dim=0)


def _token_runs(ids: list[int], token: int) -> list[tuple[int, int]]:
    """Return ``(start, length)`` of each run of ``token`` in ``ids``."""
    runs = []
    i = 0
    while i < len(ids):
        if ids[i] == token:
            j = i
            while j < len(ids) and ids[j] == token:
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1
    return runs


def compute_goldens(
    checkpoint_dir: str,
    config: dict,
    items: list[dict],
    output_length: int,
    dtype: torch.dtype,
) -> dict:
    """Return the FP32 greedy logits and the teacher-forced ``dtype`` logits.

    Args:
        checkpoint_dir: The checkpoint directory.
        config: Its ``config.json``.
        items: One dict per prompt with ``ids`` (the expanded prompt ids) and,
            for an image prompt, ``patches`` and ``grid``.
        output_length: The generated tokens of each prompt.
        dtype: The target dtype of the second pass.

    Returns:
        ``{"input_ids", "fp32_logits", "dtype_logits"}`` in the format of
        ``get_cached_reference_goldens``.
    """
    weights = CheckpointWeights(checkpoint_dir)
    image_token_id = int(config["image_token_id"])

    def run(pass_dtype, teachers):
        with torch.inference_mode():
            images = [
                image_tokens(
                    weights,
                    config["vision_config"],
                    item["patches"],
                    item["grid"],
                    pass_dtype,
                )
                if "patches" in item
                else None
                for item in items
            ]
        gc.collect()
        model = TextReference(weights, config, pass_dtype)
        logits = [
            text_logits(
                model,
                item["ids"],
                output_length,
                image_token_id,
                image_embeds=None if img is None else [img],
                image_grids=None if img is None else [item["grid"]],
                teacher=None if teachers is None else teachers[i],
            )
            for i, (item, img) in enumerate(zip(items, images))
        ]
        del model
        gc.collect()
        return logits

    fp32_logits = run(torch.float32, None)
    teachers = [logits.argmax(dim=-1)[:, 0].tolist() for logits in fp32_logits]
    return {
        "input_ids": [[list(item["ids"])] for item in items],
        "fp32_logits": fp32_logits,
        "dtype_logits": run(dtype, teachers),
    }


# ---------------------------------------------------------------------------
# Test picture and image prompt
# ---------------------------------------------------------------------------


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


def processor_pixels(processor, image) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Return the FP32 patches and the patch grid of the image processor.

    These are the pixels that vLLM's processor gives the model, so the
    reference runs on the same input.
    """
    out = processor.image_processor(images=[image], return_tensors="pt")
    grid = tuple(int(v) for v in out["image_grid_thw"][0].tolist())
    patches = out["pixel_values"].float()
    return patches.reshape(-1, 3, 14, 14), grid


def image_chat_text(question: str, num_pads: int) -> str:
    """Return the chat-template text of one user turn with one image.

    This is the text of the checkpoint's chat template (system turn, the
    image between the vision markers, the question, the assistant prefix),
    with ``num_pads`` image pad tokens.
    """
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{VISION_START}{IMAGE_PAD * num_pads}{VISION_END}"
        f"{question}<|im_end|>\n<|im_start|>assistant\n"
    )


def image_prompt_ids(tokenizer, question: str) -> tuple[list[int], list[int]]:
    """Return the ids of the image prompt before and after the image expansion.

    Returns:
        ``(collapsed, expanded)``: the ids with one ``<|image_pad|>``, which
        vLLM's processor expands, and the ids with the 256 image tokens, which
        the reference runs and vLLM must produce.
    """
    collapsed = tokenizer(image_chat_text(question, 1), add_special_tokens=False)
    expanded = tokenizer(
        image_chat_text(question, NUM_IMAGE_TOKENS), add_special_tokens=False
    )
    collapsed, expanded = list(collapsed["input_ids"]), list(expanded["input_ids"])
    pad = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    assert collapsed.count(pad) == 1 and expanded.count(pad) == NUM_IMAGE_TOKENS
    return collapsed, expanded


# ---------------------------------------------------------------------------
# Tiny random checkpoint for the CPU tests
# ---------------------------------------------------------------------------

#: 4 Q heads and 2 KV heads of size 128: TP 2 gives each rank 2 Q heads and 1
#: KV head. The M-RoPE sections cover the 64 rotary frequencies, as in the
#: real model.
TINY_TEXT_CONFIG: dict[str, Any] = {
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 1024,
    "rms_norm_eps": 1e-6,
    "rope_theta": 8_000_000,
    "rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24]},
}
#: 4 vision heads of size 16 (2 on each rank at TP 2), an intermediate size of
#: 200 (100 on each rank, padded to 128), 4 x 4 patches and a 6 x 6 table.
TINY_VISION_CONFIG: dict[str, Any] = {
    "hidden_size": 64,
    "intermediate_size": 200,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "patch_size": 4,
    "image_size": 24,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "rope_theta": 10000,
    "has_learnable_position_embedding": True,
    "layer_norm_eps": 1e-6,
}
#: Special token ids of the tiny checkpoint, inside its vocabulary.
TINY_TOKEN_IDS = {
    "image_token_id": 7,
    "video_token_id": 8,
    "vision_start_token_id": 5,
    "vision_end_token_id": 6,
}


def tiny_config_json() -> dict[str, Any]:
    config = copy.deepcopy(TINY_TEXT_CONFIG)
    config.update(
        architectures=[ARCHITECTURE],
        model_type="KeyeVL1_5",
        hidden_act="silu",
        attention_bias=False,
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
        use_sliding_window=False,
        vision_config=copy.deepcopy(TINY_VISION_CONFIG),
        **TINY_TOKEN_IDS,
    )
    return config


def tiny_state(seed: int = 42) -> dict[str, torch.Tensor]:
    """Return random BF16 tensors with the Keye-VL-1.5 key names."""
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.05):
        return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16)

    def ones(*shape):
        return (1.0 + torch.randn(*shape, generator=gen) * 0.05).to(torch.bfloat16)

    t, v = TINY_TEXT_CONFIG, TINY_VISION_CONFIG
    h, hd, inter = t["hidden_size"], t["head_dim"], t["intermediate_size"]
    q, kv = t["num_attention_heads"] * hd, t["num_key_value_heads"] * hd
    state = {
        f"{TEXT_PREFIX}embed_tokens.weight": rand(t["vocab_size"], h, scale=1.0),
        f"{TEXT_PREFIX}norm.weight": ones(h),
        "lm_head.weight": rand(t["vocab_size"], h),
    }
    for i in range(t["num_hidden_layers"]):
        p = f"{TEXT_PREFIX}layers.{i}."
        state.update(
            {
                p + "self_attn.q_proj.weight": rand(q, h),
                p + "self_attn.k_proj.weight": rand(kv, h),
                p + "self_attn.v_proj.weight": rand(kv, h),
                p + "self_attn.o_proj.weight": rand(h, q),
                p + "self_attn.q_norm.weight": ones(hd),
                p + "self_attn.k_norm.weight": ones(hd),
                p + "input_layernorm.weight": ones(h),
                p + "post_attention_layernorm.weight": ones(h),
                p + "mlp.gate_proj.weight": rand(inter, h),
                p + "mlp.up_proj.weight": rand(inter, h),
                p + "mlp.down_proj.weight": rand(h, inter),
            }
        )

    vh, vi, ps = v["hidden_size"], v["intermediate_size"], v["patch_size"]
    side = v["image_size"] // ps
    vp = VISION_PREFIX
    state.update(
        {
            f"{vp}embeddings.patch_embedding.weight": rand(vh, 3, ps, ps, scale=0.2),
            f"{vp}embeddings.patch_embedding.bias": rand(vh),
            f"{vp}embeddings.position_embedding.weight": rand(
                side * side, vh, scale=0.5
            ),
            f"{vp}embeddings.packing_position_embedding.weight": rand(32768, vh),
            f"{vp}post_layernorm.weight": ones(vh),
            f"{vp}post_layernorm.bias": rand(vh),
        }
    )
    for i in range(v["num_hidden_layers"]):
        p = f"{vp}encoder.layers.{i}."
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            state[p + f"self_attn.{proj}.weight"] = rand(vh, vh, scale=0.15)
            state[p + f"self_attn.{proj}.bias"] = rand(vh)
        state.update(
            {
                p + "mlp.fc1.weight": rand(vi, vh, scale=0.15),
                p + "mlp.fc1.bias": rand(vi),
                p + "mlp.fc2.weight": rand(vh, vi, scale=0.15),
                p + "mlp.fc2.bias": rand(vh),
                p + "layer_norm1.weight": ones(vh),
                p + "layer_norm1.bias": rand(vh),
                p + "layer_norm2.weight": ones(vh),
                p + "layer_norm2.bias": rand(vh),
            }
        )
    merged = 4 * vh
    state.update(
        {
            "mlp_AR.pre_norm.weight": ones(merged),
            "mlp_AR.pre_norm.bias": rand(merged),
            "mlp_AR.linear_1.weight": rand(merged, merged, scale=0.1),
            "mlp_AR.linear_1.bias": rand(merged),
            "mlp_AR.linear_2.weight": rand(h, merged, scale=0.1),
            "mlp_AR.linear_2.bias": rand(h),
        }
    )
    return state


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
