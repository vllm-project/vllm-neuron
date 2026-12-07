# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU reference of OpenVLA for the tests of this folder.

This module does not use the model code in ``src/``. It builds the reference
from the published semantics of each part:

- The two vision towers follow the timm ``VisionTransformer`` math: a
  ``Conv2d`` patch embedding, ``pos_embed`` on the patches, the class and
  register tokens first (DINOv2 only), pre-norm blocks with LayerScale
  (DINOv2 only) and the exact GELU. Prismatic reads
  ``get_intermediate_layers(n={depth - 2})``: the output of block
  ``depth - 2``, without the final norm and without the prefix tokens. timm
  is not in the vLLM Neuron image, so the math is written here in plain torch.
- The projector is ``fc1 -> GELU -> fc2 -> GELU -> fc3``.
- The language model is the transformers ``LlamaForCausalLM``, built from the
  checkpoint ``text_config`` as Prismatic builds it.

The weights come from the safetensors files of the checkpoint. The module also
writes a tiny random checkpoint with the OpenVLA key names for the CPU unit
tests, and builds the attention metadata that the model runner gives.
"""

from __future__ import annotations

import hashlib
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

ARCHITECTURE = "OpenVLAForActionPrediction"
MODEL_ID = "openvla/openvla-7b"
# The HF revision that the tests and the README pin.
REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
# A local snapshot of REVISION. Without it, the integration test downloads
# REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "OPENVLA_CHECKPOINT_PATH"

BOS_TOKEN_ID = 1
IMAGE_TOKEN_ID = 32000
NUM_IMAGE_TOKENS = 256
IMAGE_SIZE = 224
# OpenVLA appends the SentencePiece space token after "Out:".
PROMPT_SUFFIX_ID = 29871

#: The fields of ``config.json`` at REVISION that the model reads. The dataset
#: action statistics (``norm_stats``) and the remote-code fields are left out.
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "openvla",
    "image_sizes": [224, 224],
    "n_action_bins": 256,
    "pad_token_id": 32000,
    "text_config": {
        "model_type": "llama",
        "pad_token_id": 32000,
        "torch_dtype": "bfloat16",
        "vocab_size": 32064,
    },
    "timm_model_ids": [
        "vit_large_patch14_reg4_dinov2.lvd142m",
        "vit_so400m_patch14_siglip_224",
    ],
    "timm_override_act_layers": [None, None],
    "torch_dtype": "bfloat16",
    "use_fused_vision_backbone": True,
}

#: The vision geometry of the checkpoint, from the timm model cards.
VISION = {
    "image_size": 224,
    "patch_size": 14,
    "text_dim": 4096,
    "towers": (
        {
            "prefix": "vision_backbone.featurizer",
            "dim": 1024,
            "heads": 16,
            "mlp": 4096,
            "depth": 24,
            "num_reg": 4,
            "layer_scale": True,
        },
        {
            "prefix": "vision_backbone.fused_featurizer",
            "dim": 1152,
            "heads": 16,
            "mlp": 4304,
            "depth": 27,
            "num_reg": 0,
            "layer_scale": False,
        },
    ),
}
LN_EPS = 1e-6


# ---------------------------------------------------------------------------
# Checkpoint access
# ---------------------------------------------------------------------------


def resolve_checkpoint_dir() -> str:
    """Return a local directory of the checkpoint at REVISION.

    ``OPENVLA_CHECKPOINT_PATH`` names a local snapshot. Without it, the
    function downloads REVISION from the HuggingFace Hub (about 15 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "model.safetensors.index.json")):
            raise RuntimeError(
                f"{CHECKPOINT_ENV}={path} has no model.safetensors.index.json. "
                f"Point it to a snapshot of {MODEL_ID} at revision {REVISION}."
            )
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


def read_config(checkpoint_dir: str) -> dict:
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


class CheckpointTensors:
    """Read tensors from the safetensors files of a checkpoint directory."""

    def __init__(self, checkpoint_dir: str) -> None:
        self.path = checkpoint_dir
        index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index) as f:
                self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        else:
            name = "model.safetensors"
            with safe_open(os.path.join(checkpoint_dir, name), framework="pt") as f:
                self.weight_map = {k: name for k in f.keys()}

    def keys(self) -> set[str]:
        return set(self.weight_map)

    def get(self, name: str) -> torch.Tensor:
        shard = os.path.join(self.path, self.weight_map[name])
        with safe_open(shard, framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    def get_prefixed(self, prefix: str) -> dict[str, torch.Tensor]:
        """Return all tensors under ``prefix``, with the prefix removed."""
        by_shard: dict[str, list[str]] = {}
        for k, shard in self.weight_map.items():
            if k.startswith(prefix):
                by_shard.setdefault(shard, []).append(k)
        out = {}
        for shard, names in by_shard.items():
            with safe_open(
                os.path.join(self.path, shard), framework="pt", device="cpu"
            ) as f:
                for n in names:
                    out[n[len(prefix) :]] = f.get_tensor(n)
        return out


# ---------------------------------------------------------------------------
# Vision reference (timm ViT math)
# ---------------------------------------------------------------------------


class RefAttention(nn.Module):
    """timm ``Attention``: fused qkv ``[3, heads, head_dim]`` layout, no RoPE."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q * self.head_dim**-0.5) @ k.transpose(-2, -1)
        out = scores.softmax(dim=-1) @ v
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class RefMlp(nn.Module):
    """timm ``Mlp``: ``fc1 -> exact GELU -> fc2``."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class RefBlock(nn.Module):
    """timm ``Block`` with optional LayerScale (Prismatic key ``scale_factor``)."""

    def __init__(self, spec: dict) -> None:
        super().__init__()
        dim = spec["dim"]
        self.norm1 = nn.LayerNorm(dim, eps=LN_EPS)
        self.attn = RefAttention(dim, spec["heads"])
        self.norm2 = nn.LayerNorm(dim, eps=LN_EPS)
        self.mlp = RefMlp(dim, spec["mlp"])
        self.layer_scale = spec["layer_scale"]
        if self.layer_scale:
            self.ls1 = nn.Parameter(torch.ones(dim))
            self.ls2 = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.attn(self.norm1(x))
        x = x + (a * self.ls1 if self.layer_scale else a)
        m = self.mlp(self.norm2(x))
        return x + (m * self.ls2 if self.layer_scale else m)

    def load_from(self, sd: dict[str, torch.Tensor]) -> None:
        mapped = {k: v for k, v in sd.items() if not k.startswith("ls")}
        if self.layer_scale:
            mapped["ls1"] = sd["ls1.scale_factor"]
            mapped["ls2"] = sd["ls2.scale_factor"]
        self.load_state_dict(mapped, strict=True)


class RefTower(nn.Module):
    """One timm ViT tower that returns ``get_intermediate_layers(n={depth-2})``."""

    def __init__(self, spec: dict, image_size: int, patch_size: int) -> None:
        super().__init__()
        dim = spec["dim"]
        self.spec = spec
        self.num_reg = spec["num_reg"]
        num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, dim))
        if self.num_reg:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            self.reg_token = nn.Parameter(torch.zeros(1, self.num_reg, dim))
        self.blocks = nn.ModuleList([RefBlock(spec) for _ in range(spec["depth"] - 1)])

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(pixels).flatten(2).transpose(1, 2)
        # timm _pos_embed with no_embed_class: pos_embed covers the patches,
        # and the prefix tokens come first.
        x = x + self.pos_embed
        num_prefix = 0
        if self.num_reg:
            b = x.shape[0]
            x = torch.cat(
                [self.cls_token.expand(b, -1, -1), self.reg_token.expand(b, -1, -1), x],
                dim=1,
            )
            num_prefix = 1 + self.num_reg
        for blk in self.blocks:
            x = blk(x)
        return x[:, num_prefix:]

    def load_from(self, tensors: CheckpointTensors) -> None:
        prefix = self.spec["prefix"]
        g = tensors.get
        self.patch_embed.weight.data = g(f"{prefix}.patch_embed.proj.weight")
        self.patch_embed.bias.data = g(f"{prefix}.patch_embed.proj.bias")
        self.pos_embed.data = g(f"{prefix}.pos_embed")
        if self.num_reg:
            self.cls_token.data = g(f"{prefix}.cls_token")
            self.reg_token.data = g(f"{prefix}.reg_token")
        for i, blk in enumerate(self.blocks):
            blk.load_from(tensors.get_prefixed(f"{prefix}.blocks.{i}."))


class RefProjector(nn.Module):
    """Prismatic ``FusedMLPProjector``."""

    def __init__(self, vision_dim: int, text_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(vision_dim, 4 * vision_dim)
        self.fc2 = nn.Linear(4 * vision_dim, text_dim)
        self.fc3 = nn.Linear(text_dim, text_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(F.gelu(self.fc2(F.gelu(self.fc1(x)))))


class RefVision(nn.Module):
    """The fused DINOv2 + SigLIP backbone and the projector."""

    def __init__(self, vision: dict) -> None:
        super().__init__()
        self.towers = nn.ModuleList(
            [
                RefTower(spec, vision["image_size"], vision["patch_size"])
                for spec in vision["towers"]
            ]
        )
        vision_dim = sum(spec["dim"] for spec in vision["towers"])
        self.projector = RefProjector(vision_dim, vision["text_dim"])

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """``[n, 6, S, S]`` pixels to ``[n, num_patches, text_dim]`` embeddings."""
        features = [
            tower(pixel_values[:, 3 * i : 3 * i + 3])
            for i, tower in enumerate(self.towers)
        ]
        return self.projector(torch.cat(features, dim=-1))


def load_reference_vision(
    checkpoint_dir: str, dtype: torch.dtype, vision: dict = VISION
) -> RefVision:
    """Build the vision reference with the weights of the checkpoint."""
    tensors = CheckpointTensors(checkpoint_dir)
    model = RefVision(vision)
    for tower in model.towers:
        tower.load_from(tensors)
    model.projector.load_state_dict(tensors.get_prefixed("projector."), strict=True)
    return model.to(dtype).eval()


@torch.no_grad()
def image_features(
    checkpoint_dir: str,
    pixel_values: torch.Tensor,
    dtype: torch.dtype,
    vision: dict = VISION,
) -> torch.Tensor:
    """Return the image tokens ``[n * num_patches, text_dim]`` in ``dtype``."""
    model = load_reference_vision(checkpoint_dir, dtype, vision)
    out = model(pixel_values.to(dtype))
    return out.reshape(-1, out.shape[-1])


# ---------------------------------------------------------------------------
# Language model reference (transformers Llama)
# ---------------------------------------------------------------------------


def build_text_model(checkpoint_dir: str, dtype: torch.dtype, text_config: dict):
    """Build the transformers ``LlamaForCausalLM`` with the checkpoint weights."""
    from transformers import LlamaConfig, LlamaForCausalLM

    fields = dict(text_config)
    fields.pop("model_type", None)
    fields.pop("torch_dtype", None)
    cfg = LlamaConfig(**fields)
    with torch.device("meta"):
        lm = LlamaForCausalLM(cfg)
    sd = CheckpointTensors(checkpoint_dir).get_prefixed("language_model.")
    lm.load_state_dict(
        {k: v.to(dtype) for k, v in sd.items()}, strict=True, assign=True
    )
    # Buffers such as inv_freq stay on meta after assign. Build them on CPU.
    lm.model.rotary_emb = type(lm.model.rotary_emb)(config=cfg)
    return lm.to(dtype).eval()


@torch.no_grad()
def text_logits(
    model,
    ids: list[int],
    output_length: int,
    image_embeds: torch.Tensor | None = None,
    image_token_id: int = IMAGE_TOKEN_ID,
    teacher: list[int] | None = None,
) -> torch.Tensor:
    """Run the prompt, then ``output_length - 1`` decode steps.

    The image tokens of the prompt take ``image_embeds``. Without ``teacher``
    the decode is greedy; with it, step ``i`` feeds ``teacher[i]``. The decode
    reuses the KV cache, as the plugin's reference does.

    Returns:
        ``[output_length, 1, vocab]`` FP32 logits.
    """
    ids_t = torch.tensor([ids], dtype=torch.long)
    embeds = model.get_input_embeddings()(ids_t)
    if image_embeds is not None:
        mask = ids_t[0] == image_token_id
        if int(mask.sum()) != image_embeds.shape[0]:
            raise ValueError(
                f"The prompt has {int(mask.sum())} image tokens and the image has "
                f"{image_embeds.shape[0]} embeddings."
            )
        embeds[0, mask] = image_embeds.to(embeds.dtype)
    out = model(inputs_embeds=embeds, use_cache=True)
    past = out.past_key_values
    logits = [out.logits[0, -1].float()]
    for step in range(output_length - 1):
        token = teacher[step] if teacher is not None else int(logits[-1].argmax())
        out = model(
            input_ids=torch.tensor([[token]]), past_key_values=past, use_cache=True
        )
        past = out.past_key_values
        logits.append(out.logits[0, -1].float())
    return torch.stack(logits).unsqueeze(1)


# ---------------------------------------------------------------------------
# Prompts and the test image
# ---------------------------------------------------------------------------


def expand_prompt(text_ids: list[int], num_image_tokens: int = NUM_IMAGE_TOKENS):
    """Insert the image tokens after BOS, as vLLM's OpenVLA processor does."""
    if not text_ids or text_ids[0] != BOS_TOKEN_ID:
        raise ValueError("The OpenVLA prompt must start with BOS.")
    return [BOS_TOKEN_ID] + [IMAGE_TOKEN_ID] * num_image_tokens + list(text_ids[1:])


def make_image():
    """Draw the 224 x 224 test picture: a red block and a blue bowl on a table.

    The picture is drawn in code from rectangles and ellipses, so the test needs
    no image file. It has the input size of the model, so the processor's
    resize leaves it unchanged.
    """
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (196, 214, 230))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 120, 223, 223], fill=(139, 94, 60))  # table top
    draw.rectangle([0, 112, 223, 120], fill=(110, 72, 44))  # table edge
    draw.rectangle([40, 140, 84, 184], fill=(200, 30, 36))  # red block
    draw.rectangle([40, 140, 84, 148], fill=(230, 70, 70))  # its lit top face
    draw.ellipse([120, 150, 200, 196], fill=(40, 80, 190))  # blue bowl
    draw.ellipse([130, 150, 190, 166], fill=(20, 40, 110))  # bowl opening
    draw.rectangle([150, 20, 210, 80], fill=(240, 240, 235))  # window
    draw.line([180, 20, 180, 80], fill=(120, 120, 120), width=3)
    draw.line([150, 50, 210, 50], fill=(120, 120, 120), width=3)
    return image


def image_digest(image) -> str:
    """Return the SHA-256 of the RGB pixels of ``image``."""
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def pixel_values(image) -> torch.Tensor:
    """Preprocess ``image`` with vLLM's OpenVLA processor: ``[1, 6, 224, 224]``."""
    from vllm.transformers_utils.processors.openvla import preprocess_openvla_image

    return preprocess_openvla_image(image, IMAGE_SIZE)[None]


# ---------------------------------------------------------------------------
# Tiny checkpoint for the CPU unit tests
# ---------------------------------------------------------------------------

#: The tiny Llama text model: 4 query heads and 4 KV heads of width 64, so
#: each of 2 TP ranks holds 2 KV heads.
TINY_TEXT_CONFIG = {
    "model_type": "llama",
    "vocab_size": 1024,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "pad_token_id": 0,
    "torch_dtype": "bfloat16",
}
TINY_IMAGE_TOKEN_ID = 100
#: The tiny vision geometry: 84 x 84 images of 6 x 6 patches (36 image
#: tokens), a DINOv2-style tower with 1 class and 4 register tokens and
#: LayerScale, and a SigLIP-style tower without prefix tokens whose MLP width
#: (86) gives an odd shard (43) at TP 2, as 4304 does at TP 16.
TINY_VISION = {
    "image_size": 84,
    "patch_size": 14,
    "text_dim": TINY_TEXT_CONFIG["hidden_size"],
    "towers": (
        {
            "prefix": "vision_backbone.featurizer",
            "dim": 32,
            "heads": 4,
            "mlp": 64,
            "depth": 3,
            "num_reg": 4,
            "layer_scale": True,
        },
        {
            "prefix": "vision_backbone.fused_featurizer",
            "dim": 48,
            "heads": 4,
            "mlp": 86,
            "depth": 3,
            "num_reg": 0,
            "layer_scale": False,
        },
    ),
}
TINY_NUM_IMAGE_TOKENS = (TINY_VISION["image_size"] // TINY_VISION["patch_size"]) ** 2


def tiny_config_json() -> dict:
    """The ``config.json`` of the tiny checkpoint."""
    config = dict(PINNED_CONFIG)
    config["text_config"] = dict(TINY_TEXT_CONFIG)
    config["image_token_index"] = TINY_IMAGE_TOKEN_ID
    return config


def tiny_state(seed: int = 42) -> dict[str, torch.Tensor]:
    """Random BF16 tensors with the OpenVLA key names and the tiny geometry.

    The towers keep their last block, their final norm and (SigLIP) an
    attention-pool head, which the model does not read.
    """
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.05, offset=0.0):
        return (torch.randn(*shape, generator=gen) * scale + offset).to(torch.bfloat16)

    t = TINY_TEXT_CONFIG
    h, v, inter = t["hidden_size"], t["vocab_size"], t["intermediate_size"]
    hd = h // t["num_attention_heads"]
    kv = t["num_key_value_heads"] * hd
    sd: dict[str, torch.Tensor] = {}
    lm = "language_model.model"
    sd[f"{lm}.embed_tokens.weight"] = rand(v, h, scale=0.5)
    for i in range(t["num_hidden_layers"]):
        p = f"{lm}.layers.{i}"
        sd[f"{p}.self_attn.q_proj.weight"] = rand(h, h, scale=0.15)
        sd[f"{p}.self_attn.k_proj.weight"] = rand(kv, h, scale=0.15)
        sd[f"{p}.self_attn.v_proj.weight"] = rand(kv, h, scale=0.15)
        sd[f"{p}.self_attn.o_proj.weight"] = rand(h, h, scale=0.15)
        sd[f"{p}.input_layernorm.weight"] = rand(h, scale=0.1, offset=1.0)
        sd[f"{p}.post_attention_layernorm.weight"] = rand(h, scale=0.1, offset=1.0)
        sd[f"{p}.mlp.gate_proj.weight"] = rand(inter, h, scale=0.15)
        sd[f"{p}.mlp.up_proj.weight"] = rand(inter, h, scale=0.15)
        sd[f"{p}.mlp.down_proj.weight"] = rand(h, inter, scale=0.15)
    sd[f"{lm}.norm.weight"] = rand(h, scale=0.1, offset=1.0)
    sd["language_model.lm_head.weight"] = rand(v, h, scale=0.15)

    vis = TINY_VISION
    p_size = vis["patch_size"]
    num_patches = TINY_NUM_IMAGE_TOKENS
    for spec in vis["towers"]:
        d, mlp, pre = spec["dim"], spec["mlp"], spec["prefix"]
        sd[f"{pre}.patch_embed.proj.weight"] = rand(d, 3, p_size, p_size, scale=0.05)
        sd[f"{pre}.patch_embed.proj.bias"] = rand(d, scale=0.05)
        sd[f"{pre}.pos_embed"] = rand(1, num_patches, d, scale=0.2)
        if spec["num_reg"]:
            sd[f"{pre}.cls_token"] = rand(1, 1, d, scale=0.2)
            sd[f"{pre}.reg_token"] = rand(1, spec["num_reg"], d, scale=0.2)
        for i in range(spec["depth"]):
            b = f"{pre}.blocks.{i}"
            sd[f"{b}.norm1.weight"] = rand(d, scale=0.1, offset=1.0)
            sd[f"{b}.norm1.bias"] = rand(d, scale=0.05)
            sd[f"{b}.attn.qkv.weight"] = rand(3 * d, d, scale=0.15)
            sd[f"{b}.attn.qkv.bias"] = rand(3 * d, scale=0.05)
            sd[f"{b}.attn.proj.weight"] = rand(d, d, scale=0.15)
            sd[f"{b}.attn.proj.bias"] = rand(d, scale=0.05)
            sd[f"{b}.norm2.weight"] = rand(d, scale=0.1, offset=1.0)
            sd[f"{b}.norm2.bias"] = rand(d, scale=0.05)
            sd[f"{b}.mlp.fc1.weight"] = rand(mlp, d, scale=0.15)
            sd[f"{b}.mlp.fc1.bias"] = rand(mlp, scale=0.05)
            sd[f"{b}.mlp.fc2.weight"] = rand(d, mlp, scale=0.15)
            sd[f"{b}.mlp.fc2.bias"] = rand(d, scale=0.05)
            if spec["layer_scale"]:
                sd[f"{b}.ls1.scale_factor"] = rand(d, scale=0.1, offset=0.5)
                sd[f"{b}.ls2.scale_factor"] = rand(d, scale=0.1, offset=0.5)
        sd[f"{pre}.norm.weight"] = rand(d, scale=0.1, offset=1.0)
        sd[f"{pre}.norm.bias"] = rand(d, scale=0.05)
        if not spec["num_reg"]:
            sd[f"{pre}.attn_pool.latent"] = rand(1, 1, d)
            sd[f"{pre}.attn_pool.q.weight"] = rand(d, d)
            sd[f"{pre}.attn_pool.q.bias"] = rand(d)
    vision_dim = sum(spec["dim"] for spec in vis["towers"])
    text_dim = vis["text_dim"]
    sd["projector.fc1.weight"] = rand(4 * vision_dim, vision_dim, scale=0.15)
    sd["projector.fc1.bias"] = rand(4 * vision_dim, scale=0.05)
    sd["projector.fc2.weight"] = rand(text_dim, 4 * vision_dim, scale=0.1)
    sd["projector.fc2.bias"] = rand(text_dim, scale=0.05)
    sd["projector.fc3.weight"] = rand(text_dim, text_dim, scale=0.15)
    sd["projector.fc3.bias"] = rand(text_dim, scale=0.05)
    return sd


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Write the tiny checkpoint (``config.json`` and one safetensors file)."""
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
        num_layers: The decoder layers.
        block_table: ``[B, max_blocks_per_seq]`` int32 block table, -1 pads.
        slot_mapping: ``[T]`` flat KV write slots, -1 for a padding token.
        block_size: Tokens per KV block.
        max_query_len: The largest number of new tokens of a sequence. 1 is
            decode.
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
