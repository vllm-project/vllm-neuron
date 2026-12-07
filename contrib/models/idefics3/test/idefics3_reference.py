# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Idefics3 tests: the checkpoint, the test image, the
HuggingFace reference, and the tiny checkpoint of the CPU tests.

None of these helpers import this folder's ``src/``. The reference logits come
from the transformers ``Idefics3ForConditionalGeneration`` class.

Reference patch positions
-------------------------
transformers computes the position id of each vision patch from fractional
coordinates, and it casts those coordinates to the dtype of the pixel values
before ``torch.bucketize``. In FP32 a full 364 x 364 tile (26 x 26 patches)
gets the ids ``0 .. 675``. In BF16 the cast rounds 10 of the 26 coordinates of
each axis into the next bucket, so the BF16 model adds the wrong position
embedding to 10 rows and 10 columns of patches. ``load_hf_model`` therefore
computes the coordinates in FP32 in both reference passes, which is the FP32
computation of transformers. The FP32 reference is unchanged by this, and the
BF16 reference then differs from it only by the BF16 arithmetic.
``test/unit/test_reference.py`` checks both statements.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os

import torch

MODEL_ID = "HuggingFaceM4/Idefics3-8B-Llama3"
# The HF revision that the tests and the README pin.
REVISION = "fddb4ff79181e55a994674777e06cd5456ce3dc3"
# A local snapshot of REVISION. Without it, the tests download REVISION.
CHECKPOINT_ENV = "IDEFICS3_CHECKPOINT_DIR"
ARCHITECTURE = "Idefics3ForConditionalGeneration"

IMAGE_TOKEN_ID = 128257
VOCAB_SIZE = 128259

# The image processor resizes the longest edge to this size. A 728 x 728
# image then splits into 2 x 2 tiles of 364 x 364 plus one global tile.
LONGEST_EDGE = 728
MM_PROCESSOR_KWARGS = {"size": {"longest_edge": LONGEST_EDGE}}
TILES_PER_IMAGE = 5
PATCHES_PER_TILE = 676
TOKENS_PER_TILE = 169
IMAGE_TOKENS = TILES_PER_IMAGE * TOKENS_PER_TILE  # 845


# =============================================================================
# Checkpoint
# =============================================================================


def resolve_checkpoint_dir() -> str:
    """Return a local directory of the checkpoint at ``REVISION``.

    ``IDEFICS3_CHECKPOINT_DIR`` wins. Without it, the function downloads the
    pinned revision from the HuggingFace Hub (about 17 GB).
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


def resolve_config_dir() -> str:
    """Return a local directory with the JSON files of the checkpoint at ``REVISION``.

    The config, tokenizer and processor files, without the weights. A set
    ``IDEFICS3_CHECKPOINT_DIR`` wins.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return resolve_checkpoint_dir()
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=["*.json"])


def read_config(checkpoint_dir: str) -> dict:
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


def load_processor(checkpoint_dir: str):
    """Return the checkpoint's processor with the test resize."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(checkpoint_dir, **MM_PROCESSOR_KWARGS)


# =============================================================================
# Test image and image prompt
# =============================================================================


def make_image():
    """Draw the 728 x 728 test image: three filled shapes on white.

    The image is drawn in code, so the test needs no image file.
    """
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (LONGEST_EDGE, LONGEST_EDGE), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle([60, 60, 330, 330], fill=(200, 30, 30))
    draw.ellipse([400, 80, 680, 360], fill=(30, 60, 200))
    draw.polygon([(364, 420), (120, 680), (608, 680)], fill=(30, 160, 60))
    return image


def image_digest(image) -> str:
    """Return the SHA-256 of the image size and pixels, for the golden cache key."""
    digest = hashlib.sha256(f"{image.size}{image.mode}".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def image_prompt(processor, question: str, image) -> dict:
    """Build the chat-template prompt of one image and one question.

    Returns:
        ``collapsed_ids``: the prompt ids with the one ``<image>`` token, which
        vLLM expands. ``ids``: the expanded ids of the HF processor (the
        reference prompt). ``pixel_values`` (``[1, tiles, 3, 364, 364]``) and
        ``pixel_attention_mask`` of the HF processor.
    """
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }
    ]
    text = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    encoded = processor(text=text, images=[image], return_tensors="pt")
    # The processor tokenizes the text with add_special_tokens=True. Do the
    # same for the ids that vLLM gets.
    collapsed = processor.tokenizer(text, add_special_tokens=True)["input_ids"]
    return {
        "collapsed_ids": list(collapsed),
        "ids": encoded["input_ids"][0].tolist(),
        "pixel_values": encoded["pixel_values"],
        "pixel_attention_mask": encoded["pixel_attention_mask"],
    }


# =============================================================================
# HuggingFace reference
# =============================================================================


def fp32_patch_position_ids(
    patch_attention_mask: torch.Tensor, num_patches_per_side: int
) -> torch.Tensor:
    """Return the transformers patch position ids, with FP32 coordinates.

    This is the computation of ``Idefics3VisionEmbeddings.forward`` in
    transformers, without the cast of the fractional coordinates to the pixel
    dtype.

    Args:
        patch_attention_mask: ``[batch, patches_h, patches_w]`` bool.
        num_patches_per_side: Patches along one side of a full tile.

    Returns:
        ``[batch, patches_h * patches_w]`` int64 position ids.
    """
    batch_size, max_h, max_w = patch_attention_mask.shape
    device = patch_attention_mask.device
    boundaries = torch.arange(
        1 / num_patches_per_side, 1.0, 1 / num_patches_per_side, device=device
    )
    position_ids = torch.zeros(
        batch_size, max_h * max_w, dtype=torch.long, device=device
    )
    nb_h = patch_attention_mask[:, :, 0].sum(dim=1)
    nb_w = patch_attention_mask[:, 0, :].sum(dim=1)
    h_idx = torch.arange(max_h, device=device, dtype=torch.float32)
    w_idx = torch.arange(max_w, device=device, dtype=torch.float32)
    coords_h = torch.clamp(h_idx[None, :] * (1.0 / nb_h)[:, None], max=1.0 - 1e-6)
    coords_w = torch.clamp(w_idx[None, :] * (1.0 / nb_w)[:, None], max=1.0 - 1e-6)
    bucket_h = torch.bucketize(coords_h, boundaries, right=True)
    bucket_w = torch.bucketize(coords_w, boundaries, right=True)
    pos_ids = bucket_h[:, :, None] * num_patches_per_side + bucket_w[:, None, :]
    pos_ids = pos_ids.reshape(batch_size, -1)
    mask = patch_attention_mask.view(batch_size, -1)
    position_ids[mask] = pos_ids[mask]
    return position_ids


def use_fp32_patch_positions(emb) -> None:
    """Make transformers ``Idefics3VisionEmbeddings`` use FP32 coordinates."""

    def forward(pixel_values, patch_attention_mask):
        patch_embeds = emb.patch_embedding(pixel_values)
        embeddings = patch_embeds.flatten(2).transpose(1, 2)
        position_ids = fp32_patch_position_ids(
            patch_attention_mask, emb.num_patches_per_side
        )
        return embeddings + emb.position_embedding(position_ids)

    emb.forward = forward


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the transformers Idefics3 model in ``dtype`` with FP32 patch positions."""
    from transformers import Idefics3ForConditionalGeneration

    model = Idefics3ForConditionalGeneration.from_pretrained(
        checkpoint_dir, dtype=dtype, attn_implementation="sdpa"
    ).eval()
    use_fp32_patch_positions(model.model.vision_model.embeddings)
    return model


def greedy_logits(
    model,
    ids: list[int],
    output_length: int,
    pixel_values: torch.Tensor | None = None,
    pixel_attention_mask: torch.Tensor | None = None,
    teacher: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode ``output_length`` steps with the KV cache. ``[steps, 1, vocab]`` FP32.

    Without ``teacher`` each step feeds the argmax of the step before. With
    ``teacher`` (``[steps]``) each step feeds the teacher token.
    """
    from transformers import DynamicCache

    dtype = next(model.parameters()).dtype
    inputs = {"input_ids": torch.tensor([ids])}
    if pixel_values is not None:
        inputs["pixel_values"] = pixel_values.to(dtype)
        inputs["pixel_attention_mask"] = pixel_attention_mask
    cache = DynamicCache()
    steps = []
    with torch.inference_mode():
        for step in range(output_length):
            out = model(**inputs, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits = out.logits[:, -1, :].float()
            steps.append(logits)
            nxt = (
                teacher[step].view(1, 1)
                if teacher is not None
                else logits.argmax(dim=-1, keepdim=True)
            )
            inputs = {"input_ids": nxt.to(torch.long)}
    return torch.stack(steps, dim=0)


def compute_goldens(
    checkpoint_dir: str,
    items: list[dict],
    output_length: int,
    dtype: torch.dtype,
) -> dict:
    """Compute the three-way reference of each item on the host CPU.

    Each item has ``ids``, and an image item also has ``pixel_values`` and
    ``pixel_attention_mask``. ``fp32_logits`` is the FP32 greedy pass, and
    ``dtype_logits`` is a ``dtype`` pass teacher-forced along the FP32 greedy
    tokens. The FP32 model is freed before the ``dtype`` model loads.

    Returns:
        The dict of ``get_cached_reference_goldens``: ``input_ids``,
        ``fp32_logits`` and ``dtype_logits``, one entry for each item.
    """
    result = {"input_ids": [[list(item["ids"])] for item in items]}
    teachers = []
    for tag, run_dtype in (("fp32_logits", torch.float32), ("dtype_logits", dtype)):
        model = load_hf_model(checkpoint_dir, run_dtype)
        logits = []
        for i, item in enumerate(items):
            teacher = None if tag == "fp32_logits" else teachers[i]
            out = greedy_logits(
                model,
                item["ids"],
                output_length,
                item.get("pixel_values"),
                item.get("pixel_attention_mask"),
                teacher=teacher,
            )
            logits.append(out)
            if tag == "fp32_logits":
                teachers.append(out.argmax(dim=-1).view(-1))
        result[tag] = logits
        del model
        gc.collect()
    return result


# =============================================================================
# Tiny checkpoint of the CPU tests
# =============================================================================

#: The text decoder of the tiny checkpoint: 8 Q heads and 2 KV heads, so that
#: at TP 4 each rank holds 2 Q heads and 1 KV head shared by 2 ranks, as each
#: rank of the 8B model holds at TP 16. The head dimension is 64, the smallest
#: that the fused RoPE kernel takes. The vocabulary (1001) is not a multiple
#: of 4, so the embedding and the LM head pad their last shard.
TINY_TEXT_CONFIG = {
    "vocab_size": 1001,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-5,
    "hidden_act": "silu",
    "rope_theta": 500000.0,
    "rope_scaling": {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 64,
    },
    "tie_word_embeddings": False,
    "attention_bias": False,
    "mlp_bias": False,
    "pad_token_id": 0,
}

#: The vision encoder of the tiny checkpoint: the tile geometry of the 8B
#: model (364 x 364, 14 x 14 patches, 676 patches, 169 merged tokens), with 4
#: heads and an intermediate size (344) that pads to 128 on each encoder TP
#: rank.
TINY_VISION_CONFIG = {
    "hidden_size": 128,
    "intermediate_size": 344,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_channels": 3,
    "image_size": 364,
    "patch_size": 14,
    "hidden_act": "gelu_pytorch_tanh",
    "layer_norm_eps": 1e-6,
}

TINY_IMAGE_TOKEN_ID = 1000


def tiny_hf_config():
    """Return the transformers ``Idefics3Config`` of the tiny checkpoint."""
    from transformers import Idefics3Config

    config = Idefics3Config(
        text_config=dict(TINY_TEXT_CONFIG, model_type="llama"),
        vision_config=dict(TINY_VISION_CONFIG),
        image_token_id=TINY_IMAGE_TOKEN_ID,
        scale_factor=2,
        tie_word_embeddings=False,
    )
    config.architectures = [ARCHITECTURE]
    config.torch_dtype = torch.bfloat16
    return config


def save_tiny_checkpoint(path: str, seed: int = 0) -> str:
    """Save a random tiny Idefics3 checkpoint in BF16 with the real key layout.

    The weights are drawn with a fixed seed and a scale that keeps the
    activations of every layer near unit size.
    """
    from transformers import Idefics3ForConditionalGeneration

    torch.manual_seed(seed)
    config = tiny_hf_config()
    model = Idefics3ForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and name.endswith(".weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif param.dim() == 1:
                param.copy_(0.02 * torch.randn_like(param))
            else:
                fan_in = param[0].numel()
                param.copy_(torch.randn_like(param) / fan_in**0.5)
    model.to(torch.bfloat16).save_pretrained(path, safe_serialization=True)
    return path
