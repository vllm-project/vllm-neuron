# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the R-4B tests: checkpoint, HF reference, test picture.

- The checkpoint: a local snapshot of the pinned revision from
  ``R_VL_CHECKPOINT_PATH``, or a download of that revision from the
  HuggingFace Hub.
- The HF reference: the checkpoint's own model code (``modeling_r.py``,
  loaded with ``trust_remote_code``), run on the host CPU. The goldens follow
  the plugin's reference path: an FP32 greedy pass with the KV cache, then a
  BF16 pass teacher-forced along the FP32 tokens
  (``vllm_neuron.accuracy.goldens.reference_logits``).
- The test picture, drawn in code, and the image prompt.
- A tiny random checkpoint with the R-4B key names, for the CPU unit tests.

Nothing here uses an output of the model code in ``src/``.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
from typing import Any

import torch
import torch.nn as nn

MODEL_ID = "YannQi/R-4B"
#: The HF revision that the tests and both READMEs pin.
REVISION = "0fbbf22db6867d9ac260d8181ac655fd915c9415"
#: A local snapshot of the pinned revision. Without it, the tests download it.
CHECKPOINT_ENV = "R_VL_CHECKPOINT_PATH"
ARCHITECTURE = "RForConditionalGeneration"

IMAGE_TOKEN_ID = 151669
#: The LM head width. The tokenizer has fewer ids (151671).
VOCAB_SIZE = 152000

#: The files of a snapshot without the weights: the config, the tokenizer,
#: the processor and the remote code.
CONFIG_PATTERNS = ["*.json", "*.py", "*.jinja", "*.txt"]

#: The checkpoint keys that the model code does not read. The SigLIP
#: post_layernorm is not applied (feature layer -1 is the output of the last
#: encoder layer), and lm_head is tied to embed_tokens.
UNUSED_KEYS = (
    "lm_head.weight",
    "model.vision_tower.vision_model.post_layernorm.weight",
    "model.vision_tower.vision_model.post_layernorm.bias",
)

# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


def local_checkpoint_dir() -> str | None:
    """Return ``R_VL_CHECKPOINT_PATH`` if it is set.

    Raises:
        FileNotFoundError: If the path has no config.json.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path} has no config.json. Set it to a snapshot of "
            f"{MODEL_ID} at revision {REVISION}."
        )
    return path


def resolve_config_dir() -> str:
    """Return a directory with the config, tokenizer and remote code files."""
    local = local_checkpoint_dir()
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=CONFIG_PATTERNS
    )


def resolve_checkpoint_dir() -> str:
    """Return a directory with the full checkpoint (about 9.6 GB of weights)."""
    local = local_checkpoint_dir()
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


def read_config(path: str | None = None) -> dict[str, Any]:
    """Return the ``config.json`` dict of the checkpoint (or of ``path``)."""
    path = path or resolve_config_dir()
    with open(os.path.join(path, "config.json")) as f:
        return json.load(f)


def read_weight_map(path: str | None = None) -> dict[str, str]:
    """Return the safetensors index weight map (key -> shard file)."""
    path = path or resolve_config_dir()
    with open(os.path.join(path, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


# ---------------------------------------------------------------------------
# HF reference (the checkpoint's remote code)
# ---------------------------------------------------------------------------


def remote_class(name: str, code_dir: str | None = None):
    """Return a class of the checkpoint's remote code, ``"<module>.<class>"``."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module(name, code_dir or resolve_config_dir())


def _hf_model_class(code_dir: str):
    cls = remote_class("modeling_r.RForConditionalGeneration", code_dir)
    # The remote class gives _tied_weights_keys as a list. transformers 5 needs
    # a dict of target -> source. The tie itself is the same.
    if isinstance(getattr(cls, "_tied_weights_keys", None), list):
        cls._tied_weights_keys = {
            "lm_head.weight": "model.language_model.embed_tokens.weight"
        }
    return cls


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype, config=None) -> nn.Module:
    """Load the remote-code HF R-4B model in ``dtype`` with eager attention.

    Raises:
        RuntimeError: If a weight did not load, or the vision tower does not
            hold the checkpoint weights.
    """
    from transformers import AutoConfig

    code_dir = resolve_config_dir() if config is None else checkpoint_dir
    cls = _hf_model_class(code_dir)
    if config is None:
        config = AutoConfig.from_pretrained(checkpoint_dir, trust_remote_code=True)
    model, info = cls.from_pretrained(
        checkpoint_dir,
        config=config,
        dtype=dtype,
        attn_implementation="eager",
        output_loading_info=True,
    )
    missing = [k for k in info["missing_keys"] if k != "lm_head.weight"]
    if missing:
        raise RuntimeError(f"The HF reference did not load {missing[:8]}.")
    # A vision key that does not map loads as missing and keeps its random
    # init. Compare one vision weight with the checkpoint.
    from safetensors import safe_open

    key = "model.vision_tower.vision_model.embeddings.patch_embedding.weight"
    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    shard = (
        json.load(open(index))["weight_map"][key]
        if os.path.isfile(index)
        else "model.safetensors"
    )
    with safe_open(os.path.join(checkpoint_dir, shard), framework="pt") as f:
        expected = f.get_tensor(key)
    actual = model.model.vision_tower.embeddings.patch_embedding.weight
    if not torch.equal(actual.detach().float(), expected.to(actual.dtype).float()):
        raise RuntimeError(
            "The HF reference vision tower does not hold the checkpoint weights."
        )
    # The remote code builds the vision tower from vision_config, which keeps
    # its own dtype. Cast the full model, so each module runs in ``dtype``.
    return model.to(dtype).eval()


class _PrefillImage(nn.Module):
    """Give the image inputs to the HF model in the prefill call only.

    The plugin's reference functions call ``model(input_ids, cache_position=...,
    past_key_values=..., ...)``. The prefill call (cache position 0) of an image
    prompt also needs the pixel values; the decode calls must not get them.
    """

    def __init__(self, model: nn.Module, image_inputs: dict | None):
        super().__init__()
        self.model = model
        self.image_inputs = image_inputs or {}

    def forward(self, input_ids, cache_position=None, **kwargs):
        if self.image_inputs and int(cache_position[0]) == 0:
            kwargs = {**kwargs, **self.image_inputs}
        return self.model(input_ids, cache_position=cache_position, **kwargs)


def compute_goldens(
    checkpoint_dir: str,
    items: list[dict],
    output_length: int,
    dtype: torch.dtype,
) -> dict:
    """Return the FP32 greedy logits and the teacher-forced ``dtype`` logits.

    Args:
        checkpoint_dir: The checkpoint directory.
        items: One dict per prompt with ``ids`` (the expanded prompt ids) and,
            for an image prompt, ``image_inputs`` (``pixel_values``,
            ``image_sizes`` and ``batch_num_images`` of the HF processor).
        output_length: The generated tokens of each prompt.
        dtype: The target dtype of the second pass.

    Returns:
        ``{"input_ids", "fp32_logits", "dtype_logits"}`` in the format of
        ``get_cached_reference_goldens``.
    """
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_reference_logits,
        generate_teacher_forced_logits,
    )

    def wrap(model, item, pass_dtype):
        inputs = item.get("image_inputs")
        if inputs is not None:
            inputs = dict(inputs)
            inputs["pixel_values"] = inputs["pixel_values"].to(pass_dtype)
        return _PrefillImage(model, inputs)

    ids = [torch.tensor([item["ids"]], dtype=torch.long) for item in items]

    model = load_hf_model(checkpoint_dir, torch.float32)
    fp32_logits = [
        generate_reference_logits(wrap(model, item, torch.float32), x, output_length)
        for item, x in zip(items, ids)
    ]
    del model
    gc.collect()

    teachers = [logits.argmax(dim=2) for logits in fp32_logits]
    model = load_hf_model(checkpoint_dir, dtype)
    dtype_logits = [
        generate_teacher_forced_logits(wrap(model, item, dtype), x, teacher)
        for item, x, teacher in zip(items, ids, teachers)
    ]
    del model
    gc.collect()
    return {
        "input_ids": [x.tolist() for x in ids],
        "fp32_logits": [logits.float() for logits in fp32_logits],
        "dtype_logits": dtype_logits,
    }


# ---------------------------------------------------------------------------
# Test picture and image prompt
# ---------------------------------------------------------------------------

#: The (height, width) of the test picture. The anyres grid of a 384 x 384
#: image is 1 x 2 crops plus the base crop (3 crops), and the packing gives
#: 729 + 27 x 29 = 1512 image tokens.
IMAGE_HW = (384, 384)
NUM_IMAGE_CROPS = 3
NUM_IMAGE_TOKENS = 1512


def make_image():
    """Draw the test picture: a sky, a field, a sun, a house and a tree."""
    from PIL import Image, ImageDraw

    h, w = IMAGE_HW
    image = Image.new("RGB", (w, h), (135, 190, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 260, w, h], fill=(70, 150, 60))
    draw.ellipse([290, 30, 350, 90], fill=(250, 210, 40))
    draw.rectangle([90, 180, 210, 290], fill=(200, 60, 50))
    draw.polygon([(80, 180), (150, 120), (220, 180)], fill=(110, 60, 40))
    draw.rectangle([135, 235, 165, 290], fill=(90, 50, 30))
    draw.rectangle([270, 200, 285, 290], fill=(100, 70, 40))
    draw.ellipse([245, 140, 310, 215], fill=(40, 110, 40))
    return image


def image_digest(image) -> str:
    """Return the SHA-256 of the picture's size and pixels."""
    digest = hashlib.sha256(f"{image.size}{image.mode}".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def image_chat_text(processor, question: str) -> str:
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


def image_prompt(processor, question: str, image) -> tuple[list[int], dict]:
    """Return the expanded prompt ids and the HF image inputs of one image.

    Returns:
        ``(ids, image_inputs)``. ``ids`` holds one ``IMAGE_TOKEN_ID`` for each
        image token. ``image_inputs`` holds ``pixel_values``
        (``[1, crops, 3, 384, 384]``), ``image_sizes`` and ``batch_num_images``.
    """
    inputs = processor(
        text=[image_chat_text(processor, question)],
        images=[image],
        return_tensors="pt",
    )
    image_inputs = {
        k: inputs[k]
        for k in ("pixel_values", "image_sizes", "batch_num_images")
        if k in inputs
    }
    return inputs["input_ids"][0].tolist(), image_inputs


def collapse_image_runs(ids: list[int], image_token_id: int = IMAGE_TOKEN_ID):
    """Collapse each run of image tokens to one placeholder token.

    R-4B has no vision start or end token around the image tokens, so vLLM's
    processor expands each single placeholder back to the image tokens.
    """
    out: list[int] = []
    for tok in ids:
        if tok == image_token_id and out and out[-1] == image_token_id:
            continue
        out.append(tok)
    return out


# ---------------------------------------------------------------------------
# Tiny random checkpoint (CPU unit tests)
# ---------------------------------------------------------------------------

#: 4 Q heads and 2 KV heads of 128 (2 Q heads and 1 KV head on each rank at
#: TP 2), tied embeddings, as in R-4B.
TINY_TEXT_CONFIG: dict[str, Any] = {
    "model_type": "qwen3",
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 512,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000,
    "rope_scaling": None,
    "hidden_act": "silu",
    "attention_bias": False,
    "tie_word_embeddings": True,
    "use_sliding_window": False,
    "sliding_window": None,
    "torch_dtype": "bfloat16",
}
#: 4 vision heads of 16 (2 on each rank at encoder TP 2), an intermediate size
#: of 200 (100 on each rank, padded to 128), and 28 x 28 crops of 14 x 14
#: patches: 4 patches per crop.
TINY_VISION_CONFIG: dict[str, Any] = {
    "model_type": "siglip_vision_model",
    "hidden_size": 64,
    "intermediate_size": 200,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "image_size": 28,
    "patch_size": 14,
    "num_channels": 3,
    "layer_norm_eps": 1e-6,
    "hidden_act": "gelu_pytorch_tanh",
    "vision_use_head": False,
    "torch_dtype": "bfloat16",
}
TINY_IMAGE_TOKEN_ID = 7
TINY_PINPOINTS = [[28, 56], [56, 28], [56, 56]]

TEXT_PREFIX = "model.language_model."
VISION_PREFIX = "model.vision_tower.vision_model."
PROJECTOR_PREFIX = "model.multi_modal_projector."


def tiny_config_json() -> dict[str, Any]:
    """Return the ``config.json`` of the tiny checkpoint (the R-4B layout)."""
    return {
        "architectures": [ARCHITECTURE],
        "model_type": "R",
        "text_config": copy.deepcopy(TINY_TEXT_CONFIG),
        "vision_config": copy.deepcopy(TINY_VISION_CONFIG),
        "image_token_index": TINY_IMAGE_TOKEN_ID,
        "image_grid_pinpoints": copy.deepcopy(TINY_PINPOINTS),
        "tie_word_embeddings": True,
        "projector_hidden_act": "gelu",
        "multimodal_projector_bias": True,
        "use_image_newline_parameter": True,
        "vision_feature_layer": -1,
        "vision_feature_select_strategy": "full",
        "vision_aspect_ratio": "anyres",
        "pad_token_id": 0,
        "eos_token_id": 1,
        "torch_dtype": "bfloat16",
    }


def tiny_state(seed: int = 42) -> dict[str, torch.Tensor]:
    """Return random BF16 tensors with the R-4B checkpoint key names."""
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.05):
        return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16)

    def ones(*shape):
        return (1.0 + torch.randn(*shape, generator=gen) * 0.05).to(torch.bfloat16)

    t, v = TINY_TEXT_CONFIG, TINY_VISION_CONFIG
    h, hd, inter = t["hidden_size"], t["head_dim"], t["intermediate_size"]
    q, kv = t["num_attention_heads"] * hd, t["num_key_value_heads"] * hd
    embed = rand(t["vocab_size"], h, scale=1.0)
    state = {
        f"{TEXT_PREFIX}embed_tokens.weight": embed,
        f"{TEXT_PREFIX}norm.weight": ones(h),
        # The checkpoint holds a copy of the tied LM head.
        "lm_head.weight": embed.clone(),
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

    vh, vi = v["hidden_size"], v["intermediate_size"]
    ps, ch = v["patch_size"], v["num_channels"]
    num_patches = (v["image_size"] // ps) ** 2
    state.update(
        {
            f"{VISION_PREFIX}embeddings.patch_embedding.weight": rand(vh, ch, ps, ps),
            f"{VISION_PREFIX}embeddings.patch_embedding.bias": rand(vh),
            f"{VISION_PREFIX}embeddings.position_embedding.weight": rand(
                num_patches, vh, scale=0.5
            ),
            f"{VISION_PREFIX}post_layernorm.weight": ones(vh),
            f"{VISION_PREFIX}post_layernorm.bias": rand(vh),
        }
    )
    for i in range(v["num_hidden_layers"]):
        p = f"{VISION_PREFIX}encoder.layers.{i}."
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            state[f"{p}self_attn.{proj}.weight"] = rand(vh, vh, scale=0.2)
            state[f"{p}self_attn.{proj}.bias"] = rand(vh)
        for norm in ("layer_norm1", "layer_norm2"):
            state[f"{p}{norm}.weight"] = ones(vh)
            state[f"{p}{norm}.bias"] = rand(vh)
        state[f"{p}mlp.fc1.weight"] = rand(vi, vh, scale=0.2)
        state[f"{p}mlp.fc1.bias"] = rand(vi)
        state[f"{p}mlp.fc2.weight"] = rand(vh, vi, scale=0.2)
        state[f"{p}mlp.fc2.bias"] = rand(vh)
    state.update(
        {
            f"{PROJECTOR_PREFIX}pre_norm.weight": ones(vh),
            f"{PROJECTOR_PREFIX}pre_norm.bias": rand(vh),
            f"{PROJECTOR_PREFIX}linear_1.weight": rand(h, vh, scale=0.2),
            f"{PROJECTOR_PREFIX}linear_1.bias": rand(h),
            f"{PROJECTOR_PREFIX}linear_2.weight": rand(h, h, scale=0.1),
            f"{PROJECTOR_PREFIX}linear_2.bias": rand(h),
            "model.image_newline": rand(h, scale=1.0),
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


def tiny_hf_config(code_dir: str | None = None):
    """Return the remote-code ``RConfig`` of the tiny checkpoint."""
    config_cls = remote_class("configuration_r.RConfig", code_dir)
    kwargs = tiny_config_json()
    kwargs.pop("model_type")
    return config_cls(**kwargs)


def load_tiny_hf_model(tiny_dir: str, dtype: torch.dtype, code_dir: str | None = None):
    """Load the tiny checkpoint into the checkpoint's remote-code model class."""
    code_dir = code_dir or resolve_config_dir()
    cls = _hf_model_class(code_dir)
    model, info = cls.from_pretrained(
        tiny_dir,
        config=tiny_hf_config(code_dir),
        dtype=dtype,
        attn_implementation="eager",
        output_loading_info=True,
    )
    missing = [k for k in info["missing_keys"] if k != "lm_head.weight"]
    if missing:
        raise RuntimeError(f"The tiny HF reference did not load {missing[:8]}.")
    return model.to(dtype).eval()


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
