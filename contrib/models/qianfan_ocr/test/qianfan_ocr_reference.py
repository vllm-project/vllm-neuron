# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Qianfan-OCR tests.

- The pinned checkpoint and its local resolution.
- The HF reference for text prompts: the ``Qwen3ForCausalLM`` class built into
  transformers, with the text weights of the checkpoint.
- A tiny random checkpoint with the Qianfan-OCR ``config.json`` and key
  layout, for the CPU tests.
- The per-layer attention metadata that the model runner gives the model.

Why ``Qwen3ForCausalLM`` is the reference
-----------------------------------------
transformers has a class for the checkpoint (``model_type`` ``qianfan_ocr``):
an InternViT vision tower, a projector and a language model that it builds
from ``text_config`` (``model_type`` ``qwen3``). For a text prompt with no
image, that class runs its language model and LM head only, which is the
``Qwen3ForCausalLM`` of ``text_config``. The checkpoint stores the text
weights under ``language_model.model.*`` and ``language_model.lm_head.weight``;
the reference loads them with the ``language_model.`` prefix removed and skips
the vision tensors (``vision_model.*`` and ``mlp1.*``). It needs neither the
vision tower nor its memory.
"""

from __future__ import annotations

import json
import os
import shutil

import torch

MODEL_ID = "baidu/Qianfan-OCR"
# The HF revision that the tests and the README pin.
REVISION = "623bf5d20d446abdb36606aa4547cd0c18886fe5"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "QIANFAN_OCR_CHECKPOINT_DIR"

ARCHITECTURE = "QianfanOCRForConditionalGeneration"

# The files that the tests read: the configs, the tokenizer and the
# safetensors shards.
CHECKPOINT_PATTERNS = [
    "*.json",
    "*.safetensors",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
]

TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
]

# The checkpoint keys of the text decoder start with this prefix.
TEXT_PREFIX = "language_model."
# The checkpoint keys that the text model does not read: the InternViT tower
# and the projector.
VISION_PREFIXES = ("vision_model.", "mlp1.")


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


def read_config_json(checkpoint_dir: str | None = None) -> dict:
    """Return the ``config.json`` of the pinned checkpoint (or of a directory)."""
    path = (
        os.path.join(checkpoint_dir, "config.json")
        if checkpoint_dir
        else checkpoint_file("config.json")
    )
    with open(path) as f:
        return json.load(f)


def read_weight_map() -> dict[str, str]:
    """Return the safetensors index weight map of the pinned checkpoint."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def _safetensors_files(checkpoint_dir: str) -> list[str]:
    return [
        os.path.join(checkpoint_dir, name)
        for name in sorted(os.listdir(checkpoint_dir))
        if name.endswith(".safetensors")
    ]


def tensor_names(checkpoint_dir: str) -> set[str]:
    """Return the tensor names in the safetensors files of a checkpoint."""
    from safetensors import safe_open

    names: set[str] = set()
    for path in _safetensors_files(checkpoint_dir):
        with safe_open(path, framework="pt", device="cpu") as f:
            names.update(f.keys())
    return names


def read_tensors(checkpoint_dir: str, names: list[str]) -> dict[str, torch.Tensor]:
    """Read the named tensors from the safetensors files of a checkpoint."""
    from safetensors import safe_open

    out = {}
    for path in _safetensors_files(checkpoint_dir):
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():
                if name in names:
                    out[name] = f.get_tensor(name)
    missing = sorted(set(names) - set(out))
    if missing:
        raise KeyError(f"The checkpoint has no tensor {missing[:4]}.")
    return out


# ============================================================================
# HF reference
# ============================================================================


def qwen3_reference_config(config_dict: dict):
    """Return the transformers ``Qwen3Config`` of a Qianfan-OCR ``config.json`` dict.

    The text fields are in ``text_config``. ``tie_word_embeddings`` is at the
    top level of the checkpoint's ``config.json``.
    """
    from transformers import Qwen3Config

    text = dict(config_dict["text_config"])
    rope = text.get("rope_parameters") or {}
    theta = text.get("rope_theta", rope.get("rope_theta", 5000000.0))
    num_heads = text["num_attention_heads"]
    config = Qwen3Config(
        vocab_size=text["vocab_size"],
        hidden_size=text["hidden_size"],
        intermediate_size=text["intermediate_size"],
        num_hidden_layers=text["num_hidden_layers"],
        num_attention_heads=num_heads,
        num_key_value_heads=text.get("num_key_value_heads", num_heads),
        head_dim=text.get("head_dim") or text["hidden_size"] // num_heads,
        hidden_act=text.get("hidden_act", "silu"),
        max_position_embeddings=text.get("max_position_embeddings", 32768),
        rms_norm_eps=text.get("rms_norm_eps", 1e-6),
        tie_word_embeddings=bool(config_dict.get("tie_word_embeddings", False)),
        rope_parameters={"rope_type": "default", "rope_theta": float(theta)},
        attention_bias=bool(text.get("attention_bias", False)),
        use_sliding_window=False,
        sliding_window=None,
        bos_token_id=text.get("bos_token_id"),
        eos_token_id=text.get("eos_token_id"),
    )
    config.architectures = ["Qwen3ForCausalLM"]
    return config


def load_hf_reference(checkpoint_dir: str, dtype: torch.dtype):
    """Load the text decoder of a Qianfan-OCR checkpoint as ``Qwen3ForCausalLM``.

    The class loads ``language_model.model.*`` and
    ``language_model.lm_head.weight`` with the ``language_model.`` prefix
    removed, and it skips the vision tensors. The load fails if a text tensor
    is missing or if a text tensor is left over.
    """
    from transformers import Qwen3ForCausalLM

    config = qwen3_reference_config(read_config_json(checkpoint_dir))
    model, info = Qwen3ForCausalLM.from_pretrained(
        checkpoint_dir,
        config=config,
        dtype=dtype,
        attn_implementation="sdpa",
        key_mapping={rf"^{TEXT_PREFIX}": ""},
        output_loading_info=True,
    )
    if info["missing_keys"]:
        raise RuntimeError(
            f"The reference has no checkpoint tensor for {sorted(info['missing_keys'])[:4]}."
        )
    unexpected = [
        k for k in info["unexpected_keys"] if not k.startswith(VISION_PREFIXES)
    ]
    if unexpected:
        raise RuntimeError(f"The reference did not load {sorted(unexpected)[:4]}.")
    return model.to(dtype).eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The head geometry of Qianfan-OCR (32 Q heads, 8 KV heads, head_dim 128), with
# 2 layers, a small hidden size and MLP, and a vocabulary that does not divide
# by 8. TP 8 gives each rank 4 Q heads and 1 KV head, as with the checkpoint,
# and 128 vocabulary columns, the last 2 of them padding.
TINY_TEXT_CONFIG = {
    "model_type": "qwen3",
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 2,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 1022,
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-6,
    "rope_theta": 5000000,
    "rope_scaling": None,
    "hidden_act": "silu",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "max_window_layers": 2,
    "sliding_window": None,
    "use_sliding_window": False,
    "torch_dtype": "bfloat16",
    "bos_token_id": 151643,
    "eos_token_id": 151645,
}

# A small InternViT vision config, so that the config has the nested layout of
# the checkpoint. The tiny checkpoint holds a few vision tensors that the text
# model must skip.
TINY_VISION_CONFIG = {
    "architectures": ["QianfanOCRVisionModel"],
    "model_type": "qianfan_ocr_vision",
    "hidden_act": "gelu",
    "hidden_size": 64,
    "image_size": 448,
    "intermediate_size": 128,
    "layer_norm_eps": 1e-6,
    "norm_type": "layer_norm",
    "num_attention_heads": 2,
    "num_channels": 3,
    "num_hidden_layers": 1,
    "patch_size": 14,
    "qkv_bias": True,
    "torch_dtype": "bfloat16",
}


def tiny_config_dict(**text_overrides) -> dict:
    """Return a ``config.json`` dict in the Qianfan-OCR layout with a tiny decoder."""
    text = dict(TINY_TEXT_CONFIG)
    text.update(text_overrides)
    return {
        "architectures": [ARCHITECTURE],
        "model_type": "qianfan_ocr",
        "downsample_ratio": 0.5,
        "dynamic_image_size": True,
        "eos_token_id": 151645,
        "force_image_size": 448,
        "image_token_id": 151671,
        "max_dynamic_patch": 12,
        "min_dynamic_patch": 1,
        "pad2square": False,
        "pad_token_id": 151643,
        "ps_version": "v2",
        "select_layer": -1,
        "template": "internvl2_5",
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "use_thumbnail": True,
        "text_config": text,
        "vision_config": dict(TINY_VISION_CONFIG),
    }


def save_tiny_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random BF16 checkpoint in the Qianfan-OCR layout and return its path.

    The text tensors come from a random ``Qwen3ForCausalLM`` (norm weights
    near 1, other weights with a standard deviation of 0.02), under the keys
    of the checkpoint: ``language_model.model.*`` and
    ``language_model.lm_head.weight``. A few random ``vision_model.*`` and
    ``mlp1.*`` tensors stand for the vision tower and the projector.
    """
    from safetensors.torch import save_file
    from transformers import Qwen3ForCausalLM

    config_dict = tiny_config_dict(**text_overrides)
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(qwen3_reference_config(config_dict)).float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    tensors = {
        TEXT_PREFIX + name: tensor.to(torch.bfloat16).contiguous()
        for name, tensor in model.state_dict().items()
    }
    vision_hidden = TINY_VISION_CONFIG["hidden_size"]
    tensors["vision_model.embeddings.class_embedding"] = 0.02 * torch.randn(
        1, 1, vision_hidden
    ).to(torch.bfloat16)
    tensors["mlp1.1.weight"] = 0.02 * torch.randn(
        config_dict["text_config"]["hidden_size"], 4 * vision_hidden
    ).to(torch.bfloat16)

    os.makedirs(path, exist_ok=True)
    save_file(
        tensors, os.path.join(path, "model.safetensors"), metadata={"format": "pt"}
    )
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)
    return path


def copy_tokenizer(path: str) -> None:
    """Copy the tokenizer files of the pinned checkpoint into ``path``."""
    for name in TOKENIZER_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(path, name))


# ============================================================================
# Attention metadata
# ============================================================================


def attn_metadata(
    num_layers: int,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    max_query_len: int,
    cached_seq_len: int | None = None,
    kv_segment_size: int | None = None,
) -> dict:
    """Build the per-layer attention metadata that the model runner gives.

    Args:
        num_layers: Number of decoder layers.
        block_table: ``[B, max_blocks_per_seq]`` int32 block table.
        slot_mapping: ``[T]`` flat KV write slots, -1 for a padding token.
        block_size: Tokens per KV block.
        max_query_len: Largest number of new tokens of a sequence. 1 is decode.
        cached_seq_len: Tokens already in the cache (segmented prefill).
        kv_segment_size: KV segment size of a segmented prefill, else None.
    """
    entry = {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.long),
        "max_query_len": max_query_len,
        "block_size": block_size,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }
    if kv_segment_size:
        entry["cached_seq_len"] = torch.tensor([[cached_seq_len]], dtype=torch.int32)
        entry["kv_segment_size"] = kv_segment_size
    return {f"layers.{i}.self_attn": dict(entry) for i in range(num_layers)}
