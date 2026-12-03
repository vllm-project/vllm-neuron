# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Mistral-Small-3.1 tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference: ``transformers``
  ``Mistral3ForConditionalGeneration``. This module does not use the model
  code in ``src/``.
- A tiny random checkpoint with the key layout of the pinned checkpoint, for
  the CPU tests. It also has a ``consolidated.safetensors`` file, as the
  pinned repository does.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"
# The HF revision that the tests and the README pin.
REVISION = "6422280d08bb8453a133c022ef110d6fdef41559"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "MISTRAL3_CHECKPOINT_DIR"

ARCHITECTURE = "Mistral3ForConditionalGeneration"
# The key prefixes of the checkpoint.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"
HF_VISION_PREFIX = "vision_tower"
HF_PROJECTOR_PREFIX = "multi_modal_projector"
CONSOLIDATED_FILE = "consolidated.safetensors"

# The tokenizer and generation files, which the tiny checkpoint reuses.
TOKENIZER_FILES = (
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)

#: The ``config.json`` of the checkpoint at REVISION.
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "image_token_index": 10,
    "model_type": "mistral3",
    "multimodal_projector_bias": False,
    "projector_hidden_act": "gelu",
    "spatial_merge_size": 2,
    "text_config": {
        "attention_dropout": 0.0,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "initializer_range": 0.02,
        "intermediate_size": 32768,
        "max_position_embeddings": 131072,
        "model_type": "mistral",
        "num_attention_heads": 32,
        "num_hidden_layers": 40,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_theta": 1000000000.0,
        "sliding_window": None,
        "use_cache": True,
        "vocab_size": 131072,
    },
    "torch_dtype": "bfloat16",
    "transformers_version": "4.50.0.dev0",
    "vision_config": {
        "attention_dropout": 0.0,
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": 1024,
        "image_size": 1540,
        "initializer_range": 0.02,
        "intermediate_size": 4096,
        "model_type": "pixtral",
        "num_attention_heads": 16,
        "num_channels": 3,
        "num_hidden_layers": 24,
        "patch_size": 14,
        "rope_theta": 10000.0,
    },
    "vision_feature_layer": -1,
}


# ============================================================================
# Checkpoint access
# ============================================================================


def local_checkpoint_dir() -> str | None:
    """Return the local snapshot of ``CHECKPOINT_ENV``, or None when it is unset."""
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "model.safetensors.index.json")):
        raise RuntimeError(
            f"{CHECKPOINT_ENV}={path} has no model.safetensors.index.json. Point "
            f"it to a snapshot of {MODEL_ID} at revision {REVISION}."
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
    """Return a local directory with the configs, tokenizer and weights of REVISION.

    Without ``MISTRAL3_CHECKPOINT_DIR``, this downloads the HuggingFace-format
    files of REVISION (about 48 GB) from the HuggingFace Hub. It skips
    ``consolidated.safetensors``, the second copy of the weights.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["*.json", "model-*.safetensors", "chat_template.jinja"],
        ignore_patterns=["params.json", "tekken.json"],
    )


def read_config(checkpoint_dir: str) -> dict:
    """Return the ``config.json`` of a checkpoint directory as a dict."""
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


def weight_map(checkpoint_dir: str | None = None) -> dict[str, str]:
    """Return the tensor-to-shard map of the index of a checkpoint.

    Without ``checkpoint_dir``, the index of the pinned checkpoint.
    """
    if checkpoint_dir is None:
        path = checkpoint_file("model.safetensors.index.json")
    else:
        path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    with open(path) as f:
        return json.load(f)["weight_map"]


def read_tensors(checkpoint_dir: str, names: list[str]) -> dict[str, torch.Tensor]:
    """Read the named tensors of an indexed checkpoint on CPU, as stored."""
    from safetensors import safe_open

    shards = weight_map(checkpoint_dir)
    out = {}
    for shard in sorted({shards[name] for name in names}):
        with safe_open(os.path.join(checkpoint_dir, shard), "pt") as f:
            for name in names:
                if shards[name] == shard:
                    out[name] = f.get_tensor(name)
    return out


# ============================================================================
# HF reference
# ============================================================================


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the HF Mistral3 model of a checkpoint directory on CPU, in eval mode.

    The model loads from the index shards (the HuggingFace format) in
    ``dtype``.
    """
    from transformers import Mistral3ForConditionalGeneration

    model = Mistral3ForConditionalGeneration.from_pretrained(
        checkpoint_dir, dtype=dtype, attn_implementation="sdpa"
    )
    return model.eval()


def hf_text_logits(model, ids: list[int]) -> torch.Tensor:
    """Return the FP32 logits of every position of a text prompt, ``[T, vocab]``."""
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids], dtype=torch.long)).logits
    return logits[0].float()


# ============================================================================
# Tiny random checkpoint (CPU tests)
# ============================================================================

#: The text config of the tiny checkpoint: 2 layers with the per-rank head
#: geometry of the 24B model at TP 16, at TP 4: 8 Q heads and 2 KV heads of
#: head_dim 128 give 2 Q heads and 1 KV head per rank (each KV head on 2 ranks).
#: As in the 24B model, heads x head_dim (1024) is not the hidden size (512).
TINY_TEXT_CONFIG = {
    "model_type": "mistral",
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "max_position_embeddings": 131072,
    "rms_norm_eps": 1e-05,
    "rope_theta": 1000000000.0,
    "sliding_window": None,
    "vocab_size": 131072,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
}
#: The vision config of the tiny checkpoint: one small Pixtral layer, so that
#: the checkpoint has vision tensors that the text model must skip.
TINY_VISION_CONFIG = {
    "model_type": "pixtral",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "head_dim": 32,
    "image_size": 112,
    "patch_size": 14,
    "num_channels": 3,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
}


def tiny_config_json() -> dict:
    """Return the ``config.json`` of the tiny checkpoint."""
    config = {
        key: value
        for key, value in PINNED_CONFIG.items()
        if key not in ("text_config", "vision_config", "transformers_version")
    }
    config["text_config"] = dict(TINY_TEXT_CONFIG)
    config["vision_config"] = dict(TINY_VISION_CONFIG)
    return config


def hf_config(config: dict):
    """Return the HF ``Mistral3Config`` of a ``config.json`` dict."""
    from transformers import Mistral3Config

    raw = {k: v for k, v in config.items() if k not in ("architectures",)}
    return Mistral3Config(**raw)


#: The HF state-dict prefixes of transformers 5 and the prefixes of the
#: checkpoint. The checkpoint keeps the older names.
_HF_TO_CHECKPOINT = (
    ("model.language_model.", "language_model.model."),
    ("model.vision_tower.", "vision_tower."),
    ("model.multi_modal_projector.", "multi_modal_projector."),
    ("lm_head.", "language_model.lm_head."),
)


def checkpoint_key(name: str) -> str:
    """Map an HF state-dict key to the key name of the checkpoint.

    Example:
        >>> checkpoint_key("model.language_model.norm.weight")
        'language_model.model.norm.weight'
        >>> checkpoint_key("lm_head.weight")
        'language_model.lm_head.weight'
    """
    for new, old in _HF_TO_CHECKPOINT:
        if name.startswith(new):
            return old + name[len(new) :]
    return name


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random Mistral3 checkpoint (BF16) with the tokenizer files.

    The HF model draws the shapes. Each weight gets random values; the norm
    weights get values near 1, so that every norm changes its input. The
    ``lm_head`` gets its own random values, so that a tied head would show.
    The tensors are split into two index shards with the key names of the
    pinned checkpoint. ``consolidated.safetensors`` holds a second copy of the
    embedding under a Mistral-format name, which the index does not list, as
    in the pinned repository. The tokenizer files come from the pinned
    checkpoint.
    """
    import shutil

    from safetensors.torch import save_file
    from transformers import Mistral3ForConditionalGeneration

    config = tiny_config_json()
    torch.manual_seed(seed)
    model = Mistral3ForConditionalGeneration(hf_config(config)).eval()
    state = {}
    for name, tensor in model.state_dict().items():
        if "norm" in name and name.endswith("weight"):
            tensor = 1.0 + 0.1 * torch.randn_like(tensor)
        else:
            tensor = 0.05 * torch.randn_like(tensor)
        state[checkpoint_key(name)] = tensor.to(torch.bfloat16).contiguous()

    os.makedirs(path, exist_ok=True)
    names = sorted(state)
    shards = {
        "model-00001-of-00002.safetensors": names[: len(names) // 2],
        "model-00002-of-00002.safetensors": names[len(names) // 2 :],
    }
    index = {"metadata": {}, "weight_map": {}}
    for shard, keys in shards.items():
        save_file(
            {k: state[k] for k in keys},
            os.path.join(path, shard),
            metadata={"format": "pt"},
        )
        index["weight_map"].update({k: shard for k in keys})
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)
    save_file(
        {"tok_embeddings.weight": state[f"{HF_TEXT_PREFIX}.embed_tokens.weight"]},
        os.path.join(path, CONSOLIDATED_FILE),
        metadata={"format": "pt"},
    )
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for name in TOKENIZER_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(path, name))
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
