# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the TeleChat2 contrib tests.

The helpers give:
- The pinned checkpoint (``chuhac/TeleChat2-35B`` at a fixed revision) and
  its ``config.json``.
- The small files of the checkpoint (the JSON files, the remote code and
  ``tokenizer.model``) for the CPU tests, which do not need the weights.
- A tiny random TeleChat2 checkpoint in the layout of the published
  checkpoint, for the CPU tests of the full load and forward paths.

The checkpoint comes from the environment: ``TELECHAT2_35B_CHECKPOINT_PATH``
points at a local copy of the pinned revision. Without it, the files come from
the Hugging Face Hub at the pinned revision.
"""

from __future__ import annotations

import json
import os
import shutil

import torch

import telechat2_reference as ref

MODEL_ID = "chuhac/TeleChat2-35B"
HF_REVISION = "4ad11491b02120a4ac66a035ef6f58d1b07b1736"
# The architecture in the checkpoint's config.json.
ARCHITECTURE = "TeleChatForCausalLM"
CHECKPOINT_ENV = "TELECHAT2_35B_CHECKPOINT_PATH"

# The files of the checkpoint that the CPU tests read: config.json,
# tokenizer_config.json, generation_config.json, the remote code of the config,
# the tokenizer and the model, and the sentencepiece model.
SMALL_FILE_PATTERNS = ["*.json", "*.py", "tokenizer.model"]

# A tiny TeleChat2 geometry: 2 layers, 4 heads of 128 dims (MHA), so that TP 2
# puts 2 Q heads and 2 KV heads on each rank, as TP 16 puts 3 of each on each
# rank for the 35B checkpoint (more than one KV head per rank).
TINY_OVERRIDES = {
    "hidden_size": 512,
    "n_head": 4,
    "num_key_value_heads": 4,
    "n_layer": 2,
    "ffn_hidden_size": 1024,
    "vocab_size": 1024,
    "flash_attn": False,
}


# =============================================================================
# Pinned checkpoint
# =============================================================================


def _checkpoint_from_env() -> str | None:
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path} has no config.json. Set the variable to a "
            "TeleChat2-35B checkpoint directory."
        )
    return path


def get_checkpoint() -> str:
    """Return a local directory of the pinned checkpoint revision.

    ``TELECHAT2_35B_CHECKPOINT_PATH`` points at a checkpoint that is already on
    disk. Without it, download the small files and the 8 safetensors shards
    of the pinned revision (about 71 GB) from the Hub. The repository also
    holds ``.bin`` copies of the weights, which are not downloaded.
    """
    path = _checkpoint_from_env()
    if path:
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=SMALL_FILE_PATTERNS + ["*.safetensors"],
    )


def get_small_files_dir() -> str:
    """Return a local directory with the small files of the pinned revision.

    That is the checkpoint directory when ``TELECHAT2_35B_CHECKPOINT_PATH`` is
    set. Otherwise download the JSON files, the remote code and
    ``tokenizer.model`` of the pinned revision (a few MB), without weights.
    """
    path = _checkpoint_from_env()
    if path:
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=SMALL_FILE_PATTERNS
    )


def get_config_dict() -> dict:
    """Return ``config.json`` of the pinned checkpoint revision as a dict."""
    with open(os.path.join(get_small_files_dir(), "config.json")) as f:
        return json.load(f)


# =============================================================================
# Tiny random checkpoint
# =============================================================================


def tiny_config_dict(**overrides) -> dict:
    """Return the pinned ``config.json`` with the tiny geometry applied."""
    raw = get_config_dict()
    raw.update(TINY_OVERRIDES)
    raw.update(overrides)
    return raw


def random_checkpoint_tensors(cfg: dict, seed: int) -> dict[str, torch.Tensor]:
    """Return random BF16 tensors under the checkpoint keys of ``cfg``.

    Args:
        cfg: A config of :func:`telechat2_reference.normalize_config`.
        seed: The seed of the random weights.

    Returns:
        The checkpoint keys mapped to BF16 tensors in the HF ``[out, in]``
        layout.
    """
    generator = torch.Generator().manual_seed(seed)
    h, hd = cfg["hidden_size"], cfg["head_dim"]
    q = cfg["num_heads"] * hd
    kv2 = 2 * cfg["num_kv_heads"] * hd
    ffn, vocab = cfg["intermediate_size"], cfg["vocab_size"]

    def rnd(*shape, scale=0.02, base=0.0):
        return base + scale * torch.randn(*shape, generator=generator)

    tensors = {
        ref.GLOBAL_KEYS["embed"]: rnd(vocab, h, scale=1.0),
        ref.GLOBAL_KEYS["final_norm"]: rnd(h, scale=0.1, base=1.0),
        ref.GLOBAL_KEYS["lm_head"]: rnd(vocab, h, scale=0.05),
    }
    shapes = {
        "query": (q, h),
        "key_value": (kv2, h),
        "dense": (h, q),
        "dense_bias": (h,),
        "gate": (ffn, h),
        "up": (ffn, h),
        "down": (h, ffn),
        "down_bias": (h,),
    }
    for i in range(cfg["num_layers"]):
        for name, key in ref.layer_weight_keys(i).items():
            if name in ("input_norm", "post_norm"):
                tensors[key] = rnd(h, scale=0.1, base=1.0)
            else:
                tensors[key] = rnd(*shapes[name])
    return {k: v.to(torch.bfloat16).contiguous() for k, v in tensors.items()}


def write_tiny_checkpoint(path: str, seed: int = 0, **overrides) -> dict:
    """Write a tiny random TeleChat2 checkpoint to ``path``.

    The directory gets the remote code and the tokenizer files of the pinned
    revision, its ``config.json`` with the tiny geometry, and one
    ``model.safetensors`` with random BF16 weights.

    Args:
        path: The directory to write.
        seed: The seed of the random weights.
        **overrides: More ``config.json`` fields.

    Returns:
        The ``config.json`` dict of the tiny checkpoint.
    """
    from safetensors.torch import save_file

    source = get_small_files_dir()
    for name in os.listdir(source):
        if name.endswith(".py") or name in (
            "tokenizer.model",
            "tokenizer_config.json",
        ):
            shutil.copy(os.path.join(source, name), path)

    raw = tiny_config_dict(**overrides)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(raw, f, indent=2)

    tensors = random_checkpoint_tensors(ref.normalize_config(raw), seed)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    return raw
