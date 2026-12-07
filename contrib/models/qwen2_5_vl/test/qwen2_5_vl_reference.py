# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Qwen2.5-VL tests.

- The pinned checkpoint and its local resolution.
- A tiny random checkpoint with the Qwen2.5-VL key layout, for CPU tests,
  saved by the HuggingFace ``Qwen2_5_VLForConditionalGeneration`` class.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
# The HF revision that the tests and the README pin.
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "QWEN2_5_VL_CHECKPOINT_DIR"

ARCHITECTURE = "Qwen2_5_VLForConditionalGeneration"

# The files that the reference and the tests read: the configs, the tokenizer
# and the safetensors shards.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors", "merges.txt", "vocab.json"]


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


def read_config_json() -> dict:
    """Return the ``config.json`` of the pinned checkpoint as a dict."""
    with open(checkpoint_file("config.json")) as f:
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
# Tiny random checkpoint
# ============================================================================

# The head geometry of Qwen2.5-VL-3B-Instruct (16 Q heads, 2 KV heads,
# head_dim 128, hidden size 2048), with 2 layers, a small vocabulary and a
# small MLP. TP 4 gives each rank 4 Q heads and 1 KV head, and two ranks share
# each KV head, as with the 3B checkpoint.
TINY_TEXT_CONFIG = {
    "hidden_size": 2048,
    "intermediate_size": 2048,
    "num_hidden_layers": 2,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24]},
    "bos_token_id": 0,
    "eos_token_id": 1,
}

# A one-block vision tower, so that the checkpoint has vision tensors that the
# text model must skip.
TINY_VISION_CONFIG = {
    "depth": 1,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 2,
    "out_hidden_size": 2048,
    "patch_size": 14,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "window_size": 112,
    "fullatt_block_indexes": [0],
}


def tiny_config(tie_word_embeddings: bool = True, **text_overrides):
    """Return a Qwen2.5-VL config with a tiny text decoder and vision tower."""
    from transformers import Qwen2_5_VLConfig

    config = Qwen2_5_VLConfig(
        text_config=dict(TINY_TEXT_CONFIG, **text_overrides),
        vision_config=dict(TINY_VISION_CONFIG),
        tie_word_embeddings=tie_word_embeddings,
    )
    config.architectures = [ARCHITECTURE]
    return config


def save_tiny_checkpoint(
    path: str, seed: int = 42, tie_word_embeddings: bool = True, **text_overrides
) -> str:
    """Save a tiny random BF16 checkpoint and return its path.

    The HF class writes the key layout of the pinned checkpoint: ``model.*``
    for the text decoder, ``visual.*`` for the vision tower, and no
    ``lm_head.weight`` when the embeddings are tied. The weights are random,
    with nonzero biases and norm weights near 1.
    """
    from transformers import Qwen2_5_VLForConditionalGeneration

    config = tiny_config(tie_word_embeddings, **text_overrides)
    torch.manual_seed(seed)
    model = Qwen2_5_VLForConditionalGeneration(config).float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("ln_q.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith(".bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    model = model.to(torch.bfloat16)
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    return path


def load_hf_reference(checkpoint_dir: str, dtype: torch.dtype):
    """Load the HF ``Qwen2_5_VLForConditionalGeneration`` of a checkpoint."""
    from transformers import Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        checkpoint_dir, dtype=dtype, attn_implementation="sdpa"
    )
    return model.to(dtype).eval()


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
