# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Qwen2-VL tests.

- The pinned checkpoint and its local resolution.
- The tensor names and shapes of the pinned checkpoint, read from the
  safetensors header (a local snapshot, or the Hub metadata without the
  weights).
- A tiny random checkpoint with the Qwen2-VL key layout, and its HF
  ``Qwen2VLForConditionalGeneration`` reference, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import copy
import json
import os

import torch

MODEL_ID = "opendatalab/MinerU2.5-Pro-2605-1.2B"
# The HF revision that the tests and the README pin.
REVISION = "08aaea840498d49ce16247b6263196cf02814885"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "QWEN2_VL_CHECKPOINT_DIR"

ARCHITECTURE = "Qwen2VLForConditionalGeneration"
# The checkpoint keys of the text decoder start with this prefix (the
# transformers 4 layout). The vision tower keys start with "visual.".
HF_TEXT_PREFIX = "model"
HF_VISION_PREFIX = "visual"
# The checkpoint is one safetensors file without an index file.
SAFETENSORS_FILE = "model.safetensors"

# The files that the reference and the tests read: the configs, the tokenizer
# and the weights.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "merges.txt", "vocab.json"]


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


def checkpoint_tensor_shapes() -> dict[str, tuple[int, ...]]:
    """Return ``{tensor name: shape}`` of the pinned checkpoint.

    A local snapshot gives the safetensors header of its file. Without one,
    the Hub metadata of REVISION gives the same header, without a download of
    the weights.
    """
    local = local_checkpoint_dir()
    if local is not None:
        from safetensors import safe_open

        with safe_open(
            os.path.join(local, SAFETENSORS_FILE), framework="pt", device="cpu"
        ) as f:
            return {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=REVISION)
    return {
        name: tuple(info.shape)
        for file_metadata in metadata.files_metadata.values()
        for name, info in file_metadata.tensors.items()
    }


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The text head geometry of the 1.2B checkpoint (14 Q heads, 2 KV heads,
# head_dim 64, hidden size 896, M-RoPE sections [8, 12, 12]) with 2 layers, a
# small vocabulary and a small intermediate size. The vision tower is tiny:
# the model does not load it, but the checkpoint holds its tensors, as the
# real checkpoint does.
TINY_TEXT_CONFIG = {
    "hidden_size": 896,
    "intermediate_size": 1024,
    "num_hidden_layers": 2,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "rope_scaling": {"mrope_section": [8, 12, 12], "rope_type": "default"},
    "tie_word_embeddings": True,
}
TINY_VISION_CONFIG = {
    "depth": 1,
    "embed_dim": 32,
    "num_heads": 2,
    "hidden_size": 896,
    "mlp_ratio": 2,
    "patch_size": 14,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}


def tiny_config():
    """Return a Qwen2-VL HF config whose text decoder and vision tower are tiny."""
    from transformers import Qwen2VLConfig

    config = Qwen2VLConfig(
        text_config=dict(TINY_TEXT_CONFIG),
        vision_config=dict(TINY_VISION_CONFIG),
        tie_word_embeddings=True,
    )
    config.architectures = [ARCHITECTURE]
    return config


def _checkpoint_key(name: str) -> str | None:
    """Map an HF state-dict name to the checkpoint key of the pinned checkpoint.

    transformers 5 names the text tensors ``model.language_model.*`` and the
    vision tensors ``model.visual.*``. The checkpoint uses ``model.*`` and
    ``visual.*``, and holds no ``lm_head.weight`` (tied embeddings).
    """
    if name.startswith("model.language_model."):
        return f"{HF_TEXT_PREFIX}.{name[len('model.language_model.') :]}"
    if name.startswith("model.visual."):
        return f"{HF_VISION_PREFIX}.{name[len('model.visual.') :]}"
    return None


def build_tiny_reference(seed: int = 42):
    """Return a tiny HF ``Qwen2VLForConditionalGeneration`` with random weights.

    The weights are random with nonzero biases and are rounded to BF16, so the
    FP32 model holds the same values as the BF16 checkpoint.
    """
    from transformers import Qwen2VLForConditionalGeneration

    config = tiny_config()
    config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = Qwen2VLForConditionalGeneration(config).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("ln_q.weight"):
                value = 1.0 + 0.1 * torch.randn_like(p)
            elif name.endswith(".bias"):
                value = 0.1 * torch.randn_like(p)
            else:
                value = 0.02 * torch.randn_like(p)
            p.copy_(value.to(torch.bfloat16).float())
    return model


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random checkpoint with the Qwen2-VL key layout and return the path.

    The checkpoint holds the text tensors (``model.*``) and the vision tensors
    (``visual.*``) in BF16, in one ``model.safetensors`` file without an index
    file, as the pinned checkpoint does.
    """
    from safetensors.torch import save_file

    model = build_tiny_reference(seed)
    tensors = {}
    for name, tensor in model.state_dict().items():
        key = _checkpoint_key(name)
        if key is None or key.endswith("rotary_emb.inv_freq"):
            continue
        tensors[key] = tensor.to(torch.bfloat16).contiguous()
    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, SAFETENSORS_FILE))
    # The checkpoint is BF16, as the pinned one is. The config records it, so
    # the model builds its parameters in BF16.
    config = copy.deepcopy(model.config)
    for sub_config in (config, config.text_config, config.vision_config):
        sub_config.dtype = torch.bfloat16
    config.save_pretrained(path)
    return path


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
