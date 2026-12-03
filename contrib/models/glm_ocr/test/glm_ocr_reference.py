# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the GLM-OCR tests.

- The pinned checkpoint, its ``config.json`` and its local resolution.
- A tiny random checkpoint with the GLM-OCR key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import copy
import os

import torch

MODEL_ID = "zai-org/GLM-OCR"
# The HF revision that the tests and the README pin.
REVISION = "2e85a62840ccac27daa451df36c736c4636b8628"
# A local snapshot of REVISION. When it is unset, the integration test
# downloads REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "GLM_OCR_CHECKPOINT_DIR"

ARCHITECTURE = "GlmOcrForConditionalGeneration"
HF_TEXT_PREFIX = "model.language_model"
HF_VISION_PREFIX = "model.visual"
HF_LM_HEAD_KEY = "lm_head.weight"

# The checkpoint keys of the multi-token prediction layer, relative to
# ``model.language_model.layers.<num_hidden_layers>``. The pinned checkpoint
# stores this layer after the 16 decoder layers. HF does not load it.
MTP_KEYS = (
    "eh_proj.weight",
    "embed_tokens.weight",
    "enorm.weight",
    "hnorm.weight",
    "input_layernorm.weight",
    "mlp.down_proj.weight",
    "mlp.gate_up_proj.weight",
    "post_attention_layernorm.weight",
    "post_mlp_layernorm.weight",
    "post_self_attn_layernorm.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
    "shared_head.head.weight",
    "shared_head.norm.weight",
)

# ``config.json`` of the pinned revision. A revision does not change, so the
# CPU tests read this copy and need no download.
PINNED_CONFIG = {
    "architectures": ["GlmOcrForConditionalGeneration"],
    "image_end_token_id": 59257,
    "image_start_token_id": 59256,
    "image_token_id": 59280,
    "model_type": "glm_ocr",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "dtype": "bfloat16",
        "eos_token_id": [59246, 59253],
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 1536,
        "initializer_range": 0.02,
        "intermediate_size": 4608,
        "max_position_embeddings": 131072,
        "model_type": "glm_ocr_text",
        "num_attention_heads": 16,
        "num_hidden_layers": 16,
        "num_key_value_heads": 8,
        "num_nextn_predict_layers": 1,
        "pad_token_id": 59246,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {
            "mrope_section": [16, 24, 24],
            "partial_rotary_factor": 1.0,
            "rope_theta": 10000,
            "rope_type": "default",
        },
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": 59392,
    },
    "tie_word_embeddings": False,
    "transformers_version": "5.17.0",
    "video_end_token_id": 59259,
    "video_start_token_id": 59258,
    "video_token_id": 59281,
    "vision_config": {
        "attention_bias": True,
        "attention_dropout": 0.0,
        "depth": 24,
        "hidden_act": "silu",
        "hidden_dropout_prob": 0.0,
        "hidden_size": 1024,
        "image_size": 336,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4096,
        "model_type": "glm_ocr_vision",
        "num_heads": 16,
        "out_hidden_size": 1536,
        "patch_size": 14,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"},
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
}


def pinned_config_dict() -> dict:
    """Return a copy of ``config.json`` of the pinned revision."""
    return copy.deepcopy(PINNED_CONFIG)


def hf_config(config_dict: dict):
    """Return the HF ``GlmOcrConfig`` of a ``config.json`` dict."""
    from transformers import GlmOcrConfig

    kwargs = {
        k: v
        for k, v in copy.deepcopy(config_dict).items()
        if k not in ("model_type", "transformers_version")
    }
    return GlmOcrConfig(**kwargs)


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


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the files of the pinned revision.

    The vLLM Neuron weight loader reads the safetensors file of a Hub id from
    the Hub's default branch, so the tests serve a local snapshot of the
    pinned revision instead of the Hub id.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The head geometry of GLM-OCR (16 Q heads, 8 KV heads, head_dim 128 and the
# M-RoPE sections [16, 24, 24]), so TP 8 gives each rank 2 Q heads and 1 KV
# head, as on the device. 2 layers, a 1024-token vocabulary, and a small
# hidden size, intermediate size and vision encoder.
TINY_TEXT_CONFIG = {
    "attention_bias": False,
    "dtype": "bfloat16",
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 512,
    "intermediate_size": 8 * 144,
    "max_position_embeddings": 4096,
    "num_attention_heads": 16,
    "num_hidden_layers": 2,
    "num_key_value_heads": 8,
    "num_nextn_predict_layers": 1,
    "pad_token_id": 0,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {
        "mrope_section": [16, 24, 24],
        "partial_rotary_factor": 1.0,
        "rope_theta": 10000,
        "rope_type": "default",
    },
    "vocab_size": 1024,
}
TINY_VISION_CONFIG = {
    "attention_bias": True,
    "depth": 1,
    "hidden_act": "silu",
    "hidden_size": 64,
    "in_channels": 3,
    "intermediate_size": 128,
    "num_heads": 2,
    "out_hidden_size": 512,
    "patch_size": 14,
    "rms_norm_eps": 1e-05,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}


def tiny_config_dict(**text_overrides) -> dict:
    """Return the ``config.json`` dict of the tiny checkpoint."""
    config = pinned_config_dict()
    config["text_config"] = dict(TINY_TEXT_CONFIG, **text_overrides)
    config["vision_config"] = dict(TINY_VISION_CONFIG)
    return config


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random checkpoint with the GLM-OCR key layout and return the path.

    The checkpoint holds every tensor of the HF ``GlmOcrForConditionalGeneration``
    (text decoder, vision encoder and lm_head) in BF16, plus the tensors of a
    multi-token prediction layer after the last decoder layer, as the pinned
    checkpoint does. The model must load the text tensors and skip the rest.
    """
    from safetensors.torch import save_file
    from transformers import GlmOcrForConditionalGeneration

    config = hf_config(tiny_config_dict())
    torch.manual_seed(seed)
    model = GlmOcrForConditionalGeneration(config).float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith(".bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.05 * torch.randn_like(p))
    tensors = {
        name: tensor.to(torch.bfloat16).contiguous()
        for name, tensor in model.state_dict().items()
    }
    mtp_layer = config.text_config.num_hidden_layers
    for key in MTP_KEYS:
        tensors[f"{HF_TEXT_PREFIX}.layers.{mtp_layer}.{key}"] = torch.ones(
            8, dtype=torch.bfloat16
        )

    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    config.save_pretrained(path)
    return path


def read_tensors(checkpoint_dir: str) -> dict[str, torch.Tensor]:
    """Read every tensor of the ``model.safetensors`` file of a checkpoint."""
    from safetensors.torch import load_file

    return load_file(os.path.join(checkpoint_dir, "model.safetensors"))


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the HF ``GlmOcrForConditionalGeneration`` of a tiny checkpoint in ``dtype``.

    Every tensor of the checkpoint except the multi-token prediction layer
    loads with ``strict=True``, as HF does for the pinned checkpoint.
    """
    from transformers import AutoConfig, GlmOcrForConditionalGeneration

    config = AutoConfig.from_pretrained(checkpoint_dir)
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    model = GlmOcrForConditionalGeneration(config)
    mtp_prefix = f"{HF_TEXT_PREFIX}.layers.{config.text_config.num_hidden_layers}."
    state = {
        name: tensor
        for name, tensor in read_tensors(checkpoint_dir).items()
        if not name.startswith(mtp_prefix)
    }
    model.load_state_dict(state, strict=True)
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
