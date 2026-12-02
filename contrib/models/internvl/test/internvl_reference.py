# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the InternVL tests.

- The pinned checkpoint and its local resolution.
- A tiny random checkpoint with the InternVL key layout, for CPU tests, and
  the HF reference of its text decoder: ``transformers``' ``Qwen2ForCausalLM``
  with the ``language_model.*`` tensors. For a text-only prompt the HF
  ``InternVLForConditionalGeneration`` runs its Qwen2 language model on the
  token embeddings, which is what this reference computes.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "OpenGVLab/InternVL3-1B-hf"
# The HF revision that the tests and the README pin.
REVISION = "014c0583a0d4bedf29fbe2dbff4f865eb998e171"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "INTERNVL_CHECKPOINT_DIR"

ARCHITECTURE = "InternVLForConditionalGeneration"
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"
# The prefixes of the vision tower and projector tensors, which the text model
# does not load.
HF_VISION_PREFIXES = ("vision_tower.", "multi_modal_projector.")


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
    """Return a local directory with the configs, tokenizer and weights of REVISION.

    The vision tower weights are in the same safetensors file as the text
    weights, so the snapshot holds the whole checkpoint (about 2 GB).
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )


def read_config_json() -> dict:
    """Return the ``config.json`` of the pinned checkpoint as a dict."""
    with open(checkpoint_file("config.json")) as f:
        return json.load(f)


def checkpoint_tensor_shapes() -> dict[str, tuple[int, ...]]:
    """Return the name and shape of each tensor of the pinned checkpoint.

    A local snapshot is read from its safetensors headers. Otherwise the
    headers are read from the Hub, without a download of the weights.
    """
    local = local_checkpoint_dir()
    if local is not None:
        from safetensors import safe_open

        shapes = {}
        for name in sorted(os.listdir(local)):
            if not name.endswith(".safetensors"):
                continue
            with safe_open(os.path.join(local, name), framework="pt") as f:
                for key in f.keys():
                    shapes[key] = tuple(f.get_slice(key).get_shape())
        return shapes
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=REVISION)
    shapes = {}
    for file_metadata in metadata.files_metadata.values():
        for name, info in file_metadata.tensors.items():
            shapes[name] = tuple(info.shape)
    return shapes


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The text decoder geometry of InternVL3-1B (hidden size 896, 14 Q heads, 2 KV
# heads, head_dim 64, intermediate size 4864, a separate head, a dynamic RoPE
# scaling of factor 2) with 2 layers and a small vocabulary. TP 2 gives each
# rank 7 Q heads and 1 KV head.
TINY_TEXT_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_act": "silu",
    "hidden_size": 896,
    "intermediate_size": 4864,
    "max_position_embeddings": 4096,
    "num_attention_heads": 14,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "rope_scaling": {"factor": 2.0, "rope_type": "dynamic", "type": "dynamic"},
    "rope_theta": 1000000.0,
    "sliding_window": None,
    "use_sliding_window": False,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 2048,
}

# A small vision config, so that the config parses as an InternVL config. The
# tiny checkpoint has two vision tensors, which the text model must skip.
TINY_VISION_CONFIG = {
    "model_type": "internvl_vision",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_attention_heads": 2,
    "num_hidden_layers": 1,
    "image_size": [28, 28],
    "patch_size": [14, 14],
    "torch_dtype": "bfloat16",
}


def tiny_internvl_config(**text_overrides) -> dict:
    """Return an InternVL ``config.json`` dict whose text decoder is tiny."""
    return {
        "architectures": [ARCHITECTURE],
        "model_type": "internvl",
        "downsample_ratio": 0.5,
        "image_seq_length": 1,
        "image_token_id": 2000,
        "projector_hidden_act": "gelu",
        "text_config": dict(TINY_TEXT_CONFIG, **text_overrides),
        "vision_config": dict(TINY_VISION_CONFIG),
        "vision_feature_layer": -1,
        "vision_feature_select_strategy": "default",
        "torch_dtype": "bfloat16",
    }


def hf_qwen2_config(text_config: dict, attn_implementation: str = "sdpa"):
    """Return the ``transformers`` Qwen2 config of a ``text_config`` dict."""
    from transformers import Qwen2Config

    config = Qwen2Config(
        vocab_size=text_config["vocab_size"],
        hidden_size=text_config["hidden_size"],
        intermediate_size=text_config["intermediate_size"],
        num_hidden_layers=text_config["num_hidden_layers"],
        num_attention_heads=text_config["num_attention_heads"],
        num_key_value_heads=text_config["num_key_value_heads"],
        hidden_act=text_config["hidden_act"],
        max_position_embeddings=text_config["max_position_embeddings"],
        rms_norm_eps=text_config["rms_norm_eps"],
        tie_word_embeddings=text_config["tie_word_embeddings"],
        rope_parameters={
            **text_config["rope_scaling"],
            "rope_theta": text_config["rope_theta"],
        },
        use_sliding_window=False,
        attention_dropout=0.0,
    )
    config._attn_implementation = attn_implementation
    return config


def read_tensors(checkpoint_dir: str, prefix: str, dtype: torch.dtype) -> dict:
    """Read every tensor whose name starts with ``prefix``, in ``dtype``."""
    from safetensors import safe_open

    out = {}
    for name in sorted(os.listdir(checkpoint_dir)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(checkpoint_dir, name), framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    out[key] = f.get_tensor(key).to(dtype)
    if not out:
        raise ValueError(f"{checkpoint_dir} has no tensor with the prefix {prefix!r}.")
    return out


def load_tiny_text_reference(checkpoint_dir: str, dtype: torch.dtype):
    """Load the HF ``Qwen2ForCausalLM`` of a tiny checkpoint's text decoder.

    The loader reads every ``language_model.*`` tensor with ``strict=True``,
    so a missing or extra tensor fails the load.
    """
    from transformers import Qwen2ForCausalLM

    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        text_config = json.load(f)["text_config"]
    model = Qwen2ForCausalLM(hf_qwen2_config(text_config))
    state = {}
    for name, tensor in read_tensors(checkpoint_dir, "language_model.", dtype).items():
        if name == HF_LM_HEAD_KEY:
            state["lm_head.weight"] = tensor
        else:
            state["model." + name[len(HF_TEXT_PREFIX) + 1 :]] = tensor
    model.load_state_dict(state, strict=True)
    return model.to(dtype).eval()


def save_tiny_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random checkpoint with the InternVL key layout and return the path.

    The weights are random, with nonzero biases. The checkpoint holds the
    ``language_model.model.*`` tensors and ``language_model.lm_head.weight``
    in BF16, plus two vision tensors that the text model must skip.
    """
    from safetensors.torch import save_file
    from transformers import Qwen2ForCausalLM

    config = tiny_internvl_config(**text_overrides)
    torch.manual_seed(seed)
    reference = Qwen2ForCausalLM(hf_qwen2_config(config["text_config"])).float()
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith(".bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    tensors = {}
    for name, tensor in reference.state_dict().items():
        if name.endswith("rotary_emb.inv_freq"):
            continue
        if name == "lm_head.weight":
            key = HF_LM_HEAD_KEY
        else:
            key = f"{HF_TEXT_PREFIX}.{name[len('model.') :]}"
        tensors[key] = tensor.to(torch.bfloat16).clone().contiguous()
    tensors["vision_tower.embeddings.cls_token"] = torch.ones(
        1, 1, 32, dtype=torch.bfloat16
    )
    tensors["multi_modal_projector.linear_1.weight"] = torch.ones(
        8, 8, dtype=torch.bfloat16
    )

    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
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
