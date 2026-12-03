# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Cosmos3 tests.

- The pinned checkpoint and its local resolution.
- The HF reference for text prompts: the ``Cosmos3OmniForConditionalGeneration``
  class built into transformers, which loads the checkpoint in its own layout.
- A tiny random checkpoint with the Cosmos3 ``config.json`` and directory
  layout, for the CPU tests.
- The per-layer attention metadata that the model runner gives the model.

The checkpoint layout
---------------------
The checkpoint keeps the text decoder and the generation tower in
``transformer/`` and the vision tower in ``vision_encoder/``, with no key
prefix and the attention names ``to_q``, ``to_k``, ``to_v``, ``to_out``,
``norm_q`` and ``norm_k``. The ``model.safetensors.index.json`` at the top maps
every key to its file in the two directories. transformers renames the keys to
its Qwen3-VL module names and skips the generation tower.
"""

from __future__ import annotations

import json
import os
import shutil

import torch

MODEL_ID = "nvidia/Cosmos3-Nano"
# The HF revision that the tests and the README pin.
REVISION = "45666784803b3a7ad577e0def405f9afcc3bddb2"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "COSMOS3_CHECKPOINT_DIR"

ARCHITECTURE = "Cosmos3ForConditionalGeneration"

TEXT_SUBFOLDER = "transformer"
VISION_SUBFOLDER = "vision_encoder"
TEXT_INDEX = f"{TEXT_SUBFOLDER}/diffusion_pytorch_model.safetensors.index.json"
ROOT_INDEX = "model.safetensors.index.json"

# The files that the engine and the reference read: the configs, the
# tokenizer and the safetensors of the text decoder and the vision tower. The
# VAE and the sound tokenizer weights are not needed.
CHECKPOINT_PATTERNS = [
    "*.json",
    "merges.txt",
    f"{TEXT_SUBFOLDER}/*.safetensors",
    f"{VISION_SUBFOLDER}/*.safetensors",
]

TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
]

# transformers module names of the Qwen3-VL text attention, and the checkpoint
# names of the same tensors.
ATTENTION_RENAMES = {
    ".self_attn.q_proj.": ".self_attn.to_q.",
    ".self_attn.k_proj.": ".self_attn.to_k.",
    ".self_attn.v_proj.": ".self_attn.to_v.",
    ".self_attn.o_proj.": ".self_attn.to_out.",
    ".self_attn.q_norm.": ".self_attn.norm_q.",
    ".self_attn.k_norm.": ".self_attn.norm_k.",
}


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


def read_weight_map(index: str = TEXT_INDEX) -> dict[str, str]:
    """Return a safetensors index weight map of the pinned checkpoint."""
    with open(checkpoint_file(index)) as f:
        return json.load(f)["weight_map"]


def _safetensors_files(directory: str) -> list[str]:
    return [
        os.path.join(directory, name)
        for name in sorted(os.listdir(directory))
        if name.endswith(".safetensors")
    ]


def tensor_names(directory: str) -> set[str]:
    """Return the tensor names in the safetensors files of a directory."""
    from safetensors import safe_open

    names: set[str] = set()
    for path in _safetensors_files(directory):
        with safe_open(path, framework="pt", device="cpu") as f:
            names.update(f.keys())
    return names


def read_tensors(directory: str, names: list[str]) -> dict[str, torch.Tensor]:
    """Read the named tensors from the safetensors files of a directory."""
    from safetensors import safe_open

    out = {}
    for path in _safetensors_files(directory):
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


def load_hf_reference(checkpoint_dir: str, dtype: torch.dtype):
    """Load a Cosmos3 checkpoint with transformers' own class.

    ``Cosmos3OmniForConditionalGeneration`` reads the top-level safetensors
    index, renames the keys of ``transformer/`` and ``vision_encoder/`` to its
    module names, and skips the generation tower. The load fails if a tensor of
    the model is missing.
    """
    from transformers import Cosmos3OmniForConditionalGeneration

    model, info = Cosmos3OmniForConditionalGeneration.from_pretrained(
        checkpoint_dir,
        dtype=dtype,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if info["missing_keys"]:
        raise RuntimeError(
            f"The reference has no checkpoint tensor for {sorted(info['missing_keys'])[:4]}."
        )
    if info.get("mismatched_keys"):
        raise RuntimeError(
            f"The reference has tensors of another shape: {info['mismatched_keys'][:4]}."
        )
    return model.to(dtype).eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The head geometry of Cosmos3-Nano (32 Q heads, 8 KV heads, head_dim 128, the
# M-RoPE sections [24, 20, 20]), with 2 layers and a small hidden size, MLP
# and vocabulary. TP 8 gives each rank 4 Q heads and 1 KV head, as with the
# full checkpoint.
TINY_TEXT_CONFIG = {
    "model_type": "qwen3_vl_text",
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 2,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 1024,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "rope_scaling": {
        "mrope_interleaved": True,
        "mrope_section": [24, 20, 20],
        "rope_type": "default",
    },
    "rope_theta": 5000000,
    "dtype": "bfloat16",
    "bos_token_id": 151643,
    "eos_token_id": 151645,
}

# A small Qwen3-VL vision config, so that the config and the checkpoint have
# the layout of the full one. The text model must skip these tensors.
TINY_VISION_CONFIG = {
    "model_type": "qwen3_vl",
    "depth": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 2,
    "out_hidden_size": TINY_TEXT_CONFIG["hidden_size"],
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "in_channels": 3,
    "num_position_embeddings": 16,
    "deepstack_visual_indexes": [0],
    "hidden_act": "gelu_pytorch_tanh",
}


def tiny_config_dict(**text_overrides) -> dict:
    """Return a ``config.json`` dict in the Cosmos3 layout with a tiny decoder."""
    text_config = dict(TINY_TEXT_CONFIG)
    text_config.update(text_overrides)
    if "hidden_size" in text_overrides:
        vision_out = text_overrides["hidden_size"]
    else:
        vision_out = TINY_TEXT_CONFIG["hidden_size"]
    vision_config = dict(TINY_VISION_CONFIG, out_hidden_size=vision_out)
    return {
        "allow_patterns_overrides": ["*/*.safetensors"],
        "architectures": [ARCHITECTURE],
        "model_type": "cosmos3_omni",
        "image_token_id": 151655,
        "video_token_id": 151656,
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "tie_word_embeddings": False,
        # The full config also holds the training settings of the whole
        # model under "model"; the text model does not read them.
        "model": {"_target": "omni_mot_model", "config": {"vision_gen": True}},
        "text_config": text_config,
        "vision_config": vision_config,
    }


def _checkpoint_key(name: str) -> tuple[str, str]:
    """Return the checkpoint directory and key of a transformers state-dict name."""
    if name.startswith("model.language_model."):
        key = name[len("model.language_model.") :]
        for ours, theirs in ATTENTION_RENAMES.items():
            key = key.replace(ours, theirs)
        return TEXT_SUBFOLDER, key
    if name.startswith("model.visual."):
        return VISION_SUBFOLDER, name[len("model.visual.") :]
    if name == "lm_head.weight":
        return TEXT_SUBFOLDER, name
    raise KeyError(f"No checkpoint directory for {name}.")


def _generation_tensors(config: dict, num_layers: int) -> dict[str, torch.Tensor]:
    """Return random tensors with the key names of the generation tower."""
    hidden = config["hidden_size"]
    inter = config["intermediate_size"]
    q = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    head_dim = config["head_dim"]

    def rand(*shape):
        return (0.02 * torch.randn(*shape)).to(torch.bfloat16)

    out = {}
    for layer in range(num_layers):
        p = f"layers.{layer}"
        out[f"{p}.input_layernorm_moe_gen.weight"] = rand(hidden)
        out[f"{p}.post_attention_layernorm_moe_gen.weight"] = rand(hidden)
        out[f"{p}.mlp_moe_gen.gate_proj.weight"] = rand(inter, hidden)
        out[f"{p}.mlp_moe_gen.up_proj.weight"] = rand(inter, hidden)
        out[f"{p}.mlp_moe_gen.down_proj.weight"] = rand(hidden, inter)
        out[f"{p}.self_attn.add_q_proj.weight"] = rand(q, hidden)
        out[f"{p}.self_attn.add_k_proj.weight"] = rand(kv, hidden)
        out[f"{p}.self_attn.add_v_proj.weight"] = rand(kv, hidden)
        out[f"{p}.self_attn.to_add_out.weight"] = rand(hidden, q)
        out[f"{p}.self_attn.norm_added_q.weight"] = rand(head_dim)
        out[f"{p}.self_attn.norm_added_k.weight"] = rand(head_dim)
    out["norm_moe_gen.weight"] = rand(hidden)
    out["proj_in.weight"] = rand(hidden, 16)
    out["proj_in.bias"] = rand(hidden)
    out["proj_out.weight"] = rand(16, hidden)
    out["proj_out.bias"] = rand(16)
    out["time_embedder.linear_1.weight"] = rand(hidden, 16)
    out["time_embedder.linear_1.bias"] = rand(hidden)
    out["audio_proj_in.weight"] = rand(hidden, 8)
    out["audio_proj_in.bias"] = rand(hidden)
    out["action_proj_in.fc.weight"] = rand(hidden, 8)
    out["action_proj_in.bias.weight"] = rand(hidden)
    out["audio_modality_embed"] = rand(hidden)
    out["action_modality_embed"] = rand(hidden)
    return out


def save_tiny_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random BF16 checkpoint in the Cosmos3 layout and return its path.

    The text and vision tensors come from a random
    ``Cosmos3OmniForConditionalGeneration`` (norm weights near 1, other
    weights with a standard deviation of 0.02), under the checkpoint keys:
    ``transformer/`` holds the text decoder, the LM head and random tensors
    with the key names of the generation tower, and ``vision_encoder/`` holds
    the vision tower. The top-level ``model.safetensors.index.json`` maps each
    key to its file, as in the full checkpoint.
    """
    from safetensors.torch import save_file
    from transformers import AutoConfig, Cosmos3OmniForConditionalGeneration

    config_dict = tiny_config_dict(**text_overrides)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    torch.manual_seed(seed)
    config = AutoConfig.from_pretrained(path)
    model = Cosmos3OmniForConditionalGeneration(config).float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("norm1.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))

    files = {TEXT_SUBFOLDER: {}, VISION_SUBFOLDER: {}}
    for name, tensor in model.state_dict().items():
        directory, key = _checkpoint_key(name)
        files[directory][key] = tensor.to(torch.bfloat16).contiguous()
    files[TEXT_SUBFOLDER].update(
        _generation_tensors(
            config_dict["text_config"], config_dict["text_config"]["num_hidden_layers"]
        )
    )

    file_names = {
        TEXT_SUBFOLDER: "diffusion_pytorch_model.safetensors",
        VISION_SUBFOLDER: "model.safetensors",
    }
    weight_map = {}
    total_size = 0
    for directory, tensors in files.items():
        os.makedirs(os.path.join(path, directory), exist_ok=True)
        relative = f"{directory}/{file_names[directory]}"
        save_file(tensors, os.path.join(path, relative), metadata={"format": "pt"})
        for key, tensor in tensors.items():
            weight_map[key] = relative
            total_size += tensor.numel() * tensor.element_size()
    with open(os.path.join(path, ROOT_INDEX), "w") as f:
        json.dump(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map},
            f,
            indent=2,
        )
    with open(os.path.join(path, TEXT_SUBFOLDER, "config.json"), "w") as f:
        json.dump(config_dict["text_config"], f, indent=2)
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
