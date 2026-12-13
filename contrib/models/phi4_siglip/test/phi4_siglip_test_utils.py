# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Phi-4-reasoning-vision text decoder tests.

- The pinned checkpoint, its ``config.json`` and its local resolution.
- The HuggingFace reference of the text decoder: the transformers
  ``Phi3ForCausalLM`` with a ``Phi3Config`` built from the checkpoint fields.
  The reference uses neither this folder's code nor the checkpoint's remote
  code, and it reads only the text keys of the checkpoint.
- A tiny random checkpoint with the key layout of the real one, for CPU tests.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "microsoft/Phi-4-reasoning-vision-15B"
# The HF revision that the tests and the README pin.
REVISION = "c3e4fac79ddace21976ced56fbf1564b8bd8c89f"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "PHI4_SIGLIP_CHECKPOINT_PATH"

ARCHITECTURE = "Phi4ForCausalLMV"
# The files that the tests read: the configs, the tokenizer and the
# safetensors shards. The remote code files are not downloaded.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors", "merges.txt", "vocab.json"]

# Checkpoint key prefixes. The text decoder sits under "model." next to the
# vision tower and the projector, and the LM head is "lm_head.weight".
TEXT_PREFIX = "model"
VISION_PREFIXES = ("model.vision_tower.", "model.mm_projector.")

# config.json of MODEL_ID at REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["Phi4ForCausalLMV"],
    "auto_map": {
        "AutoConfig": "modeling_phi4_visionr.Phi4VisionR",
        "AutoModelForCausalLM": "modeling_phi4_visionr.Phi4ForCausalLMV",
        "AutoProcessor": "processing_phi4_visionr.Phi4VisionRProcessor",
    },
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 100257,
    "dtype": "bfloat16",
    "embd_pdrop": 0.0,
    "eos_token_id": 100265,
    "freeze_mm_mlp_adapter": False,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "image_aspect_ratio": "square",
    "initializer_range": 0.02,
    "intermediate_size": 17920,
    "max_num_patches": 3600,
    "max_position_embeddings": 32768,
    "min_num_patches": 256,
    "mm_hidden_size": 1152,
    "mm_projector_lr": None,
    "mm_projector_type": "mlp2x_gelu",
    "mm_vision_tower": "google/siglip2-so400m-patch16-naflex",
    "model_type": "phi4-siglip",
    "num_attention_heads": 40,
    "num_hidden_layers": 40,
    "num_key_value_heads": 10,
    "original_max_position_embeddings": 32768,
    "pad_token_id": 100349,
    "partial_rotary_factor": 1.0,
    "resid_pdrop": 0.0,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "rope_theta": 500000,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "tokenizer_model_max_length": 16384,
    "tokenizer_padding_side": "right",
    "transformers_version": "4.56.1",
    "tune_mm_mlp_adapter": False,
    "unfreeze_vision_tower": True,
    "use_cache": True,
    "use_mm_proj": True,
    "use_s2": False,
    "vocab_size": 100352,
    "vision_config": {
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "model_type": "siglip2_vision_model",
        "num_attention_heads": 16,
        "num_hidden_layers": 27,
    },
}

# The text fields of config.json that the HF reference config takes.
_PHI3_KEYS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "hidden_act",
    "max_position_embeddings",
    "original_max_position_embeddings",
    "rms_norm_eps",
    "rope_theta",
    "rope_scaling",
    "partial_rotary_factor",
    "sliding_window",
    "tie_word_embeddings",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
)

# The tiny checkpoint keeps head_dim 128, the fused QKV and gate/up keys, the
# untied LM head and the vision keys next to the text keys. At TP 2 each rank
# has 4 Q heads and 2 KV heads, so decode uses the per-head block table, as
# the real model does with 5 KV heads on each rank. The vocabulary divides by
# the TP degree, as 100352 does.
TINY_OVERRIDES = {
    "hidden_size": 1024,
    "intermediate_size": 4096,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "original_max_position_embeddings": 4096,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 3,
}
TINY_TP = 2


# =============================================================================
# Checkpoints
# =============================================================================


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
    """Return a local directory with the configs, tokenizer and weights of REVISION."""
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def write_config(directory: str, config: dict) -> str:
    """Write ``config`` as ``config.json`` into ``directory`` and return it."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return directory


def weight_map_of(checkpoint_dir: str) -> dict[str, str]:
    """Return the safetensors index weight map of a local checkpoint directory."""
    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def text_keys(weight_map) -> list[str]:
    """Return the checkpoint keys of the text decoder and the LM head."""
    return [k for k in weight_map if not k.startswith(VISION_PREFIXES)]


# =============================================================================
# HF reference of the text decoder
# =============================================================================


def hf_text_config(checkpoint_dir: str, attn_implementation: str = "eager"):
    """Return a transformers ``Phi3Config`` with the text fields of ``config.json``."""
    from transformers import Phi3Config

    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        raw = json.load(f)
    kwargs = {k: raw[k] for k in _PHI3_KEYS if k in raw}
    kwargs.update(resid_pdrop=0.0, embd_pdrop=0.0, attention_dropout=0.0)
    config = Phi3Config(**kwargs)
    config._attn_implementation = attn_implementation
    return config


def read_tensors(checkpoint_dir: str, names: list[str], dtype: torch.dtype) -> dict:
    """Read the named tensors from the safetensors shards of a checkpoint."""
    from safetensors import safe_open

    weight_map = weight_map_of(checkpoint_dir)
    by_file: dict[str, list[str]] = {}
    for name in names:
        by_file.setdefault(weight_map[name], []).append(name)
    out = {}
    for shard, shard_names in by_file.items():
        with safe_open(
            os.path.join(checkpoint_dir, shard), framework="pt", device="cpu"
        ) as f:
            for name in shard_names:
                out[name] = f.get_tensor(name).to(dtype)
    return out


def load_hf_text_reference(checkpoint_dir, dtype: torch.dtype, config=None):
    """Load the HF ``Phi3ForCausalLM`` reference of the text decoder.

    The signature matches the ``model_loader`` argument of
    ``get_cached_reference_goldens``. ``config`` is not used: the reference
    builds a ``Phi3Config`` from the text fields of ``config.json``. The loader
    reads every text tensor of the checkpoint with ``strict=True``, so a
    missing or an extra text tensor fails the load. The vision tower and the
    projector are not read.
    """
    from transformers import Phi3ForCausalLM
    from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding

    checkpoint_dir = os.fspath(checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        checkpoint_dir = resolve_checkpoint_dir()
    text_config = hf_text_config(checkpoint_dir)
    with torch.device("meta"):
        model = Phi3ForCausalLM(text_config)
    names = text_keys(weight_map_of(checkpoint_dir))
    state = read_tensors(checkpoint_dir, names, dtype)
    model.load_state_dict(state, strict=True, assign=True)
    # inv_freq is a non-persistent buffer, so the state dict does not hold it.
    # Build the rotary embedding again on the CPU.
    model.model.rotary_emb = Phi3RotaryEmbedding(config=text_config)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"Reference tensor {name} is still on the meta device.")
    return model.to(dtype).eval()


# =============================================================================
# Tiny random checkpoint
# =============================================================================


def tiny_config(**overrides) -> dict:
    """Return the ``config.json`` dict of the tiny checkpoint."""
    config = json.loads(json.dumps(PINNED_CONFIG))
    config.update(TINY_OVERRIDES)
    config.update(overrides)
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny checkpoint in BF16 into ``directory``.

    The text tensors have the key names of the real checkpoint. The checkpoint
    also holds two vision tensors, which the model must not read. The RMSNorm
    weights are random around 1, so that a missing or a wrong norm weight shows
    up in the outputs. The other weights have a larger scale than the HF init,
    which gives logits with clear margins.
    """
    from safetensors.torch import save_file

    config = tiny_config(**overrides)
    write_config(directory, config)
    torch.manual_seed(seed)
    with torch.device("cpu"):
        from transformers import Phi3ForCausalLM

        model = Phi3ForCausalLM(hf_text_config(directory))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            else:
                param.normal_(0.0, 0.05)
    tensors = {
        k: v.to(torch.bfloat16).contiguous()
        for k, v in model.state_dict().items()
        if not k.endswith("rotary_emb.inv_freq")
    }
    tensors["model.vision_tower.vision_tower.vision_model.post_layernorm.weight"] = (
        torch.ones(8, dtype=torch.bfloat16)
    )
    tensors["model.mm_projector.0.weight"] = torch.ones(8, 8, dtype=torch.bfloat16)
    save_file(tensors, os.path.join(directory, "model.safetensors"))
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
        json.dump(
            {"metadata": {}, "weight_map": dict.fromkeys(tensors, "model.safetensors")},
            f,
        )
    return directory
