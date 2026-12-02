# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Intern-S1 tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference of the text decoder: the HF ``Qwen3ForCausalLM``
  built from the ``text_config`` of the checkpoint, with the
  ``model.language_model.*`` tensors and ``lm_head.weight``. The installed
  transformers has no ``interns1`` model type, and the checkpoint's own
  modeling code is remote code. For text input, the Intern-S1 forward is the
  forward of its Qwen3 text decoder and its ``lm_head``, so the reference
  builds only these parts and loads them with ``strict=True``.
- A tiny random checkpoint with the Intern-S1 key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "internlm/Intern-S1-mini"
# The HF revision that the tests and the README pin.
REVISION = "0f25c8f60f4190a18dd6620c94bdccedbebc208d"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "INTERNS1_CHECKPOINT_DIR"

ARCHITECTURE = "InternS1ForConditionalGeneration"
HF_TEXT_PREFIX = "model.language_model"
HF_LM_HEAD_KEY = "lm_head.weight"

# The files that the reference and the tests read: the configs, the tokenizer
# (remote code with its SentencePiece models) and the safetensors shards.
CHECKPOINT_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.py",
    "*.model",
    "*.jinja",
    "merges.txt",
    "vocab.json",
]

# Keys of the raw text config that the HF Qwen3Config does not take.
_TEXT_DROP_KEYS = (
    "auto_map",
    "architectures",
    "_attn_implementation_autoset",
    "torch_dtype",
    "dtype",
    "rope_scaling",
    "rope_theta",
)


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


def config_dir() -> str:
    """Return a local directory with the configs and the tokenizer of REVISION.

    The directory has no weights unless ``CHECKPOINT_ENV`` points at a full
    snapshot.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    patterns = [p for p in CHECKPOINT_PATTERNS if p != "*.safetensors"]
    return snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=patterns)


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


def weight_map_of(checkpoint_dir: str) -> dict[str, str]:
    """Return the safetensors index weight map of a local checkpoint directory."""
    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def text_keys(weight_map) -> list[str]:
    """Return the checkpoint keys of the text decoder and the lm_head."""
    keys = [
        k
        for k in weight_map
        if k.startswith(f"{HF_TEXT_PREFIX}.") and not k.endswith("rotary_emb.inv_freq")
    ]
    keys.append(HF_LM_HEAD_KEY)
    return keys


# ============================================================================
# HF reference of the text decoder
# ============================================================================


def hf_text_config(config_source, attn_implementation: str = "sdpa"):
    """Return the HF ``Qwen3Config`` of the text decoder.

    Args:
        config_source: A checkpoint directory, or the raw ``config.json`` dict.
        attn_implementation: The HF attention backend.
    """
    from transformers import Qwen3Config

    if isinstance(config_source, (str, os.PathLike)):
        with open(os.path.join(config_source, "config.json")) as f:
            raw = json.load(f)
    else:
        raw = config_source
    raw_text = raw["text_config"]
    if raw_text.get("rope_scaling"):
        raise ValueError(
            "The text config has rope_scaling. The reference supports the default "
            "RoPE only."
        )
    text = {k: v for k, v in raw_text.items() if k not in _TEXT_DROP_KEYS}
    # transformers 5 reads RoPE from rope_parameters.
    text["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": raw_text.get("rope_theta", 1000000.0),
    }
    text["tie_word_embeddings"] = False
    config = Qwen3Config(**text)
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


def load_text_reference(
    checkpoint_dir: str, dtype: torch.dtype, config=None, attn_implementation="sdpa"
):
    """Load the HF text decoder reference with all layers and the lm_head.

    The signature matches the ``model_loader`` argument of
    ``get_cached_reference_goldens``. ``config`` is not used: the reference
    reads the text config of the checkpoint. The loader reads every
    ``model.language_model.*`` tensor and ``lm_head.weight`` with
    ``strict=True``, so a missing or extra tensor fails the load.
    """
    from transformers import Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    checkpoint_dir = os.fspath(checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        checkpoint_dir = resolve_checkpoint_dir()
    text_config = hf_text_config(checkpoint_dir, attn_implementation)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(text_config)

    names = text_keys(weight_map_of(checkpoint_dir))
    tensors = read_tensors(checkpoint_dir, names, dtype)
    state = {}
    for name, tensor in tensors.items():
        if name == HF_LM_HEAD_KEY:
            state["lm_head.weight"] = tensor
        else:
            state["model." + name[len(HF_TEXT_PREFIX) + 1 :]] = tensor
    model.load_state_dict(state, strict=True, assign=True)

    # inv_freq is a non-persistent buffer, so the state dict does not hold it.
    # Build the rotary embedding again on the CPU.
    model.model.rotary_emb = Qwen3RotaryEmbedding(config=text_config)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"Reference tensor {name} is still on the meta device.")
    return model.to(dtype).eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The head geometry of Intern-S1-mini (32 Q heads, 8 KV heads, head_dim 128,
# hidden size 4096) with 2 layers, a small vocabulary and a small intermediate
# size, so that TP 8 gives each rank 4 Q heads and 1 KV head.
TINY_TEXT_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "intermediate_size": 8 * 256,
    "max_position_embeddings": 4096,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 2,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-6,
    "rope_scaling": None,
    "rope_theta": 1000000.0,
    "sliding_window": None,
    "torch_dtype": "bfloat16",
    "use_sliding_window": False,
    "vocab_size": 1024,
}


def tiny_config_json(**text_overrides) -> dict:
    """Return a ``config.json`` dict of Intern-S1 whose text decoder is tiny."""
    return {
        "architectures": [ARCHITECTURE],
        "model_type": "interns1",
        "torch_dtype": "bfloat16",
        "image_seq_length": 256,
        "image_token_id": 152957,
        "downsample_ratio": 0.5,
        "text_config": dict(TINY_TEXT_CONFIG, **text_overrides),
        "vision_config": {"hidden_size": 64, "model_type": "interns1_vision"},
    }


def save_tiny_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random checkpoint with the Intern-S1 key layout and return the path.

    The weights are random, with norm weights near 1. The checkpoint holds the
    text decoder tensors and the separate ``lm_head.weight`` in BF16, plus one
    vision tower tensor that the model must skip.
    """
    from safetensors.torch import save_file
    from transformers import Qwen3ForCausalLM

    config = tiny_config_json(**text_overrides)
    torch.manual_seed(seed)
    reference = Qwen3ForCausalLM(hf_text_config(config)).float()
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    tensors = {}
    for name, tensor in reference.state_dict().items():
        if name == "lm_head.weight":
            key = HF_LM_HEAD_KEY
        elif name.startswith("model."):
            key = f"{HF_TEXT_PREFIX}.{name[len('model.') :]}"
        else:
            continue
        if key.endswith("rotary_emb.inv_freq"):
            continue
        tensors[key] = tensor.to(torch.bfloat16).contiguous()
    tensors["model.vision_tower.embeddings.cls_token"] = torch.ones(
        1, 1, 64, dtype=torch.bfloat16
    )

    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump(
            {"metadata": {}, "weight_map": dict.fromkeys(tensors, "model.safetensors")},
            f,
        )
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
