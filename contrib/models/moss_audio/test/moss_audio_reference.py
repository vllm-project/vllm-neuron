# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the MOSS-Audio tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference of the text decoder: the HF ``Qwen3ForCausalLM``
  built from the ``language_config`` of the checkpoint (``model_type``
  ``qwen3``), with the ``language_model.*`` tensors and the separate top-level
  ``lm_head.weight``. The checkpoint ships remote code for its config and its
  processor, but not for the model, and transformers has no MOSS-Audio
  class. For a text prompt, the MOSS-Audio forward is the forward of its Qwen3
  text decoder and its ``lm_head`` (the DeepStack levels are zero), so the
  reference builds only these parts.
- A tiny random checkpoint with the MOSS-Audio key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os
import shutil

import torch

MODEL_ID = "OpenMOSS-Team/MOSS-Audio-4B-Instruct"
# The HF revision that the tests and the README pin.
REVISION = "3d06de33e750be89cf13630274d90fcee81d128f"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "MOSS_AUDIO_CHECKPOINT_PATH"

ARCHITECTURE = "MossAudioModel"
HF_TEXT_PREFIX = "language_model"
HF_LM_HEAD_KEY = "lm_head.weight"
INDEX_FILE = "model.safetensors.index.json"
# The remote-code config class of the checkpoint (``auto_map`` ``AutoConfig``).
CONFIG_CODE_FILE = "configuration_moss_audio.py"

# The files that the reference and the tests read: the configs and their
# remote code, the tokenizer and the safetensors files.
CHECKPOINT_PATTERNS = [
    "*.json",
    "*.safetensors",
    CONFIG_CODE_FILE,
    "merges.txt",
    "vocab.json",
]

# Keys of the language_config that the HF Qwen3Config does not take, or that
# the reference sets itself (RoPE, dtype and the tied head).
_TEXT_DROP_KEYS = (
    "architectures",
    "torch_dtype",
    "dtype",
    "rope_scaling",
    "rope_theta",
    "tie_word_embeddings",
    "transformers_version",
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


def load_vllm_hf_config(path: str):
    """Return the HF config of a checkpoint directory as vLLM loads it.

    The checkpoint's ``auto_map`` names its own config class
    (``configuration_moss_audio.MossAudioConfig``), so vLLM loads it with
    ``trust_remote_code=True``.
    """
    from vllm.transformers_utils.config import get_config

    return get_config(path, trust_remote_code=True)


def weight_map_of(checkpoint_dir: str) -> dict[str, str]:
    """Return ``{tensor name: file name}`` of a local checkpoint directory."""
    with open(os.path.join(checkpoint_dir, INDEX_FILE)) as f:
        return json.load(f)["weight_map"]


def read_tensor_names() -> list[str]:
    """Return the tensor names of the pinned checkpoint, from its index file."""
    with open(checkpoint_file(INDEX_FILE)) as f:
        return sorted(json.load(f)["weight_map"])


def text_keys(names) -> list[str]:
    """Return the checkpoint keys of the text decoder (``language_model.*``)."""
    return sorted(
        k
        for k in names
        if k.startswith(f"{HF_TEXT_PREFIX}.") and not k.endswith("rotary_emb.inv_freq")
    )


# ============================================================================
# HF reference of the text decoder
# ============================================================================


def hf_text_config(config_source, attn_implementation: str = "sdpa"):
    """Return the HF ``Qwen3Config`` of the text decoder.

    Args:
        config_source: A checkpoint directory, or the raw top-level
            ``config.json`` dict. The decoder fields come from its
            ``language_config``, and ``tie_word_embeddings`` from the top
            level.
        attn_implementation: The HF attention backend.
    """
    from transformers import Qwen3Config

    if isinstance(config_source, (str, os.PathLike)):
        with open(os.path.join(config_source, "config.json")) as f:
            raw = json.load(f)
    else:
        raw = config_source
    text_raw = raw["language_config"]
    if text_raw.get("rope_scaling"):
        raise ValueError(
            "The language_config has rope_scaling. The reference supports the "
            "default RoPE only."
        )
    text = {k: v for k, v in text_raw.items() if k not in _TEXT_DROP_KEYS}
    # transformers 5 reads RoPE from rope_parameters.
    text["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": text_raw.get("rope_theta", 1000000.0),
    }
    text["tie_word_embeddings"] = bool(raw.get("tie_word_embeddings", False))
    config = Qwen3Config(**text)
    config.dtype = torch.bfloat16
    config._attn_implementation = attn_implementation
    return config


def read_tensors(checkpoint_dir: str, names: list[str], dtype: torch.dtype) -> dict:
    """Read the named tensors from the safetensors files of a checkpoint."""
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
    reads the config of the checkpoint. The loader reads every
    ``language_model.*`` tensor and fails on a missing or extra one. Without
    ``tie_word_embeddings`` (the MOSS-Audio-4B-Instruct config) it reads
    ``lm_head.weight``; with it, the ``lm_head`` is the embedding, as in
    HuggingFace transformers.
    """
    from transformers import Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    checkpoint_dir = os.fspath(checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        checkpoint_dir = resolve_checkpoint_dir()
    text_config = hf_text_config(checkpoint_dir, attn_implementation)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(text_config)

    tied = bool(text_config.tie_word_embeddings)
    names = text_keys(weight_map_of(checkpoint_dir))
    if not tied:
        names.append(HF_LM_HEAD_KEY)
    tensors = read_tensors(checkpoint_dir, names, dtype)
    state = {}
    for name, tensor in tensors.items():
        if name == HF_LM_HEAD_KEY:
            state["lm_head.weight"] = tensor
        else:
            state["model." + name[len(HF_TEXT_PREFIX) + 1 :]] = tensor
    result = model.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in result.missing_keys if not (tied and k == "lm_head.weight")]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"The reference load has missing keys {missing[:4]} and unexpected "
            f"keys {result.unexpected_keys[:4]}."
        )
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight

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

# A tiny MOSS-Audio config.json: a 2-layer text decoder with head_dim 128, a
# small hidden size, MLP and vocabulary, and the audio_config of the 4B
# checkpoint, which the model does not read. ``tiny_config_json`` sets the
# head counts.
_TINY_TEXT_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 512,
    "initializer_range": 0.02,
    "intermediate_size": 1024,
    "max_position_embeddings": 4096,
    "max_window_layers": 2,
    "model_type": "qwen3",
    "num_hidden_layers": 2,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "sliding_window": None,
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 1024,
}

_TINY_AUDIO_CONFIG = {
    "activation_function": "gelu",
    "d_model": 1280,
    "deepstack_encoder_layer_indexes": [8, 16, 24],
    "downsample_hidden_size": 480,
    "downsample_rate": 8,
    "encoder_attention_heads": 20,
    "encoder_ffn_dim": 5120,
    "encoder_layers": 32,
    "layer_norm_eps": 1e-05,
    "max_source_positions": 1500,
    "num_mel_bins": 128,
    "output_dim": 1280,
}

# Audio tensors of the checkpoint layout, which the model must skip.
_TINY_AUDIO_TENSORS = {
    "audio_encoder.conv1.weight": (4, 4, 3),
    "audio_adapter.gate_proj.weight": (16, 1280),
    "deepstack_audio_merger_list.0.down_proj.weight": (512, 16),
}


def tiny_config_json(num_attention_heads: int, num_key_value_heads: int) -> dict:
    """Return a nested MOSS-Audio ``config.json`` dict with a tiny decoder.

    Args:
        num_attention_heads: Q heads of the tiny decoder.
        num_key_value_heads: KV heads of the tiny decoder.
    """
    text = dict(
        _TINY_TEXT_CONFIG,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
    )
    return {
        "adapter_hidden_size": 16,
        "architectures": [ARCHITECTURE],
        "audio_config": dict(_TINY_AUDIO_CONFIG),
        "auto_map": {"AutoConfig": "configuration_moss_audio.MossAudioConfig"},
        "bos_token_id": 151643,
        "deepstack_num_inject_layers": 2,
        "dtype": "bfloat16",
        "eos_token_id": 151645,
        "ignore_index": -100,
        "language_config": text,
        "model_type": "moss_audio",
        "num_hidden_layers": text["num_hidden_layers"],
        "tie_word_embeddings": False,
        "vocab_size": text["vocab_size"],
    }


def save_tiny_checkpoint(
    path: str, num_attention_heads: int, num_key_value_heads: int, seed: int = 42
) -> str:
    """Save a tiny random checkpoint with the MOSS-Audio key layout.

    The weights are random, with norm weights near 1. The checkpoint has two
    safetensors files and an index, as the 4B checkpoint has three. It holds
    the ``language_model.*`` decoder tensors in BF16, a top-level
    ``lm_head.weight`` that is NOT equal to the embedding (so a model that ties
    the head to the embedding fails the logit check), and audio tensors that
    the model must skip. It also holds the remote-code config file of the
    pinned revision, which vLLM loads with ``trust_remote_code=True``.

    Returns:
        ``path``.
    """
    from safetensors.torch import save_file
    from transformers import Qwen3ForCausalLM

    config = tiny_config_json(num_attention_heads, num_key_value_heads)
    torch.manual_seed(seed)
    text_config = hf_text_config(config)
    reference = Qwen3ForCausalLM(text_config).float()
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
    assert not torch.equal(
        tensors[HF_LM_HEAD_KEY], tensors[f"{HF_TEXT_PREFIX}.embed_tokens.weight"]
    )
    for key, shape in _TINY_AUDIO_TENSORS.items():
        tensors[key] = (0.02 * torch.randn(shape)).to(torch.bfloat16)

    # Two files: the decoder layers in the first, the rest in the second.
    files = {
        "model-00001-of-00002.safetensors": {
            k: v for k, v in tensors.items() if ".layers." in k
        },
        "model-00002-of-00002.safetensors": {
            k: v for k, v in tensors.items() if ".layers." not in k
        },
    }
    os.makedirs(path, exist_ok=True)
    weight_map = {}
    total_size = 0
    for file_name, file_tensors in files.items():
        save_file(file_tensors, os.path.join(path, file_name))
        for key, tensor in file_tensors.items():
            weight_map[key] = file_name
            total_size += tensor.numel() * tensor.element_size()
    with open(os.path.join(path, INDEX_FILE), "w") as f:
        json.dump(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map},
            f,
            indent=2,
        )
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    shutil.copyfile(
        checkpoint_file(CONFIG_CODE_FILE), os.path.join(path, CONFIG_CODE_FILE)
    )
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
